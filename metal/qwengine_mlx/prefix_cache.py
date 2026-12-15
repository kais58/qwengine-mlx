import dataclasses
from copy import copy, deepcopy

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, PromptTrie, PromptTrieResult
from mlx_lm.server_v2.engine.protocol import CheckpointKind


class RecurrentPromptTrie(PromptTrie):
    """Find reusable checkpoints for models with a non-trimmable recurrent state."""

    def search(self, model, tokens):
        node = self._trie.get(model, {})
        matched = 0
        checkpoint = 0 if "__value__" in node else None
        for token in tokens:
            if token not in node:
                break
            node = node[token]
            matched += 1
            if "__value__" in node:
                checkpoint = matched

        if checkpoint == len(tokens):
            return PromptTrieResult(model, tokens, None, None, 0)
        # Match MLX-LM's shorter-prefix selection. A longer key cannot be
        # trimmed to the query because ArraysCache only stores the final state.
        shorter = (
            tokens[:checkpoint] if checkpoint is not None and checkpoint > 1 else None
        )
        return PromptTrieResult(model, None, shorter, None, matched)


def _branch_point(index, request, cached, waiting, step):
    """Find a restorable boundary before a long shared prefix diverges.

    A recurrent cache cannot trim a longer entry. As in upstream c38a48e,
    use its matching path to learn a boundary during the next real prefill.
    A waiting sibling can supply the same evidence before either has run.
    """
    tokens = request.tokens
    end = len(tokens) - 1
    if end - cached < max(step, 1024):
        return None
    shared = index.search(None, tokens[:-1]).common_prefix
    if waiting is not None:
        for i, (a, b) in enumerate(zip(tokens, waiting.tokens)):
            if a != b:
                shared = max(shared, i)
                break
    if shared >= end or shared <= cached:
        return None
    position = cached + (shared - cached) // step * step
    if position - cached < 1024 or any(
        0 <= position - p < 1024 for p, _ in request.checkpoints
    ):
        return None
    return position


def branch_request(index, request, cached, waiting=None, *, step=1024):
    """Use an existing chunk boundary to preserve quantized matmul shapes."""
    position = _branch_point(index, request, cached, waiting, step)
    if position is None:
        return request
    return _with_checkpoint(request, position)


def _with_checkpoint(request, position):
    checkpoints = list(request.checkpoints)
    # MLX-LM adds the terminal checkpoint implicitly only without a USER.
    user = CheckpointKind.USER
    if all(kind != user for _, kind in checkpoints):
        checkpoints.append((len(request.tokens) - 1, user))
    checkpoints.append((position, user))
    return dataclasses.replace(request, checkpoints=tuple(sorted(checkpoints)))


class _BranchPrefix(list):
    """The draft features end partway through the recorded prefill chunk."""

    def __init__(self, cache, chunk_length):
        super().__init__(cache)
        self.chunk_length = chunk_length


def _record_branch(worker, chunk, generation, room, position):
    """Keep both states without splitting the current prompt's matmuls."""
    from .verify import Verifier

    width = position - generation.num_prefilled
    # The worker owns all checkpoint and chunk scheduling. Use its normal
    # method with a private model view to capture just this one chunk.
    view = copy(worker)
    view._model = Verifier(worker._model)
    count = chunk.__func__(view, generation, room)
    if count < width:  # An earlier explicit checkpoint ended this chunk.
        view._model.commit(count)
        return count

    full = deepcopy(generation.prompt_cache)
    view._model.commit(width)
    prefix = _BranchPrefix(generation.prompt_cache, width)
    generation.prompt_cache = full
    # Store only the common prefix. Offset trimming alone leaves the
    # divergent suffix in the backing buffers until the next write.
    for c in prefix:
        if isinstance(c, CacheList):
            for kv in c.caches:
                if not isinstance(kv, ArraysCache):
                    kv.keys, kv.values = map(mx.contiguous, kv.keys_and_values())
    mx.async_eval([c.state for c in prefix], [c.state for c in full])
    worker._store_cache(
        prefix,
        list(generation.request.tokens[:position]),
        cache_type=CheckpointKind.USER,
    )
    return count


def _file_delimiters(tokenizer):
    """Identify a code fence followed by a newline in this tokenizer."""
    endings = set()
    for fence in ("```", "~~~"):
        for line_break in ("\n", "\n\n"):
            pair = tokenizer.encode(fence + line_break, add_special_tokens=False)
            if len(pair) == 2 and tokenizer.decode(pair[:1]) == fence:
                endings.add(tuple(pair))
    return endings


def _file_boundary(request, cached, endings):
    """Retain a whole file when the short instruction comes after it."""
    tokens = request.tokens
    end = len(tokens) - 1
    if not endings or end - cached < 1032:
        return None
    # Skip a terminal fence right before the assistant template. Look for
    # a second fence with a short tail, and at least a chunk of code.
    for pos in range(end - 8, max(end - 256, cached + 1024) - 1, -1):
        if tokens[pos - 2 : pos] not in endings:
            continue
        fence = tokens[pos - 2]
        if fence not in tokens[: min(512, pos - 1024)]:
            continue
        if not any(0 <= pos - p < 1024 for p, _ in request.checkpoints):
            return pos
    return None


def _chat_markers(tokenizer):
    """Look up Qwen role headers once, only for the single-row cache."""

    def encode(s):
        return tuple(tokenizer.encode(s, add_special_tokens=False))

    start = encode("<|im_start|>")
    user = encode("<|im_start|>user\n")
    assistant = encode("<|im_start|>assistant\n")
    if (
        len(start) == 1
        and user != assistant
        and len(user) > 1
        and len(assistant) > 1
        and user[:1] == assistant[:1] == start
    ):
        return user, assistant
    return None


def _chat_boundary(request, cached, markers):
    """Save the history just before a short final user turn (upstream d99bbd2)."""
    tokens = request.tokens
    end = len(tokens) - 1
    if not markers or request.text_state is None or end - cached < 64:
        return None
    user, assistant = markers
    starts = (
        i for i in range(end - 1, max(-1, end - 1025), -1) if tokens[i] == user[0]
    )
    # The last three headers must be a previous assistant, a new user and
    # the generation prompt. A system prefix alone does not qualify.
    last, query, previous = (next(starts, None) for _ in range(3))
    for i, role in ((last, assistant), (query, user), (previous, assistant)):
        if i is None or tokens[i : i + len(role)] != role:
            return None
    pos = query + len(user)
    if pos >= last or end - pos > 256 or pos - cached < 64:
        return None
    if any(0 <= pos - p < 64 for p, _ in request.checkpoints):
        return None
    return pos


def _long_prefix(request, cached, step):
    """Leave room for a different final question on a large first read."""
    end = len(request.tokens) - 1
    # Keep at least 256 tokens outside the new checkpoint. Work from
    # the preceding explicit checkpoint so the prefill never changes
    # the sizes or order of its matrix multiplications.
    tail = end - 256
    previous = max((p for p, _ in request.checkpoints if p <= tail), default=0)
    start = max(previous, cached)
    if end - start < 8 * step:
        return None
    return start + (tail - start) // step * step


def _refresh(store, request, cached):
    """A hit in the pinned MLX-LM returns a copy without refreshing its age."""
    # A recurrent state can only come from an exact stored checkpoint.
    # Move its key without reinserting the tensors or changing byte charges.
    key = list(request.tokens[:cached])
    entry = store._trie.get(None, key)
    store._lru.remove(None, key)
    store._lru.push(None, key, entry.cache_type)


def learn_branches(worker, *, record=False, tokenizer=None, cache_chat_history=False):
    store = worker._cache_store
    if (
        store.max_size < 4
        or store.max_bytes == 0
        or worker._config.decode_concurrency != 1
    ):
        return
    start = worker._start_prefill
    step = worker._config.prefill_step_size
    record = record and step == 1024
    endings = _file_delimiters(tokenizer) if record and tokenizer is not None else set()
    # Replaying only the question changes the projection dimensions and
    # can change a greedy answer, even when the captured prefix is exact.
    markers = (
        _chat_markers(tokenizer)
        if cache_chat_history and record and tokenizer is not None
        else None
    )

    def start_with_branch(generation):
        position = None
        start(generation)
        if generation.num_cached:
            _refresh(store, generation.request, generation.num_cached)
        queued = worker._waiting
        args = (
            store._trie,
            generation.request,
            generation.num_cached,
            queued[0].request if queued else None,
        )
        if (
            record
            and len(generation.request.tokens) <= 32768
            and getattr(generation.request.params, "speculative", True)
        ):
            position = _branch_point(*args, step=1)
            if position is None:
                position = _file_boundary(
                    generation.request, generation.num_cached, endings
                )
            if (
                position is None
                and markers
                and getattr(generation, "max_tokens", 129) <= 128
            ):
                position = _chat_boundary(
                    generation.request, generation.num_cached, markers
                )
            if position is None and store.max_size >= 8:
                aligned = _long_prefix(generation.request, generation.num_cached, step)
                if aligned is not None:
                    request = _with_checkpoint(generation.request, aligned)
                    # A short answer after a long read can follow more than
                    # one chunk of changing instructions (upstream 14e97a1).
                    # Keep the preceding boundary too when there is space.
                    if (
                        getattr(generation, "max_tokens", 129) <= 128
                        and store.max_size >= 16
                        and store.max_bytes >= 8 * 1024**3
                        and aligned - generation.num_cached >= 16 * step
                    ):
                        request = _with_checkpoint(request, aligned - step)
                    generation.request = request
            elif position and (position - generation.num_cached) % step == 0:
                # Use the native checkpoint when no replay is needed.
                generation.request = _with_checkpoint(generation.request, position)
                position = None
        else:
            generation.request = branch_request(*args, step=step)

        if record:
            # A cached reply can take a turn during this scan.
            generation._qw_branch_position = position

    worker._start_prefill = start_with_branch
    if record:
        chunk = worker._prefill_chunk

        def prefill_with_branch(generation, room):
            position = generation._qw_branch_position
            start = generation.num_prefilled
            if position is None or not start < position <= start + room:
                return chunk(generation, room)
            return _record_branch(worker, chunk, generation, room, position)

        worker._prefill_chunk = prefill_with_branch


def _warm_tail(index, head, candidate, limit, reply_limit):
    """Only move a bounded, unrelated continuation, never a cold sibling."""
    if getattr(candidate.request, "pixels", None):
        # A shared system message can match even though images always start cold.
        return None
    tokens = candidate.request.tokens
    end = len(tokens) - 1
    # Leave room for the suspended prompt. Even a cache hit can allocate
    # another copy of the working KV state as the continuation grows.
    if end <= 0 or end > 32768 or candidate.max_tokens > reply_limit:
        return None
    hit = index.search(None, tokens[:-1])
    prefix = hit.exact or hit.shorter
    if not prefix:
        return None
    tail = end - len(prefix)
    remaining = len(head.request.tokens) - 1 - head.num_prefilled
    if tail > limit or 2 * tail >= remaining:
        return None
    # A checkpoint the current scan has just produced must not let an
    # unstarted sibling overtake it.
    return tail if head.request.tokens[: len(prefix)] != prefix else None


class _TurnBudget:
    """Charge both the number of interruptions and the work they can add."""

    def __init__(self, head, step, serial):
        self.scan = head.handle
        end = len(head.request.tokens) - 1
        if serial and step == 1024 and 16384 <= end - head.num_cached and end <= 32768:
            # Upstream 14e97a1 sends multiple edits during one archive read.
            # Allow up to six prompt chunks total and at most three per edit.
            self.turns, self.steps = 3, 6
            self.tail, self.reply = 3 * step, 128
        else:
            # Keep the original single interruption on smaller reads and
            # the opt-in two-step policy for batched decode (3167f67).
            self.turns, self.steps = 1, 2
            self.tail, self.reply = min(step, 1024), 64
            if not serial:
                self.tail = max(self.tail, min(2 * step, 512))


def allow_cached_turn(worker):
    """Borrow bounded prefill turns for unrelated cache hits (upstream 5a9c4ec).

    MLX decodes after each prefill step. Always give the scan a step between
    borrowed chunks, including between separate replies. The ordinary worker
    still owns admission, cancellation and cleanup.
    """
    store = worker._cache_store
    if not store.max_size or not store.max_bytes:
        return
    prefill = worker._prefill_step
    step = worker._config.prefill_step_size
    serial = worker._config.decode_concurrency == 1
    budget = pending = None
    scan_due = False
    examined = -1

    def schedule():
        nonlocal budget, pending, scan_due, examined
        # The borrowed reply may occupy the only available decode slot.
        # Do not allow the older prefill to enter a full decode batch.
        if worker._decoding.is_full:
            return
        head = worker._prefilling
        waiting = worker._waiting
        if scan_due:
            scan_due = False
            if head is not None:
                return prefill()
        if pending is not None:
            # The scan and the partly read continuation are independently
            # cancellable. A pending turn holds no reference to either cache.
            handle, chunks = pending
            pending = None
            candidate = worker._generations.get(handle)
            if candidate is not None:
                return finish_turn(candidate, head, chunks, resume=True)
        if (
            head is None
            or not waiting
            or len(head.request.tokens) - 1 - head.num_prefilled <= step
            or waiting[-1].handle <= examined
        ):
            return prefill()
        if budget is None or head.handle != budget.scan:
            budget = _TurnBudget(head, step, serial)
        if not budget.turns or not budget.steps:
            return prefill()
        limit = min(budget.tail, budget.steps * step)
        # MLX assigns increasing handles. Classify each request once, so
        # later checkpoints cannot change its priority mid-scan.
        selected = None
        for candidate in waiting:
            if candidate.handle <= examined:
                continue
            examined = candidate.handle
            tail = _warm_tail(store._trie, head, candidate, limit, budget.reply)
            if tail is None:
                continue
            # Serial turns keep arrival order. A batch still prefers a
            # single step, then the oldest two-step request.
            if serial or tail <= step:
                selected = (candidate, tail)
                break
            if selected is None:
                selected = (candidate, tail)
        if selected is None:
            return prefill()

        candidate, tail = selected
        chunks = max(1, (tail + step - 1) // step)
        budget.turns -= 1
        budget.steps -= chunks
        finish_turn(candidate, head, chunks, resume=False)

    def finish_turn(candidate, head, chunks, *, resume):
        nonlocal pending, scan_due
        # Keep queue ownership until admission to the decode batch. A
        # resumed request already has a private, partly computed cache.
        try:
            if resume:
                worker._prefilling = candidate
            else:
                worker._start_prefill(candidate)
            worker._prefill_request(candidate, step)
            if worker._prefilling is None:
                worker._waiting.remove(candidate)
            elif chunks > 1:
                # The scan had more than twice the tail left at admission.
                # Its intervening chunks cannot finish before this turn.
                pending = (candidate.handle, chunks - 1)
            else:
                raise RuntimeError("cached continuation exceeded its prefill turn")
            scan_due = head is not None
        finally:
            worker._prefilling = head

    worker._prefill_step = schedule
