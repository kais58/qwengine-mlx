import dataclasses

from mlx_lm.models.cache import PromptTrie, PromptTrieResult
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


def branch_request(index, request, cached, waiting=None, *, step=1024):
    """Save one restorable state before a long shared prefix diverges.

    A recurrent cache cannot trim a longer entry. As in upstream c38a48e,
    use its matching path to learn a boundary during the next real prefill.
    A waiting sibling can supply the same evidence before either has run.
    """
    tokens = request.tokens
    end = len(tokens) - 1
    if end - cached < max(step, 1024):
        return request
    shared = index.search(None, tokens[:-1]).common_prefix
    if waiting is not None:
        for i, (a, b) in enumerate(zip(tokens, waiting.tokens)):
            if a != b:
                shared = max(shared, i)
                break
    if shared >= end or shared <= cached:
        return request
    # Preserve the existing prefill chunks. Splitting an MLX quantized
    # matmul at an arbitrary page boundary can change the greedy answer.
    position = cached + (shared - cached) // step * step
    checkpoints = list(request.checkpoints)
    if position - cached < 1024 or any(
        0 <= position - p < 1024 for p, _ in checkpoints
    ):
        return request
    # MLX-LM adds the terminal checkpoint implicitly only without a USER.
    user = CheckpointKind.USER
    if all(kind != user for _, kind in checkpoints):
        checkpoints.append((end, user))
    checkpoints.append((position, user))
    return dataclasses.replace(request, checkpoints=tuple(sorted(checkpoints)))


def learn_branches(worker):
    store = worker._cache_store
    if (
        store.max_size < 4
        or store.max_bytes == 0
        or worker._config.decode_concurrency != 1
    ):
        return
    start = worker._start_prefill

    def start_with_branch(generation):
        start(generation)
        queued = worker._waiting
        generation.request = branch_request(
            store._trie,
            generation.request,
            generation.num_cached,
            queued[0].request if queued else None,
            step=worker._config.prefill_step_size,
        )

    worker._start_prefill = start_with_branch
