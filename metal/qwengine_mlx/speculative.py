"""Single-row target verification, with the normal MLX-LM text reader."""

import keyword
import math
import re
from collections import deque
from contextlib import nullcontext
from itertools import islice

import mlx.core as mx

from .answers import IMAGE_CONTEXT, Answers, answer_key
from .history import Repetitions
from .options import MATCH_LOOKUP_LIMIT
from .reasoning import thinking_limit, thinking_processor
from .verify import Verifier, speculation_limit, supports_ordered
from .vision_chat import ImageRequest


def _word(c):
    return c.isalnum() or c == "_"


_OPEN_TAG = re.compile(r"(?m)^<([A-Za-z_][\w.:-]{0,63})>\r?\n")


def _source_parts(text):
    """Recognize a single fenced or line-delimited source in an instruction."""
    parts = text.split("```", 3)
    if len(parts) > 3:
        # Strings in the file may contain literal backticks. In that
        # case only accept two delimiters at actual line boundaries.
        parts = re.split(r"(?m)^```", text, maxsplit=3)
    if len(parts) == 3:
        return parts
    if len(parts) != 1:
        return None
    # Plain-text file tasks can use XML-style markers (upstream 1ae2a23).
    # Find a single opener, then a literal closer. Avoid backtracking over
    # the entire file when an input contains many tag-like lines.
    opening = _OPEN_TAG.search(text)
    if not opening:
        return None
    source, end, after = text[opening.end() :].partition(f"</{opening[1]}>")
    if (
        not end
        or not source.endswith("\n")
        or text.find(f"<{opening[1]}>", opening.end()) != -1
    ):
        return None
    return text[: opening.start()], source, after


class Lookup:
    """Continue matching runs from this request's prompt only.

    The most recent match is only a proposal. As in upstream d2de7ef a
    confident continuation bypasses the neural drafter entirely. Ramp up
    only after a probe matched and the next anchor agrees with the source.
    """

    def __init__(self, prompt, width, tokenizer=None):
        self.prompt = list(prompt)
        self.tokenizer = tokenizer
        self.width = width
        # Keep only the most recent occurrence, as in upstream 34f8126.
        # The last possible key must have at least one token after it.
        windows = zip(*(islice(prompt, j, None) for j in range(6)))
        self.index = dict(zip(windows, range(6, len(prompt))))
        self.continuation = self.origin = None
        self.file_end = None
        self.anchor = None
        self.hints = None
        self.change = None
        self.edits = {}
        self.probes_left = 0

    def _learn(self, tokens, pos):
        """Infer a short substitution after the target rejoined the source."""
        old_at, new_at = self.change
        self.change = None
        p = self.prompt
        if not (6 < pos - old_at <= 48 and 6 < len(tokens) - new_at <= 48):
            return
        old_end, new_end = pos, len(tokens)
        while (
            old_end > old_at
            and new_end > new_at
            and p[old_end - 1] == tokens[new_end - 1]
        ):
            old_end -= 1
            new_end -= 1
        old = p[old_at:old_end]
        new = tokens[new_at:new_end]
        if not (1 <= len(old) <= 16 and 1 <= len(new) <= 16):
            return
        # A local change to a number rarely means every occurrence in the
        # file should change. A longer quoted expression is less ambiguous.
        if (
            self.tokenizer is not None
            and self.tokenizer.decode(old).strip().isdecimal()
        ):
            return
        self._remember(pos, old, new)
        if self.tokenizer is not None:
            # A name may tokenize differently after a dot, space or open
            # bracket. Generalize only a complete identifier substitution.
            a, b = (
                re.fullmatch(r"(\W*)([A-Za-z_]\w+)", self.tokenizer.decode(t))
                for t in (old, new)
            )
            if a and b and a[1] == b[1]:
                self._spellings(pos, a[2], b[2])

    def _spellings(self, pos, before, after):
        for prefix in ("", " ", ".", "(", "[", "="):
            old, new = (
                self.tokenizer.encode(prefix + term, add_special_tokens=False)
                for term in (before, after)
            )
            if old and new:
                self._remember(pos, old, new)

    def _field_hint(self, pos, instruction, source):
        """Suggest a full value for a unique, quoted key on its own line."""
        # Keep the key, indentation, comma and newline together. Splitting
        # on a comma would break strings, calls and lists containing one.
        pairs = re.findall(
            r"""((["'])[\w.-]{1,64}\2)[ \t]+(?:to|with)[ \t]+([^\r\n]{1,128}?)"""
            r"(?:\.(?=\s|$)|\r?\n|$)",
            instruction,
        )
        if len(pairs) != 1:
            return
        key, _, value = pairs[0]
        if source.count(key) != 1 or not value.strip():
            return
        row = re.search(
            r"(?m)^([ \t]{0,32}"
            + re.escape(key)
            + r"[ \t]{0,16}:[ \t]{0,16})([^\r\n]{1,160})(\r?\n|$)",
            source,
        )
        if not row:
            return
        previous = row[2]
        if "#" in previous or "//" in previous:
            return
        comma = "," if previous.rstrip().endswith(",") else ""
        value = value.strip().removesuffix(",") + comma
        self._line_hint(pos, source, *row.span(2), value)

    def _line_hint(self, pos, source, start, end, value):
        """Retokenize a unique edit with its surrounding punctuation."""
        left = source.rfind("\n", 0, start) + 1
        right = source.find("\n", end)
        right = right + 1 if right >= 0 else len(source)
        if right - left > 256:
            return
        old, new = (
            self.tokenizer.encode(line, add_special_tokens=False)
            for line in (
                source[left:right],
                source[left:start] + value + source[end:right],
            )
        )
        if old != new and 0 < len(old) <= 64 and 0 < len(new) <= 64:
            self._remember(pos, old, new)

    def _edit_hints(self, pos):
        """A pair of inline code spans or a named replacement can suggest an edit.

        Only use the hint when exactly one of the terms exists in the file.
        As with learned substitutions, the target can reject it at any point.
        """
        if self.tokenizer is None or len(self.prompt) < 128:
            return
        pieces = _source_parts(self.tokenizer.decode(self.prompt))
        if pieces is None:
            return
        before, source, after = pieces
        instruction = before + "\n" + after
        terms = re.findall(r"`([^`\n]{1,80})`", instruction)
        if len(terms) == 2 and terms[0] in source and terms[1] not in source:
            self._spellings(pos, *terms)
            if not self.edits and source.count(terms[0]) == 1:
                at = source.index(terms[0])
                self._line_hint(pos, source, at, at + len(terms[0]), terms[1])
            return
        self._field_hint(pos, instruction, source)
        numbers = re.findall(
            r"(?<![\w.])([0-9][0-9_]{0,24})\s+(?:to|with)\s+([0-9][0-9_]{0,24})\b",
            instruction,
        )
        if len(numbers) == 1:
            old, new = numbers[0]
            if old != new and (len(old) > 1 or f"from {old} " in instruction):
                # Reject identifiers, decimals and hyphenated names.
                values = re.finditer(rf"(?<![\w.-]){old}(?![\w.])", source)
                match = next(values, None)
                if match and not next(values, None):
                    self._line_hint(pos, source, *match.span(), new)
        # Restrict other unquoted hints to identifiers. An ordinary phrase
        # like "return the answer to me" gives no evidence of a rename.
        name = r"([A-Za-z_]\w{2,63})"
        hints = re.findall(
            rf"\b{name}(?:\s+(?:class|variable|parameter|method|function|field)"
            r"(?:\s+(?:and|including)\s+[^,.;\n]{1,40}?)?)?"
            rf"\s+(?:to|with|as)\s+{name}\b",
            instruction,
        )
        # Count only plausible changes. An unrelated phrase such as
        # "contents as plain text" must not consume a replacement slot.
        explicit = set(
            re.findall(
                rf"\b(?i:rename|replace|change)\s+{name}\s+(?:to|with)\s+{name}\b",
                instruction,
            )
        )
        hints = [
            (old, new)
            for old, new in hints
            if (
                (old, new) in explicit
                or any(c.isupper() or c == "_" for c in old + new)
            )
            and not keyword.iskeyword(old)
            and not keyword.iskeyword(new)
        ]
        if len(hints) > 4:
            return
        for old, new in hints:
            if new not in source and re.search(r"\b" + old + r"\b", source):
                self._spellings(pos, old, new)

    def _remember(self, pos, old, new):
        p = self.prompt
        # Skip common fragments. Record future source positions, never a
        # global rewrite. A mismatch with a later proposal clears the hints.
        matches = []
        end = len(p) - len(old) + 1
        i = pos
        while i < end:
            try:
                i = p.index(old[0], i, end)
            except ValueError:
                break
            if p[i : i + len(old)] != old:
                i += 1
                continue
            matches.append(i)
            if len(matches) > 32:
                return
            i += len(old)
        term = (
            self.tokenizer.decode(old)
            if self.tokenizer is not None and matches
            else None
        )
        for i in matches:
            if term:
                # A token boundary can be inside a longer name. Avoid
                # suggesting changes to "get_count" when renaming "count".
                left = self.tokenizer.decode(p[i - 1 : i]) if i else ""
                right = self.tokenizer.decode(p[i + len(old) : i + len(old) + 1])
                if (left and _word(left[-1]) and _word(term[0])) or (
                    right and _word(right[0]) and _word(term[-1])
                ):
                    continue
            overlaps = [
                j for j, (n, _) in self.edits.items() if j < i + len(old) and j + n > i
            ]
            if any(self.edits[j][0] >= len(old) for j in overlaps):
                continue
            for j in overlaps:
                del self.edits[j]
            if len(self.edits) >= 128:
                return
            self.edits[i] = (len(old), new)

    def _copy(self, pos, end, cap):
        # A replacement can have a different token count. Map every proposal
        # position and its bonus back to the original prompt for re-alignment.
        # Finish before an edit that would straddle the current block, so
        # that the next proposal can include the whole edit.
        for at, (n, _) in self.edits.items():
            if pos + 1 < at <= end < at + n:
                end = at - 1
        self.source = list(range(pos, end + 1))
        proposal = self.prompt[pos:end]
        right = end
        for at in sorted(self.edits, reverse=True):
            length, replacement = self.edits[at]
            if pos <= at and at + length <= right:
                j = at - pos
                proposal[j : j + length] = replacement
                self.source[j : j + length] = [None] * len(replacement)
                right = at
        limit = min(cap, len(proposal))
        while limit > 1 and self.source[limit] is None:
            limit -= 1
        return proposal[:limit]

    def _breakpoints(self, start):
        """Terms quoted in the instruction hint at where a copied file changes.

        Consider the longest repeated spans in a short instruction. Ambiguous
        or very common matches carry little information. Only shorten a block,
        never infer the replacement or decide which tokens are accepted.
        """
        if not 2 <= start <= 256 or self.width < 128:
            return ()
        p = self.prompt
        high, positions = 1, []
        for size in range(2, min(start, 32) + 1):
            terms = {tuple(p[i : i + size]) for i in range(start - size + 1)}
            if size == 2:
                # A match near the end cannot shorten a block and may just
                # be the chat template closing the user turn.
                search = range(start, len(p) - 64)
            else:
                search = positions
            found = [i for i in search if tuple(p[i : i + size]) in terms]
            if not found:
                break
            high, positions = size, found
        if len(positions) > 8:
            return ()
        if high == 2 and len(positions) > 2:
            terms = {tuple(p[i : i + 2]) for i in positions}
            if len(terms) > 1:
                return ()
        # A short task number can match the first digit of a longer
        # value throughout the file. Only treat whole numbers as hints.
        if self.tokenizer is not None:
            whole = []
            for i in positions:
                phrase = self.tokenizer.decode(p[i : i + high])
                if phrase.strip().isdecimal():
                    left = self.tokenizer.decode(p[i - 1 : i])
                    right = self.tokenizer.decode(p[i + high : i + high + 1])
                    if (left[-1:].isdecimal() and phrase[:1].isdecimal()) or (
                        right[:1].isdecimal() and phrase[-1:].isdecimal()
                    ):
                        continue
                whole.append(i)
            positions = whole
        return tuple(i + high + 12 for i in positions)

    def _file_probe(self, first):
        """A delimited file can supply a short probe after one real token."""
        if (
            self.width < 64
            or len(self.prompt) < 128
            or self.tokenizer is None
            or first not in self.prompt[:256]
        ):
            return None
        # Keep this check bounded even when the prompt is a long archive.
        head = self.tokenizer.decode(self.prompt[:256])
        fence = re.search(r"(?m)^```", head)
        if fence:
            before = head[: fence.start()]
            close = "\n```"
        else:
            tag = _OPEN_TAG.search(head)
            if not tag:
                return None
            before = head[: tag.end()]
            close = f"\n</{tag[1]}>"
        tail = self.tokenizer.decode(self.prompt[-256:])
        boundary = tail.rfind(close)
        if boundary < 0:
            return None
        # Require a token boundary. A tokenizer can merge the preceding
        # newline with the start of the source or normalize a delimiter.
        ids = self.tokenizer.encode(before, add_special_tokens=False)
        pos = len(ids)
        if pos < 256 and self.prompt[: pos + 1] == [*ids, first]:
            # Let the bonus prediction decide what comes after the file.
            # Scoring user instructions or a template after the final line
            # otherwise forces a partial recurrent commit on the whole span.
            if fence:
                boundary += len(close)
            suffix = self.tokenizer.encode(tail[boundary:], add_special_tokens=False)
            end = len(self.prompt) - len(suffix)
            if end > pos + 64 and self.prompt[end:] == list(suffix):
                self.file_end = end
            return pos + 1
        return None

    def _match(self, tokens, wanted):
        key = tuple(tokens[-6:])
        pos = self.index.get(key)
        if pos is None or wanted is None or pos == wanted:
            return pos
        # After a change, check the allowed neighborhood directly. Ascending
        # order keeps the earlier occurrence when two are equally close.
        near = range(max(6, wanted - 24), min(len(self.prompt), wanted + 25))
        return min(
            (i for i in near if tuple(self.prompt[i - 6 : i]) == key),
            key=lambda i: abs(i - wanted),
            default=None,
        )

    def propose(self, tokens, room):
        pos = self.continuation
        confident = pos is not None
        if pos is None:
            wanted = None
            if self.anchor is not None:
                previous, length = self.anchor
                advance = len(tokens) - length
                if advance < 48:
                    wanted = previous + advance
            if len(tokens) == len(self.prompt) + 1:
                pos = self._file_probe(tokens[-1])
            if pos is None:
                pos = self._match(tokens, wanted)
            if pos is None:
                return []
            if wanted is not None:
                confident = abs(pos - wanted) <= 4
                if self.change:
                    self._learn(tokens, pos)
            if self.hints is None:
                self._edit_hints(pos)
                self.hints = self._breakpoints(pos - (len(tokens) - len(self.prompt)))
        self.origin = len(tokens)
        width = self.width if confident else min(64, self.width)
        if self.probes_left and min(len(self.prompt) - pos, room) > 256:
            width = min(width, 192)
        end = min(len(self.prompt), pos + min(room, width) - 1)
        if self.file_end and pos < self.file_end:
            end = min(end, self.file_end)
        if confident and self.hints:
            for hint in self.hints:
                if pos + 32 < hint and hint + 64 < end:
                    if any(hint - 48 <= at < hint for at in self.edits):
                        continue
                    end = hint
                    break
        return self._copy(pos, end, min(room, width) - 1)

    def observe(self, proposal, accepted):
        self.continuation = None
        if not proposal:
            return
        # A recent break often precedes other changes. Limit the work
        # discarded on the next rejection until two probes have succeeded.
        if self.width > 256:
            if len(accepted) <= len(proposal):
                if len(accepted) < 128 or len(accepted) * 2 <= len(proposal):
                    self.probes_left = 2
            elif self.probes_left and len(accepted) >= 192:
                self.probes_left -= 1
        last = self.source[len(accepted) - 1]
        if last is None:
            self.edits.clear()
            self.change = None
            return
        end = last + 1
        if len(accepted) >= 16:
            self.anchor = (end, self.origin + len(accepted))
            self.change = (
                (last, self.anchor[1] - 1)
                if last < len(self.prompt) and accepted[-1] != self.prompt[last]
                else None
            )
        if (
            len(accepted) == len(proposal) + 1
            and end <= len(self.prompt)
            and accepted[-1] == self.prompt[end - 1]
        ):
            self.continuation = end


def accepted_count(proposed, predicted, eos):
    """A block predicts one correction (or bonus) beyond the matching tokens."""
    if len(predicted) != len(proposed) + 1:
        raise ValueError("expected a bonus token")
    for i, token in enumerate(proposed):
        if predicted[i] != token or token in eos:
            return i + 1
    return len(predicted)


def _singletons(logprobs, top_p, *, top_k=0, min_p=0.0):
    """Prove a unique survivor of MLX-LM's top-p, min-p, top-k chain."""
    # Top-p always keeps the maximum and never raises another score.
    # A unique best suffices for k=1. Otherwise a single score that meets
    # min-p before top-p will also be the only one to meet it afterwards.
    if top_k == 1 or (top_p > 0.96 and min_p):
        best = mx.max(logprobs, axis=-1, keepdims=True)
        cutoff = best if top_k == 1 else best + math.log(min_p)
        return mx.sum(logprobs >= cutoff, axis=-1) == 1

    # If top-p leaves just one finite score, neither min-p nor a valid
    # top-k can remove it. That's the only row we bypass here.
    # apply_top_p uses the mass of these FP32 exponentials before temperature.
    # A strict majority excludes ties. Give the two positive reductions room
    # for different summation order. Even 248320 successive FP32 additions
    # have gamma_n = n*u/(1-n*u) < .0151, u = 2**-24. The ratio of sums
    # can thus move by less than 1.031. Leave 4% including the threshold.
    if logprobs.shape[-1] > 248320:
        return mx.zeros((len(logprobs),), mx.bool_)
    mass = mx.exp(logprobs.astype(mx.float32))
    return mx.max(mass, axis=-1) > max(0.53, 1.04 * top_p) * mx.sum(mass, axis=-1)


def _filtered_sampler(sample, top_p, *, top_k=0, min_p=0.0):
    """Avoid sorting a whole vocabulary for each deterministic row of a copy."""

    def sample_block(logprobs):
        if len(logprobs) < 32:
            return sample(logprobs)
        best = mx.argmax(logprobs, axis=-1)
        fixed = _singletons(logprobs, top_p, top_k=top_k, min_p=min_p)
        mx.eval(best, fixed)
        remaining = [i for i, sure in enumerate(fixed.tolist()) if not sure]
        # Preserve the native distribution on every uncertain row. Keep
        # simultaneous sorts bounded even on a completely wrong proposal.
        for i in range(0, len(remaining), 128):
            positions = mx.array(remaining[i : i + 128])
            best[positions] = sample(logprobs[positions]).astype(mx.uint32)
            mx.async_eval(best)
        return best

    return sample_block


class VerifiedRow:
    def __init__(
        self,
        model,
        generation,
        tokenizer,
        limits,
        drafter,
        lookup_width,
        draft_width,
        sampler=None,
        lookup=None,
    ):
        self.model = model
        self.generation = generation
        self.cache = generation.prompt_cache
        params = getattr(generation.request, "params", None)
        match = getattr(params, "match_greedy", False)
        if match:
            lookup_width = min(MATCH_LOOKUP_LIMIT, lookup_width)
        self.verify = Verifier(model, match_greedy=match)
        self.sampler = sampler
        self.drafter = drafter
        self.draft_width = draft_width
        self.kv = [None] * 5
        # A short introduction can be a poor predictor of the code that
        # follows it. Give the cheaper 8-row greedy path four extra attempts
        # to reach the same 40-token minimum. No extra GPU fence is needed.
        self.adaptive = match and sampler is None and draft_width == 8
        patient = sampler is None and draft_width == 8 and not match
        self.recent = deque(maxlen=20 if patient else 16)
        self.retry_at = None
        self.watch_at = None
        self.retry_delay = 0
        self.last_probe = 0
        self.draft_helped = False
        self.tail = deque(maxlen=128)
        self.features = None
        if drafter:
            self.features = getattr(self.cache, "draft_tail", None)
            if generation.num_computed:
                fresh = drafter.features(generation.num_computed)
                # Only concatenate adjacent spans. The tap can hold less
                # than the whole prefill when MLX processed several chunks.
                if self.features is not None and len(fresh) == generation.num_computed:
                    fresh = mx.concatenate([self.features, fresh])[-2048:]
                self.features = fresh
        self.limits = limits
        request = generation.request
        self.tokens = list(request.tokens)
        self.supplement = drafter.supplement(self.tokens) if drafter else None
        self.start = len(self.tokens)
        self.lookup = (
            Lookup(request.tokens, lookup_width, tokenizer) if lookup_width else lookup
        )
        self.repetitions = (
            Repetitions(self.start, lookup_width, tokenizer)
            if lookup_width >= 16 and self.limits and sampler is None
            else None
        )
        self.pending = None
        self.tokenizer = tokenizer
        self.budget = None
        if request.text_state == "reasoning":
            self.budget = thinking_limit(
                generation.max_tokens, getattr(request.params, "thinking_budget", None)
            )
        self.eos = generation.eos_token_ids

    def _scope(self, width):
        limit = MATCH_LOOKUP_LIMIT if self.verify.match_greedy else 8
        if width <= limit and len(self.tokens) + width <= 32768 and self.limits:
            limits = self.limits
            if width > 1:
                block = {"MLX_MAX_OPS_PER_BUFFER": 220, "MLX_MAX_MB_PER_BUFFER": 320}
                limits = {k: block[k] for k in self.limits}
            return mx.config.scoped_update(**limits)
        return nullcontext()

    def _choose(self, logits, i):
        if self.budget is not None:
            if i == self.budget:
                process = thinking_processor(self.tokenizer, self.start, self.budget)
                logits = process(mx.array(self.tokens), logits)
            elif i > self.budget:
                logits[..., self.tokenizer.think_start_id] = -float("inf")
        if self.sampler is None and not self.verify.match_greedy:
            return mx.argmax(logits, axis=-1).astype(mx.int32)
        # The pinned MLX-LM worker normalizes before greedy sampling too.
        # Subtraction in BF16 can turn two unequal logits into a tie.
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        if self.sampler is None:
            return mx.argmax(logprobs, axis=-1).astype(mx.int32)
        # Draw independently from the target at every proposed prefix. Only
        # consume draws up to and including the first mismatch. Each consumed
        # draw therefore conditioned on the actual prefix. No draft scores
        # enter the distribution and no rejected draw affects acceptance.
        return self.sampler(logprobs).astype(mx.int32)

    def _single(self, token, i):
        result = self._choose(self.model(token.reshape(1, 1), cache=self.cache)[0], i)
        mx.async_eval(result)
        # Record each submitted input exactly once, including a lookahead
        # that may be delivered on a later call.
        self._capture(i, 1)
        return result

    def _ordinary(self, i, room, can_pipeline):
        # One-step lookahead hides graph construction behind the previous
        # GPU step. Drain it before launching a block or forcing a delimiter.
        with self._scope(1):
            current = self.pending
            if current is None:
                current = self._single(mx.array(self.tokens[-1]), i)
            self.pending = None
            if can_pipeline and room > 1:
                self.pending = self._single(current, i + 1)
            return [current.item()]

    def _capture(self, i, count):
        if not self.drafter:
            return
        if self.retry_at is not None:
            if (
                self.watch_at is not None
                or i + count > self.retry_at - self.tail.maxlen
            ):
                self.tail.append(self.drafter.features(count)[-self.tail.maxlen :])
            return
        part = self.drafter.features(count)
        self.features = (
            part
            if self.features is None
            else mx.concatenate([self.features, part])[-2048:]
        )

    def _pause(self, i):
        """A difficult passage needn't disable drafting the rest of a file."""
        self.features = self.kv = None
        limit = self.generation.max_tokens
        if self.draft_helped and self.sampler is None and limit > 512:
            # Back off after repeated short probes. An answer that was
            # consistently unpredictable stays on the ordinary decoder.
            self.retry_delay = (
                192
                if not self.retry_delay or i - self.last_probe > 192
                else min(1024, 2 * self.retry_delay)
            )
            retry = i + self.retry_delay
            if self.budget is not None and i < self.budget:
                retry = min(retry, self.budget + 1)
            if retry + 192 < limit:
                self.retry_at = retry
                return
        if (
            self.adaptive
            and self.repetitions
            and self.draft_helped
            and not self.last_probe
            and i + 96 <= limit
        ):
            # Too little room for the normal long-answer retry. Retain
            # one chance to resume if the rest becomes repetitive.
            self.watch_at = i + 32
            self.retry_at = limit
            return
        self.drafter = self.supplement = None

    def _resume(self, i):
        # Never bridge a gap with stale K/V. The tail ends immediately
        # before the current anchor and is projected at its true offset.
        self.kv = [None] * 5
        self.features = mx.concatenate(list(self.tail))[-self.tail.maxlen :]
        self.tail.clear()
        self.recent.clear()
        self.retry_at = None
        self.last_probe = i

    def _block(self, i, room, lookup):
        width = 1 + len(lookup) if lookup else min(room, self.draft_width)
        with self._scope(width):
            anchor = self.tokens[-1]
            if lookup:
                proposal = mx.array(lookup)
            else:
                proposal = self.drafter.propose(
                    self.kv,
                    anchor,
                    self.features,
                    len(self.tokens) - 1,
                    width,
                    self.supplement,
                    adaptive=self.adaptive,
                )
                self.features = None
                if (
                    self.adaptive
                    and self.repetitions
                    and len(proposal) == 7
                    and room >= 12
                ):
                    # The adaptive drafter already evaluated all seven IDs.
                    # Extend them locally without a second neural pass.
                    extra = self.repetitions.extend(
                        self.tokens, proposal.tolist(), room
                    )
                    if extra:
                        proposal = mx.concatenate([proposal, mx.array(extra)])
            ids = mx.concatenate([mx.array([anchor]), proposal.astype(mx.int32)])
            if not lookup and not self.adaptive:
                # Overlap the draft GPU pass with construction of the target graph.
                mx.async_eval(ids)
            logits = self.verify(ids[None], self.cache)
            chosen = self._choose(logits[0], i)
            mx.eval(chosen, proposal)
            predicted = chosen.tolist()
            count = accepted_count(lookup or proposal.tolist(), predicted, self.eos)
            self.verify.commit(count)
        self._capture(i, count)
        if not lookup:
            self._observe_draft(i, count, len(proposal) + 1)
        return predicted[:count]

    def _observe_draft(self, i, count, width):
        if self.adaptive:
            # For the exact profile, compare the cost of the rows actually
            # checked with ordinary pipelined steps. Approximate M4 Max ms.
            self.recent.append(13 + 2 * width - 8 * count)
            if len(self.recent) < 8:
                return
            full = len(self.recent) == self.recent.maxlen
            excess = sum(self.recent)
            if full and excess <= 0:
                self.draft_helped = True
            # Allow about eight serial steps of slack. A short introduction
            # can be much harder to predict than the code that follows it.
            pause = excess >= 64
        else:
            self.recent.append(count)
            if len(self.recent) < self.recent.maxlen:
                return
            # A full profitable window enables later retries.
            kept = sum(self.recent)
            if kept >= 3 * len(self.recent):
                self.draft_helped = True
            pause = kept < 40
        if pause and (self.budget is None or i > self.budget or i + 64 < self.budget):
            self._pause(i)

    def advance(self):
        i = len(self.tokens) - self.start
        room = self.generation.max_tokens - i
        if self.watch_at is not None and i >= self.watch_at and room >= 48:
            # Repeated punctuation or identifiers in the last 32 tokens
            # can signal a transition from free prose to code or a list.
            self.watch_at = i + 8
            if len(set(self.tokens[-32:])) <= 20:
                self.retry_at = i + int(self.pending is not None)
                self.watch_at = None
        if self.retry_at is not None and i >= self.retry_at:
            self._resume(i)
        if i == self.budget:
            self.recent.clear()
        if self.budget is not None and i <= self.budget:
            room = min(room, max(1, self.budget - i))
        lookup = []
        repeated = False
        if self.lookup and i > 0 and room > 1:
            if self.repetitions:
                lookup, repeated = self.repetitions.choose(
                    self.lookup, self.tokens, room
                )
            else:
                lookup = self.lookup.propose(self.tokens, room)
        drafting = self.drafter is not None and self.retry_at is None
        block = i > 0 and room >= 2 and (lookup or drafting)
        if block and self.pending is None:
            out = self._block(i, room, lookup)
            if repeated:
                self.repetitions.observe(len(self.tokens), len(lookup) + 1, len(out))
            elif lookup:
                self.lookup.observe(lookup, out)
        else:
            if self.lookup:
                self.lookup.continuation = None
            # Drain the last pending prediction before a draft restart.
            pipeline = self.drafter is None or (
                self.retry_at is not None and i + 1 < self.retry_at
            )
            out = self._ordinary(i, room, pipeline and not block)
        self.tokens.extend(out)
        return out

    def checkpoint(self):
        # The pending prediction, if any, already consumed the final token.
        # A cancellation or stop string inside a block must never publish a
        # cache containing the unconsumed suffix.
        if self.generation.num_generated != len(self.tokens) - self.start:
            return None
        if self.pending is None:
            self.model.model(mx.array([[self.tokens[-1]]]), cache=self.cache)
        mx.eval([c.state for c in self.cache])
        return self.cache, self.tokens


class SpeculativeDecoding:
    """Delegate unsupported requests unchanged, using MLX-LM's own sampler."""

    def __init__(
        self,
        base,
        model,
        tokenizer,
        limits,
        drafter,
        lookup_width,
        draft_width,
        image_lookup=False,
    ):
        self.base = base
        self.model = model
        self.tokenizer = tokenizer
        self.limits = limits
        self.drafter = drafter
        self.lookup_width = lookup_width
        self.context_limit = speculation_limit(model, lookup_width)
        self.draft_width = draft_width
        self.row = None
        self.dropped = None
        self.answers = Answers() if image_lookup else None
        self.image_key = None

    @property
    def is_empty(self):
        return self.row is None and self.dropped is None and self.base.is_empty

    @property
    def is_full(self):
        return self.row is not None or self.base.is_full

    def __contains__(self, generation):
        return (
            self.row and generation is self.row.generation
        ) or generation in self.base

    def add(self, generation, *, sampler, logits_processors):
        request = generation.request
        params = request.params
        if isinstance(request, ImageRequest):
            return self._add_image(generation, sampler, logits_processors)
        limit = self.context_limit if params.temperature == 0 else 32768
        if (
            not getattr(params, "speculative", True)
            or (
                getattr(params, "match_greedy", False)
                and (params.temperature != 0 or not supports_ordered(self.model))
            )
            or params.xtc_probability != 0
            or params.logprobs is not None
            or logits_processors
            or generation.max_tokens < 32
            # Short function arguments usually finish before a draft
            # window can amortize its verification cost.
            or (
                getattr(request, "parse_tool_calls", False)
                and generation.max_tokens <= 128
            )
            or (len(request.tokens) > 2048 and generation.max_tokens < 256)
            or len(request.tokens) + generation.max_tokens > limit
            or (not self.drafter and len(request.tokens) < 128)
        ):
            return self.base.add(
                generation, sampler=sampler, logits_processors=logits_processors
            )
        sampled = params.temperature != 0
        width = self.lookup_width
        if sampled and (params.top_p < 1 or params.top_k):
            if (
                self.limits
                and width > 128
                and (0 < params.top_p <= 0.96 or params.top_k == 1 or params.min_p)
            ):
                sampler = _filtered_sampler(
                    sampler, params.top_p, top_k=params.top_k, min_p=params.min_p
                )
                width = min(width, 768)
            else:
                width = min(width, 128)
        self.row = VerifiedRow(
            self.model,
            generation,
            self.tokenizer,
            self.limits,
            self.drafter,
            width,
            self.draft_width,
            sampler=sampler if sampled else None,
        )
        generation.prompt_cache = None

    def _add_image(self, generation, sampler, logits_processors):
        request = generation.request
        params = request.params
        key = None
        if (
            self.answers is not None
            and params.speculative
            and params.match_greedy
            and params.temperature == 0
            and params.xtc_probability == 0
            and params.logprobs is None
            and not logits_processors
            and request.text_state != "reasoning"
            and generation.max_tokens >= 32
            and len(request.tokens) + generation.max_tokens <= IMAGE_CONTEXT
            and supports_ordered(self.model)
        ):
            key = answer_key(request.tokens, self.model.args.image_token_id)
        if key is None:
            return self.base.add(
                generation, sampler=sampler, logits_processors=logits_processors
            )
        self.row = VerifiedRow(
            self.model,
            generation,
            self.tokenizer,
            self.limits,
            None,  # The neural drafter has no visual positions.
            0,  # Never copy spans of image placeholders from the prompt.
            self.draft_width,
            lookup=self.answers.lookup(key, len(request.tokens)),
        )
        self.image_key = key
        generation.prompt_cache = None

    def decode(self):
        if self.row is None:
            return self.base.decode()
        row = self.row
        tokens = row.advance()
        # The worker reads each token and drops the row at a stop, even if
        # several verified tokens arrived together in the same MLX step.
        return ((row.generation, token, ()) for token in tokens if self.row is row)

    def drop(self, generation):
        if self.row is None:
            return self.base.drop(generation)
        self.dropped, self.row = self.row, None
        if self.image_key is not None:
            row = self.dropped
            end = row.start + generation.num_generated
            self.answers.record(self.image_key, row.tokens[row.start : end])
            self.image_key = None

    def remove_dropped(self):
        if self.dropped is None:
            return self.base.remove_dropped()
        row, self.dropped = self.dropped, None
        if isinstance(row.generation.request, ImageRequest):
            return []  # Image states are private and never stored.
        pair = row.checkpoint()
        return [pair] if pair else []

    def close(self):
        self.dropped = self.row = None
        self.base.close()
