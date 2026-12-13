"""Forecast repeated spans of the current answer, with optional decimal counters.

Like the history lookup in upstream 34f8126, this only borrows committed
tokens from the request. There is no second mutable token index to rewind.
Every prediction, including each suggested number, goes to the verifier.
"""

_WINDOW = 512
_MAX_PERIOD = 96
_MIN_CONTEXT = 16


def digit_base(tokenizer):
    """Only infer counters when ten single-token digits have consecutive IDs."""
    if not hasattr(tokenizer, "encode"):
        return None
    digits = tokenizer.encode("0123456789", add_special_tokens=False)
    if len(digits) != 10 or list(digits) != list(range(digits[0], digits[0] + 10)):
        return None
    if any(tokenizer.decode([token]) != str(i) for i, token in enumerate(digits)):
        return None
    return digits[0]


def _split(tokens, zero):
    # Model token IDs are nonnegative. Collapse each run of digits into
    # a sentinel, retaining the integer and any zero padding separately.
    shape = []
    values = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if zero is None or not zero <= token < zero + 10:
            shape.append(token)
            i += 1
            continue
        start = i
        number = 0
        while i < len(tokens) and zero <= tokens[i] < zero + 10:
            if i - start >= 10:
                return [], {}, []
            number = 10 * number + tokens[i] - zero
            i += 1
        if i == len(tokens):
            # The last number may be only partly written.
            return shape, values, tokens[start:]
        values[len(shape)] = number, i - start
        shape.append(-1)
    return shape, values, []


def _template(shape, values, starts, length):
    """Use only a prefix that agrees across three or more earlier spans."""
    pattern = []
    for offset in range(length):
        token = shape[starts[0] + offset]
        if any(shape[i + offset] != token for i in starts[1:]):
            break
        if token != -1:
            pattern.append(token)
            continue
        previous = [values[i + offset] for i in starts]
        last = previous[0][0]
        step = last - previous[1][0]
        width = max(w if w > len(str(x)) else 0 for x, w in previous)
        if any(
            x != last - age * step or len(str(x).zfill(width)) != w
            for age, (x, w) in enumerate(previous)
        ):
            break
        pattern.append((last, step, width))
    return pattern


def _forecast(pattern, zero, limit, *, repeat):
    out = []
    turn = 1
    while len(out) < limit and pattern:
        for field in pattern:
            if isinstance(field, int):
                out.append(field)
                continue
            last, step, width = field
            value = last + turn * step
            if value < 0:
                return out[:limit]
            out.extend(zero + ord(c) - 48 for c in str(value).zfill(width))
        if not repeat:
            break
        turn += 1
    return out[:limit]


def continuation(tokens, zero, limit):
    """Require at least three whole periods and 16 symbols of evidence."""
    if limit < 1:
        return []
    shape, values, pending = _split(tokens, zero)
    n = len(shape)
    # Prefer the longest supported cycle. A repeated fragment within a
    # longer pattern otherwise hides a regularly changing field.
    for p in range(min(_MAX_PERIOD, n // 3), 0, -1):
        span = max(3, (_MIN_CONTEXT + p - 1) // p) * p
        if (
            n < span
            or shape[-1] != shape[-p - 1]
            or shape[-span:-p] != shape[p - span :]
        ):
            continue
        # The supported cycle may contain several instances of a
        # shorter one. Use all those samples when inferring padding.
        for period in range(1, p + 1):
            if p % period or (period < p and shape[-p:-period] != shape[period - p :]):
                continue
            starts = range(n - period, n - span - 1, -period)
            pattern = _template(shape, values, starts, period)
            if len(pattern) != period:
                continue
            proposal = _forecast(pattern, zero, limit + len(pending), repeat=True)
            if proposal[: len(pending)] == pending:
                return proposal[len(pending) :]
    return []


class Repetitions:
    """Start with a short probe, then grow only after a verified block."""

    def __init__(self, start, width, tokenizer):
        self.start = start
        self.width = width
        self.zero = digit_base(tokenizer)
        self.next_check = start + _MIN_CONTEXT
        self.confident = False

    def choose(self, prompt, tokens, room):
        """Keep a verified cycle ahead of a new, possibly stale prompt match."""
        # A single example in the prompt may share six tokens with every
        # generated line, even though its numbers are now out of date. Give
        # a complete periodic block first choice at its very next boundary.
        continuing = (
            self.confident
            and len(tokens) == self.next_check
            and prompt.continuation is None
        )
        if not continuing:
            copy = prompt.propose(tokens, room)
            if copy:
                return copy, False
        cycle = self.propose(tokens, room)
        if cycle:
            return cycle, True
        return (prompt.propose(tokens, room) if continuing else []), False

    def propose(self, tokens, room):
        if len(tokens) < self.next_check or room < 4:
            return []
        width = min(self.width, room)
        if not self.confident or len(tokens) != self.next_check:
            width = min(width, 64)
        past = tokens[max(self.start, len(tokens) - _WINDOW) :]
        proposal = continuation(past, self.zero, width - 1)
        # A pending one-token prediction must drain before the verifier
        # can run. Leave a successful match eligible at the next anchor.
        if not proposal:
            self.confident = False
            self.next_check = len(tokens) + 8
        return proposal

    def extend(self, tokens, draft, room):
        """Continue a full draft when earlier rows share the same field.

        Match the suffix of the draft against the committed part of this
        answer, then require three earlier continuations to agree. Do not
        reuse the forecast itself or infer anything past a changing field.
        """
        bound = min(self.width, room, 32) - len(draft) - 1
        if bound < 4 or len(tokens) < self.start + 32:
            return []
        past = tokens[max(self.start, len(tokens) - _WINDOW) :]
        shape, values, pending = _split(past + draft, self.zero)
        # Collapsing decimal runs can only reduce the length. Removing this
        # many symbols excludes every uncommitted token from the examples.
        end = len(shape) - len(draft)
        for width in (8, 4, 2):
            key = shape[-width:]
            starts = []
            for i in range(end - 1, width - 1, -1):
                if shape[i - width : i] == key:
                    starts.append(i)
                    if len(starts) == 3:
                        break
            if len(starts) < 3:
                continue
            a, b, c = starts
            limit = bound + len(pending)
            length = min(end - a, a - b, b - c, limit)
            pattern = _template(shape, values, starts, length)
            out = _forecast(pattern, self.zero, limit, repeat=False)
            if len(out) >= 4 + len(pending) and out[: len(pending)] == pending:
                return out[len(pending) :]
            break
        return []

    def observe(self, position, width, accepted):
        self.confident = width == accepted
        self.next_check = position + accepted + (0 if self.confident else 16)
