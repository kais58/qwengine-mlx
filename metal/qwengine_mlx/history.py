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


def _counters(values, size, period, span):
    """Infer constant steps and check the spelling of every complete number."""
    result = {}
    for i in range(size - period, size):
        if i not in values:
            continue
        last, _ = values[i]
        step = last - values[i - period][0]
        previous = [values[j] for j in range(i, i - span, -period)]
        width = max(w if w > len(str(x)) else 0 for x, w in previous)
        for age, (x, w) in enumerate(previous):
            if x != last - age * step or len(str(x).zfill(width)) != w:
                return None
        result[i] = last, step, width
    return result


def _forecast(shape, numbers, period, zero, limit):
    out = []
    turn = 1
    while len(out) < limit:
        for i in range(len(shape) - period, len(shape)):
            if shape[i] != -1:
                out.append(shape[i])
                continue
            last, step, width = numbers[i]
            value = last + turn * step
            if value < 0:
                return out[:limit]
            out.extend(zero + ord(c) - 48 for c in str(value).zfill(width))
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
            numbers = _counters(values, n, period, span)
            if numbers is None:
                continue
            proposal = _forecast(shape, numbers, period, zero, limit + len(pending))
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

    def observe(self, position, width, accepted):
        self.confident = width == accepted
        self.next_check = position + accepted + (0 if self.confident else 16)
