"""Propose image answers from recent replies to the same instructions.

Only earlier output text is kept, never pixels or cache states. A proposal
cannot change an answer: the target scores the new image at every position
and discards the rest of a block after the first disagreement.
"""

from collections import OrderedDict, deque

# The exact dense attention path covers positions below the sparse threshold.
IMAGE_CONTEXT = 2048
# The position cache keeps three tokens. Once they all follow the last image
# they hold one constant, so dropping a rejected suffix leaves them correct.
MIN_TAIL = 4


def answer_key(tokens, pad):
    """The text after the last image, or None if it is too short."""
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i] == pad:
            tail = tuple(tokens[i + 1 :])
            return tail if len(tail) >= MIN_TAIL else None
    return None


class AnswerLookup:
    """One reply's proposals, with the interface of speculative.Lookup."""

    def __init__(self, answers, start, width):
        self.start, self.width = start, width
        self.continuation = None  # cleared by VerifiedRow on ordinary steps
        self.size = min(8, width)
        self.index = {}
        # Later answers overwrite earlier ones, longer contexts win below.
        self.answers = [list(a) for a in answers]
        for n, answer in enumerate(self.answers):
            for k in (8, 4, 2, 1):
                for i in range(k, len(answer)):
                    self.index[tuple(answer[i - k : i])] = (n, i)

    def propose(self, tokens, room):
        made = len(tokens) - self.start
        for k in (8, 4, 2, 1):
            if k > made:
                continue
            at = self.index.get(tuple(tokens[-k:]))
            if at:
                n, i = at
                return self.answers[n][i : i + min(self.size, room) - 1]
        return []

    def observe(self, proposal, accepted):
        if len(accepted) > len(proposal):
            self.size = min(self.width, 2 * self.size)
        else:
            self.size = max(4, min(self.size, 2 * len(accepted)))


class Answers:
    """A few recent replies for each of a few instructions."""

    def __init__(self, *, width=32, prompts=8, replies=4):
        self.width, self.prompts, self.replies = width, prompts, replies
        self.recent = OrderedDict()

    def lookup(self, key, start):
        return AnswerLookup(self.recent.get(key, ()), start, self.width)

    def record(self, key, answer):
        if len(answer) < 8:
            return
        if key not in self.recent:
            self.recent[key] = deque(maxlen=self.replies)
        self.recent[key].append(tuple(answer))
        self.recent.move_to_end(key)
        while len(self.recent) > self.prompts:
            self.recent.popitem(last=False)
