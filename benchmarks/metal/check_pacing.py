"""Compare fixed and increasingly spaced GPU submissions on the same model."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import check_submissions as c  # noqa: E402

# Numbers are one-based layer indices. A longer gap near the end may let
# Python finish the graph while the GPU works through earlier submissions.
PLANS = {
    "base": [],
    "every2": list(range(2, 41, 2)),
    "every1": list(range(1, 41)),
    "twice": [1, 3, 7, 15, 31],
    "fib": [1, 2, 3, 5, 8, 13, 21, 34],
    "gradual": [1, 2, 3, 4, 6, 8, 11, 15, 21, 29],
}
CASES = tuple(
    (mode, rows, width, min(steps, 10), offset)
    for mode, rows, width, steps, offset in c.SERIAL
    if mode != "match" or width in (2, 4, 8, 16, 32, 64, 128)
)
BASE_SHA = c.identity()


def identity():
    return sha256(HERE.read_bytes() + BASE_SHA.encode()).hexdigest()


@contextmanager
def scheduled(block, plan, steps, enqueue):
    if not plan:
        yield
        return
    marks = set(plan)
    original = block.__call__
    seen = 0

    def call(self, x):
        nonlocal seen
        result = original(self, x)
        seen += 1
        if (seen - 1) % 40 + 1 in marks:
            enqueue(result)
        return result

    with patch.object(block, "__call__", call):
        yield
    if seen != steps * 40:
        raise ValueError("wrong number of layers")


@contextmanager
def experiment():
    settings = {label: (plan, 0, 0) for label, plan in PLANS.items()}
    with patch.multiple(
        c, submit=scheduled, SERIAL=CASES, SUBMIT=settings, identity=identity
    ):
        yield


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    p.add_argument("--input", type=Path)
    args = p.parse_args()
    if bool(args.input) == bool(args.checkpoint):
        p.error("use either --checkpoint or --input")
    args.group = "serial"
    args.quick = False
    with experiment():
        if args.checkpoint:
            c.execute(args)
        else:
            c.summarize(args)
