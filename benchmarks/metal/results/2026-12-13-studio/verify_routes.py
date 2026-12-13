"""Compare the measured greedy routes and forecasts with the scheduling inputs."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from traffic import encode, proposal_caps, schedule  # noqa: E402
from verify_wide import CASES, N, REFERENCE  # noqa: E402


def example(data, key, name):
    return next(r for r in data if r.get(key) == name)


def accepted(routes, rounds):
    start = 0
    rows = []
    for width, keep in rounds.tolist():
        rows.append(routes[start : start + keep])
        start += width
    return np.concatenate(rows)


def check():
    log = json.loads((HERE / "release-audit.json").read_bytes())
    weights = json.loads((REFERENCE / "weights.json").read_bytes())
    original = json.loads((REFERENCE / "precision-audit.json").read_bytes())
    trace = log["results"]
    agreement = REFERENCE / "precision-agreement.npz"
    routes = HERE / "release-routes.npz"
    assert hashlib.sha256(agreement.read_bytes()).hexdigest() == log["agreement_sha256"]
    assert hashlib.sha256(routes.read_bytes()).hexdigest() == log["routes_sha256"]
    assert len(trace) == 4 * len(CASES)
    steps = scored = expert_ids = target_bytes = 0
    with (
        np.load(agreement, allow_pickle=False) as forecasts,
        np.load(REFERENCE / "precision-routes.npz", allow_pickle=False) as reference,
        np.load(routes, allow_pickle=False) as release,
    ):
        assert set(forecasts.files) == set(CASES)
        assert (
            set(reference.files)
            == set(release.files)
            == {name + suffix for name in CASES for suffix in ("", "_rounds")}
        )
        for name in CASES:
            meta = example(trace, "case", name)
            control = example(original, "case", name)
            assert all(
                meta[k] == control[k]
                for k in (
                    "prompt_tokens",
                    "completion_tokens",
                    "text_sha256",
                    "reasoning_sha256",
                    "finish",
                    "draft_weights",
                )
            )
            assert example(trace, "proposals", name) == dict(
                proposals=name, prefixes=N, widths=7
            )
            assert example(trace, "audit", name) == dict(
                audit=name,
                tokens=N,
                identical=N,
                ties=0,
                max_gap=0,
                max_better=0,
                differences=[],
            )
            limits = kept = None
            for stream in (reference, release):
                rounds = stream[name + "_rounds"]
                assert rounds.dtype == np.uint16 and rounds.shape[1:] == (2,)
                current = proposal_caps(forecasts[name], rounds)
                bits = encode(stream[name])
                tokens, _, cost = schedule(
                    bits, rounds, sum(weights["dense"].values()), weights["expert"], 0
                )
                assert len(tokens) == N
                if stream is reference:
                    limits, kept = current, tokens
                else:
                    # The rejected rows and points of invocation can change.
                    assert current == limits and tokens == kept
                    length = len(bits)
                    assert length == meta["rows"] and len(rounds) == meta["rounds"]
                    scored += length
                    steps += len(rounds)
                    target_bytes += cost
                    expert_ids += sum(x.bit_count() for x in tokens)
            assert np.array_equal(
                accepted(reference[name], reference[name + "_rounds"]),
                accepted(release[name], release[name + "_rounds"]),
            )
            assert example(trace, "replay", name) == dict(
                replay=name, identical=N, discarded=length - N
            )
    n = N * len(CASES)
    print(steps, "passes", scored, "scored", scored - n, "discarded")
    print(n, "greedy choices and", expert_ids, "selected expert IDs preserved")
    print(
        target_bytes,
        "bytes,",
        round(n * 546e9 / target_bytes, 2),
        "pooled tokens/s at 546 GB/s",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    check()
