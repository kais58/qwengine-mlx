"""Check the causal first-event markers and solve the mixed timing problem.

Each charged operation starts after the client marker and with no earlier
GPU lookahead pending. A consecutive pipeline of single tokens is charged
as a unit through the call that drains it. The operation library can also
include all isolated measurements and warm replays from both builds.
"""

import argparse
from collections import Counter
from fractions import Fraction
import json
import re
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_ceiling import N, ORIGINAL, RESULTS, WIDTH, reference, require  # noqa: E402
from compare_restarts import ROW, load  # noqa: E402
from replay_wide import cold_target, verify  # noqa: E402
from restart_suite import digest, open_requests  # noqa: E402


def segments(row):
    """Bound the pre-event work and form segments with no asynchronous tail."""
    seen = pending = False
    start = at = ns = 0
    possible = aligned = N
    parts = []
    for offset, width, kept, lookahead, signal, elapsed in row["steps"]:
        require(
            all(type(n) is int for n in (offset, width, kept, elapsed))
            and type(lookahead) is bool
            and type(signal) is bool,
            "malformed observation",
        )
        require(
            at == offset
            and 1 <= kept <= width <= min(WIDTH, N - at)
            and elapsed > 0
            and (not seen or signal),
            "bad coverage or nonmonotone marker",
        )
        require(
            width == 1 or not (pending or lookahead), "overlapping speculative call"
        )
        require(at or width == 1, "first step should be a single prediction")
        if signal:
            possible = min(possible, at + int(pending))
            if not pending:
                aligned = min(aligned, at)
        seen, pending = signal, lookahead
        at += kept
        ns += elapsed
        if not pending:
            parts.append((start, at - start, ns))
            start, ns = at, 0
    require(
        start == at == N and 1 <= possible <= aligned < N,
        "missing marker or incomplete reply",
    )
    charged = sum(time for first, _, time in parts if first >= aligned)
    # The clock in suite.py rounds each timestamp to the nearest microsecond.
    require(
        charged <= (row["us"][-1] - row["us"][1] + 1) * 1000,
        "inconsistent server and client clocks",
    )
    return possible, aligned, parts


def check(data, engine):
    require(re.fullmatch("[a-f0-9]{64}", engine), "invalid worker fingerprint")
    ref = {
        r["case"]: r
        for r in json.loads((ORIGINAL / "precision-audit.json").read_bytes())
        if "case" in r
    }
    credited, aligned, prices = [], [], {}
    total = 0
    for trial, group in enumerate(data, 1):
        require(
            set(group) == {"trial", "rows", "worker"}
            and group["trial"] == trial
            and group["worker"] == engine,
            "unexpected worker or trial",
        )
        end = 0
        for r, (case, messages, limit, effort, _) in zip(
            group["rows"], open_requests(), strict=True
        ):
            _, kind, _, _ = case.split("/")
            source = ref[kind + "_" + effort]
            require(
                set(r) == ROW | {"steps"}
                and r["case"] == case
                and r["effort"] == effort
                and r["prompt_sha256"] == digest(json.dumps(messages, sort_keys=True))
                and r["prompt"] == source["prompt_tokens"]
                and r["cached"] == 0
                and r["answer_sha256"] == source["text_sha256"]
                and r["reasoning_sha256"] == source["reasoning_sha256"]
                and r["tokens"] == r["limit"] == limit == N
                and r["finish"] == "length"
                and type(r["reasoning_chars"]) is int
                and r["reasoning_chars"] >= 0,
                "reference mismatch on " + case,
            )
            us = r["us"]
            require(
                len(us) >= 4
                and all(type(t) is int for t in us)
                and us == sorted(us)
                and us[0] >= end
                and us[-1] > us[1],
                "bad stream clock",
            )
            end = us[-1]
            a, b, parts = segments(r)
            credited.append(a)
            aligned.append(b)
            for _, w, ns in parts:
                prices[w] = min(prices.get(w, ns), ns)
            total += len(parts)
    require(len(credited) == 6 * 18, "incomplete observation set")
    print(len(credited), "matching streams,", total, "complete segments")
    print("tokens possibly started", sorted(Counter(credited).items()))
    print("credit through lookahead drain", sorted(Counter(aligned).items()))
    return aligned, prices


def solve(prices, n=N):
    # Let operations run past the last token. Ignore sequencing restrictions,
    # the prompt and all overhead. Keep the cheapest measured cost per length.
    require(
        prices
        and all(
            type(k) is int and 1 <= k <= n and type(v) is int and v > 0
            for k, v in prices.items()
        ),
        "invalid prices",
    )
    costs = [0]
    paths = [()]
    for left in range(1, n + 1):
        cost, w = min((t + costs[max(0, left - w)], w) for w, t in prices.items())
        costs.append(cost)
        paths.append((w, *paths[max(0, left - w)]))
    for left, (cost, path) in enumerate(zip(costs, paths, strict=True)):
        require(
            sum(path) >= left and sum(prices[w] for w in path) == cost, "wrong witness"
        )
        require(
            all(cost - costs[max(0, left - w)] <= ns for w, ns in prices.items()),
            "bad lower bound",
        )
    return costs, paths


def divisible(prices, free, target):
    """Grant even fractions of complete operations at the best observed rate."""
    require(type(free) is int and 0 < free < N and target > 0, "bad timing budget")
    best = max(prices, key=lambda w: Fraction(w, prices[w]))
    ns = prices[best]
    # Sum the inequalities with any nonnegative coefficients. Even a
    # fractional schedule emitting N-free tokens must pay this much.
    require(all(w * ns <= best * t for w, t in prices.items()), "bad ratio")
    lower = Fraction((N - free) * ns, best)
    rate = (N - 1) * 10**9 / lower
    needed = max(0, 1 - rate / target)
    return best, lower, rate, needed


def report(free, prices, target):
    costs, paths = solve(prices)
    left = N - max(free)
    rates = [Fraction((N - 1) * 10**9, costs[N - i]) for i in free]
    best, lower, relaxed, needed = divisible(prices, max(free), target)
    require(costs[left] >= lower and max(rates) <= relaxed, "fractional bound violated")
    total = sum(costs[N - count] for count in free)
    pooled = Fraction(len(free) * (N - 1) * 10**9, total)
    threshold = next(
        i for i in range(1, N + 1) if costs[N - i] * target <= (N - 1) * 10**9
    )
    print(
        "10x target",
        round(float(target), 5),
        "first free count that can reach it",
        threshold,
    )
    print(
        "maximum credit",
        max(free),
        "suffix",
        left,
        "minimum ns",
        costs[left],
        "witness",
        paths[left] if len(paths[left]) <= 12 else sorted(Counter(paths[left]).items()),
    )
    print(
        "maximum",
        round(float(max(rates)), 4),
        "median of ceilings",
        round(float(median(rates)), 4),
        "pooled ceiling",
        round(float(pooled), 4),
        "tok/s",
    )
    print(
        "best individual operation",
        best,
        "tokens in",
        prices[best],
        "ns, fractional minimum",
        str(lower),
        "ns, maximum",
        round(float(relaxed), 4),
        "tok/s, time reduction required",
        f"{float(needed):.4%}",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="*", type=Path, default=[RESULTS / "first-event.jsonl.gz"]
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="include sweeps, warm replays and uncached baselines",
    )
    args = parser.parse_args()
    data = load(args.inputs)
    engine = data[0]["worker"]
    free, prices = check(data, engine)
    if args.full:
        pairs = [
            (
                RESULTS / (stem + "wide-steps.json.gz"),
                RESULTS / (stem + "warm-steps.json.gz"),
            )
            for stem in ("", "release-")
        ]
        restarts = RESULTS / "restarts.jsonl.gz"
        require(
            load([pairs[-1][0]])[0]["manifest"]["engine_sha256"] == engine,
            "different release",
        )
        for w, t in enumerate(verify(pairs), 1):
            prices[w] = min(prices.get(w, t), t)
        report(free, prices, cold_target(restarts, {engine}))
    report(free, prices, 10 * reference())


if __name__ == "__main__":
    main()
