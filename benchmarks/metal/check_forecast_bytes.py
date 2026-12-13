"""How often would a better predictor need to beat the measured agreements?

Hold committed expert routes and the six exact answers fixed. A pass that
keeps more positions than the recorded forecast envelope costs one upgrade.
The upgrade can use any length allowed by an otherwise perfect neural draft.
Price target and optional draft reads as in traffic.py, with no other costs.
All thresholds below are properties of this finite optimization problem.
"""

from bisect import bisect_left
from fractions import Fraction
import gzip
from itertools import combinations, pairwise
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "metal")]
from check_bound import committed  # noqa: E402
from check_first_event import check as markers  # noqa: E402
from compare_restarts import load  # noqa: E402
from forecast_limit import (  # noqa: E402
    CASES,
    DEST,
    N,
    REFERENCE,
    WIDTH,
    check,
    envelopes,
    matches,
    prompt_runs,
    require,
)
from qwengine_mlx.history import continuation  # noqa: E402
from replay_wide import cold_target  # noqa: E402
from traffic import encode, optimum, schedule  # noqa: E402
from verify_schedule import capacities  # noqa: E402


def upgrade_curve(prices, recorded, free):
    """Minimum bytes at each upgrade budget, including an arbitrary free prefix."""
    n = len(recorded)
    require(type(free) is int and 0 <= free < n and len(prices) == n, "bad free prefix")
    for i, (cost, bound) in enumerate(zip(prices, recorded, strict=True)):
        require(
            type(bound) is int
            and 1 <= bound <= len(cost) <= n - i
            and all(type(t) is int and t > 0 for t in cost),
            "invalid prices or agreement",
        )
    # Every upgrade covers at least two positions. The full budget therefore
    # includes every path under the ideal forecast envelope.
    size = 1 + n // 2
    ceiling = 1 + sum(c[0] for c in prices)
    require(ceiling + max(map(max, prices)) < 2**63, "unsafe integer range")
    suffix = np.full((n + 1, size), ceiling, dtype=np.int64)
    suffix[n, :] = 0
    for i in reversed(range(n)):
        for w, cost in enumerate(prices[i], 1):
            fee = int(w > recorded[i])
            slot = suffix[i, fee:]
            np.minimum(slot, suffix[i + w, : size - fee] + cost, out=slot)
    verify_potential(prices, recorded, suffix.tolist())
    return suffix[: free + 1].min(axis=0).tolist()


def verify_potential(prices, recorded, potential):
    """Check all edge inequalities and an attaining edge at every state."""
    size = 1 + len(prices) // 2
    require(
        len(potential) == len(prices) + 1 and potential[-1] == [0] * size,
        "bad endpoint",
    )
    for i, (choices, bound) in enumerate(zip(prices, recorded, strict=True)):
        row = potential[i]
        require(
            len(row) == size and all(type(t) is int and t > 0 for t in row),
            "bad potential",
        )
        require(all(a >= b for a, b in pairwise(row)), "increasing cost")
        tight = [False] * size
        for w, cost in enumerate(choices, 1):
            fee = int(w > bound)
            other = potential[i + w]
            for b in range(fee, size):
                value = cost + other[b - fee]
                if row[b] > value:
                    raise ValueError("edge violates lower bound")
                if row[b] == value:
                    tight[b] = True
        require(all(tight), "unattained cost")


def median_budget(curves, target):
    """Fewest upgrades for median rate >= target among six independent jobs."""
    require(
        len(curves) == 6
        and target > 0
        and all(
            rates
            and all(x > 0 and isinstance(x, Fraction) for x in rates)
            and all(x <= y for x, y in pairwise(rates))
            for rates in curves
        ),
        "expected six nondecreasing rational rate curves",
    )
    # Sorted rates r[2],r[3] straddle the median. At least four must be
    # >= x and at least three of these must be >= 2*target-x, for some
    # x <= target. Conversely these conditions suffice. In a feasible
    # solution take x=min(r[2],target), so only finitely many x matter.
    values = {target} | {x for row in curves for x in row if x < target}
    best = None
    for x in values:
        high = 2 * target - x
        weak = [bisect_left(row, x) for row in curves]
        strong = [bisect_left(row, high) for row in curves]
        for triple in combinations(range(6), 3):
            if any(strong[i] >= len(curves[i]) for i in triple):
                continue
            for fourth in range(6):
                if fourth in triple or weak[fourth] >= len(curves[fourth]):
                    continue
                needed = [0] * 6
                for i in triple:
                    needed[i] = strong[i]
                needed[fourth] = weak[fourth]
                key = (sum(needed), needed)
                if best is None or key < best:
                    best = key
    if best is None:
        require(median(row[-1] for row in curves) < target, "missed threshold")
        return None
    reached = [row[b] for row, b in zip(curves, best[1], strict=True)]
    require(median(reached) >= target, "bad allocation")
    return best


def pooled_budget(costs, allowance):
    """Fewest upgrades over all jobs for a given total byte allowance."""
    require(allowance > 0, "bad allowance")
    current = [0]
    for row in costs:
        require(
            row
            and all(type(t) is int and t > 0 for t in row)
            and all(x >= y for x, y in pairwise(row)),
            "bad cost curve",
        )
        updated = [None] * (len(current) + len(row) - 1)
        for a, x in enumerate(current):
            for b, y in enumerate(row):
                value = x + y
                if updated[a + b] is None or value < updated[a + b]:
                    updated[a + b] = value
        current = updated
    return next((k for k, value in enumerate(current) if value <= allowance), None)


def nonneural(case, classes):
    """Free copies, periodic predictions and a correction at every position."""
    answer = classes["answer"]
    runs, _ = prompt_runs(classes["prompt"], answer)
    for i, cap in enumerate(capacities(case, WIDTH)):
        for w in (64, WIDTH):
            guess = continuation(answer[:i], 0, min(w, cap) - 1)
            runs[i] = max(runs[i], 1 + matches(answer[i:], guess))
        runs[i] = min(cap, runs[i])
    return runs


def price_routes(rows, bits, caps, gratis, free, shared, expert, draft, credit):
    require(
        len(rows) == len(bits) == len(gratis) == N and credit < shared,
        "wrong cost model",
    )
    prices = []
    for i, (a, b, c) in enumerate(
        zip(gratis, caps["recorded"], caps["ideal"], strict=True)
    ):
        require(1 <= a <= b <= c, "non-neural proposal outside agreement")
        group = set()
        line = []
        for w in range(1, c + 1):
            group.update(rows[i + w - 1])
            cost = shared + len(group) * expert - credit
            if w > a:
                cost += max(0, draft - credit)
            line.append(cost)
        prices.append(line)
    costs = upgrade_curve(prices, caps["recorded"], free)
    # The independent bit-vector optimizer uses the reverse traversal
    # and accepts no upgrade count. Check both endpoints of the curve.
    for label, k in (("recorded", 0), ("ideal", -1)):
        value, _ = optimum(
            bits,
            shared,
            expert,
            WIDTH,
            credit,
            caps=caps[label],
            free_start=free,
            lookup=gratis,
            draft_bytes=draft,
        )
        require(costs[k] == value, "price or route mismatch")
    return costs


def inputs():
    trace = DEST / "history-routes.npz"
    study = json.loads(gzip.decompress((DEST / "forecast-steps.json.gz").read_bytes()))
    check(study, REFERENCE, trace, ROOT)
    engine = study["manifest"]["engine_sha256"]
    credited, _ = markers(load([DEST / "first-event.jsonl.gz"]), engine)
    restarts = DEST / "restarts.jsonl.gz"
    target = cold_target(restarts, {engine})
    clocks = []
    for trial in load([restarts]):
        for run in trial["runs"]:
            if run["profile"] == "original":
                clocks.extend(r["us"][-1] - r["us"][1] for r in run["rows"][18:])
    require(len(clocks) == 108 and min(clocks) > 0, "missing original")
    pool = Fraction(10 * len(clocks) * (N - 1) * 10**6, sum(clocks))
    tasks = []
    with (
        np.load(trace, allow_pickle=False) as r,
        np.load(REFERENCE / "precision-agreement.npz", allow_pickle=False) as p,
    ):
        for name in CASES:
            rounds = r[name + "_rounds"]
            classes = study["cases"][name]["symbols"]
            caps, _ = envelopes(name, classes, p[name], rounds)
            free = nonneural(name, classes)
            rows = committed(r[name], rounds)
            bits, _, _ = schedule(encode(r[name]), rounds, 0, 0, 0)
            tasks.append((rows, bits, caps, free))
    return tasks, target, pool, max(credited)


def main():
    items, target, pool, free = inputs()
    weights = json.loads((REFERENCE / "weights.json").read_bytes())
    shared, expert = sum(weights["dense"].values()), weights["expert"]
    require(
        shared + 320 * expert == weights["one_row"] == 1936607488 and expert == 1769472,
        "inventory",
    )
    log = json.loads((DEST / "history-audit.json").read_bytes())
    entries = [r for r in log["results"] if "case" in r]
    require(
        [r["case"] for r in entries] == list(CASES)
        and all(
            r["draft_weights"] == dict(q8=284098560, q4=weights["dense"]["lm_head"])
            for r in entries
        ),
        "draft inventory",
    )
    fee = sum(entries[0]["draft_weights"].values())
    print(
        "10x targets",
        float(target),
        "median",
        float(pool),
        "pooled",
        free,
        "positions free",
    )
    for credit_mib, draft in ((0, 0), (0, fee), (128, fee), (256, fee)):
        credit = credit_mib * 2**20
        sizes = [
            price_routes(*task, free, shared, expert, draft, credit) for task in items
        ]
        for gb in (546, 600):
            allowance = (N - 1) * gb * 10**9
            curves = [[Fraction(allowance, k) for k in seq] for seq in sizes]
            count = median_budget(curves, target)
            pooled = pooled_budget(sizes, 6 * allowance / pool)
            print(gb, "GB/s", credit_mib, "MiB", "draft", draft)
            for label, index in (("recorded", 0), ("perfect", -1)):
                upper = median(row[index] for row in curves)
                together = Fraction(6 * allowance, sum(row[index] for row in sizes))
                print(
                    label,
                    "median",
                    round(float(upper), 3),
                    "pooled",
                    round(float(together), 3),
                )
            print("minimum upgrades, median", count, "pooled", pooled, flush=True)


if __name__ == "__main__":
    main()
