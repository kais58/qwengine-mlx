"""Cross-check the greedy timing certificates and bound any serial reuse of their edges.

The relaxation charges the fastest observed time of each width everywhere.
It also removes thinking boundaries and makes a configurable prefix free.
Time and rate comparisons use integers or exact rationals.
"""

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median

from compare_speed import count, group, read
import verify_wide as study

DIRECTORY = Path(__file__).resolve().parent / "results/2026-12-13-studio"


def check_source(manifest, root):
    """Compare the instrumented verifier and sweep driver to a local source tree."""
    engine = root / "metal/qwengine_mlx"
    bench = root / "benchmarks/metal"
    h = hashlib.sha256()
    for file in sorted(engine.iterdir()):
        if file.suffix in {".py", ".metal"}:
            h.update(file.name.encode())
            h.update(file.read_bytes())
    if h.hexdigest() != manifest["engine_sha256"]:
        raise ValueError("inference sources differ from the measured build")
    driver = hashlib.sha256()
    for name in ("verify_wide.py", "verify_schedule.py", "traffic.py"):
        driver.update((bench / name).read_bytes())
    if driver.hexdigest() != manifest["driver_sha256"]:
        raise ValueError("measurement sources differ from the recorded driver")
    return h.hexdigest(), driver.hexdigest()


def threshold(high, allowed):
    """First feasible nonnegative integer for a monotone predicate."""
    if high < 0 or not allowed(high):
        raise ValueError("no feasible endpoint")
    low = -1
    while high - low > 1:
        i = (low + high) // 2
        if allowed(i):
            high = i
        else:
            low = i
    return high


def fastest(costs):
    """Make every measurement of a given width available at any prefix."""
    by_width = {}
    for row in costs:
        for width, ns in enumerate(row, 1):
            if type(ns) is not int or ns <= 0:
                raise ValueError("the library needs positive integer timings")
            if width not in by_width or ns < by_width[width]:
                by_width[width] = ns
    return [by_width[w] for w in range(1, len(by_width) + 1)]


def free_truncation(library):
    """A block can also emit any shorter prefix at the same price."""
    costs = list(library)
    for i in range(len(costs) - 2, -1, -1):
        costs[i] = min(costs[i], costs[i + 1])
    return costs


def cheapest(costs, caps, free=0):
    """Independent forward search from every free starting boundary."""
    if not 0 <= free < len(costs):
        raise ValueError("invalid prefix allowance")
    times = [0] * (free + 1) + [None] * (len(costs) - free)
    for start, (row, cap) in enumerate(zip(costs, caps, strict=True)):
        if not 1 <= cap <= min(len(row), len(costs) - start):
            raise ValueError("invalid block capacity")
        for width in range(1, cap + 1):
            end = start + width
            total = times[start] + row[width - 1]
            if times[end] is None or total < times[end]:
                times[end] = total
    return times[-1]


def lengths(library, n):
    """Exact time to produce each length with reusable, position-free costs."""
    if (
        type(n) is not int
        or n <= 0
        or not library
        or any(type(t) is not int or t <= 0 for t in library)
    ):
        raise ValueError("expected a positive length and nonempty cost table")
    dp = [0]
    for length in range(1, n + 1):
        dp.append(min(dp[-w] + t for w, t in enumerate(library[:length], 1)))
    return dp


def discount_threshold(library, remaining, budget):
    """Whole nanoseconds to subtract per block to fit a fixed streaming budget."""
    prices = free_truncation(library)
    if remaining <= 0 or not prices or min(prices) < 1 or budget < 0:
        raise ValueError("invalid discount problem")

    def fits(discount):
        # Every width can emit just one token, so zero is attainable
        # when at least one block becomes free.
        if discount >= prices[0]:
            return True
        return lengths([t - discount for t in prices], remaining)[-1] <= budget

    return threshold(prices[0], fits)


def first_feasible(dp, target):
    """Smallest first burst that leaves a reachable 10x streaming time.

    A first burst of f tokens gives f-1 tokens of free credit. The time
    must cover exactly n-f remaining tokens. Check all possible lengths,
    since a longer block can be cheaper than a shorter one.
    """
    n = len(dp) - 1
    budget = Fraction((n - 1) * 10**9, 1) / target
    return next(f for f in range(1, n + 1) if dp[n - f] <= budget)


def rate(tokens, ns):
    return Fraction(tokens * 10**9, ns)


def control():
    # Recover the clock at the client's recorded microsecond resolution.
    rows = read([study.REFERENCE / "before.jsonl.gz"], require_checked=True)
    speeds = []
    for key, r in rows.items():
        if group(key) == "open":
            t = round(1e6 * r["end"]) - round(1e6 * r["events"][0])
            speeds.append(rate(count(r) - 1, 1000 * t))
    if len(speeds) != 18:
        raise ValueError("expected 18 streaming baselines")
    return median(speeds)


def bound(table, source=None):
    data = json.loads(gzip.decompress(table.read_bytes()))
    if source:
        print(
            "verified engine and measurement source",
            *check_source(data["manifest"], source),
        )
    cases = data["cases"]
    study.check(cases)
    n, maximum = study.N, study.WIDTH
    library = fastest(row for r in cases.values() for row in r["ns"])
    if len(library) != maximum:
        raise ValueError("missing width")
    peak, width = max((rate(w, t), w) for w, t in enumerate(library, 1))
    target = 10 * control()
    print(f"10x target {float(target):.4f} tokens/s")
    for name in study.CASES:
        item = cases[name]
        values = [
            f"{float(rate(n, item[rule]['cost_ns'])):.2f}/"
            f"{float(rate(n, median(item[rule]['replay_ns']))):.2f}"
            for rule in study.METRICS
        ]
        print(name, "table/replay", *values)
    print(
        f"best ratio {width} rows / {library[width - 1]} ns = {float(peak):.4f} tokens/s"
    )
    # Check w/t <= W/T on every edge by cross multiplication.
    for name in study.CASES:
        item = cases[name]
        costs = item["ns"]
        if any(
            w * library[width - 1] > width * t
            for row in costs
            for w, t in enumerate(row, 1)
        ):
            raise ValueError("edge exceeds peak rate")
        for key, limits in study.rules(study.REFERENCE, name).items():
            for free in (0, 8, maximum):
                observed = cheapest(costs, limits, free)
                if observed != min(item[key]["potential"][: free + 1]):
                    raise ValueError(f"forward and reverse minima disagree for {name}")
    # The real decoder can sometimes accept seven rows of a faster
    # eight-row operation. Even a final overrun can be discarded here.
    complete = lengths(library, n)
    discounted = free_truncation(library)
    dp = lengths(discounted, n)
    for free in (0, 1, 8, maximum):
        credits = n - 1 if free else n
        caps = [min(maximum, n - i) for i in range(n)]
        full = cheapest([library] * n, caps, free)
        total = cheapest([discounted] * n, caps, free)
        if (
            full != min(complete[n - free :])
            or total != min(dp[n - free :])
            or total > full
        ):
            raise ValueError("different minima with reusable timings")
        serial = rate(credits, total)
        ceiling = peak * credits / (n - free)
        if serial > ceiling:
            raise ValueError("invalid library bound")
        print(
            f"free {free} credit {credits} full blocks {full} ns, "
            f"with free discards {total} ns, "
            f"{float(serial):.2f} tokens/s, ratio bound {float(ceiling):.2f}, "
            f"{float(100 * (1 - serial / target)):.2f}% less time needed to reach 10x"
        )
    required = max(1, ceil(n - (n - 1) * peak / target))
    first = first_feasible(dp, target)
    if first < required:
        raise ValueError("burst bypasses peak ratio bound")
    print("free prefix necessary at peak ratio", required)
    print("smallest feasible initial burst with reusable timings", first)
    # Give every step the same additional free time. The resulting
    # per-position lower bound still rules out the target below this
    # threshold, independently of which steps follow the free prefix.
    per_token = Fraction((n - 1) * 10**9, n - maximum) / target
    margin, bottleneck = min((t - w * per_token, w) for w, t in enumerate(library, 1))
    print(
        "per-block discount necessary with a free maximum prefix",
        f"{float(margin / 10**6):.4f} ms at width {bottleneck}",
    )
    budget = per_token * (n - maximum)
    exact = discount_threshold(library, n - maximum, budget)
    if exact < margin:
        raise ValueError("discount bypasses the per-position lower bound")
    print("minimum integer discount per block with free maximum prefix", exact, "ns")
    return peak


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "table", nargs="?", type=Path, default=DIRECTORY / "wide-steps.json.gz"
    )
    parser.add_argument(
        "--source",
        type=Path,
        metavar="REPO",
        help="compare the engine and measurement code to the original checkout",
    )
    args = parser.parse_args()
    bound(args.table, args.source)
