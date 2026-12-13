"""Verify two full timing sweeps and the best serial mixture with standard Python.

This is a statement about the measured edges. A new operation, an earlier
start or overlap between calls can change the answer. Use verify_wide.py for
the additional forecasts, route files, replays and MLX source checks.
"""

import argparse
from decimal import Decimal
from fractions import Fraction
import gzip
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent / "results"
RESULTS = ROOT / "2026-12-13-studio"
ORIGINAL = ROOT / "2026-12-12-studio"
N = 384
WIDTH = 128
CASES = {
    kind + "_" + effort
    for kind in ("code", "prose", "json")
    for effort in ("off", "high")
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def reference():
    """Read the 18 original HTTP clocks at their saved microsecond resolution."""
    rates = {}
    selected = {
        f"decode/{case.replace('_', '/')}/{i}" for case in CASES for i in range(3)
    }
    with gzip.open(ORIGINAL / "before.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line, parse_float=Decimal)
            key = r["case"]
            if key not in selected:
                continue
            require(
                key not in rates
                and r["status"] == 200
                and r["stream_checked"] is True
                and r["usage"]["completion_tokens"] == N
                and r["events"] == sorted(r["events"])
                and len(r["events"]) >= 2,
                "invalid reference request",
            )
            us = (r["end"] - r["events"][0]) * 1_000_000
            require(us > 0 and int(us) == us, "invalid event clock")
            rates[key] = Fraction((N - 1) * 1_000_000, int(us))
    require(
        set(rates) == selected,
        "missing reference stream",
    )
    return median(rates.values())


def verify_path(rows, entry):
    """Check the saved lower bound and its attainment, with no solver imports."""
    p = entry["potential"]
    require(
        len(p) == len(rows) + 1
        and p[-1] == 0
        and p[0] == entry["cost_ns"]
        and all(type(x) is int and x >= 0 for x in p),
        "invalid endpoints",
    )
    for i, row in enumerate(rows):
        require(
            row
            and all(type(x) is int and x > 0 for x in row)
            and i + len(row) <= len(rows),
            "invalid measured edge",
        )
        require(
            p[i] == min(t + p[i + w] for w, t in enumerate(row, 1)),
            "invalid suffix bound",
        )
    i = spent = 0
    for w in entry["widths"]:
        require(
            type(w) is int and i < len(rows) and 1 <= w <= len(rows[i]),
            "invalid chosen width",
        )
        spent += rows[i][w - 1]
        i += w
    require(i == len(rows) and spent == p[0], "path does not attain the bound")
    return spent


def check_sweep(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    cases = data["cases"]
    require(set(cases) == CASES, "missing cases")
    best = {}
    optimum = []
    blocks = positions = 0
    for name, item in cases.items():
        rows = item["ns"]
        require(len(rows) == N, "incomplete sweep")
        for i, row in enumerate(rows):
            # Preserve the isolated reasoning delimiter on high effort.
            boundary = 96 if name.endswith("_high") and i < 96 else N
            if name.endswith("_high") and i == 96:
                boundary = 97
            require(len(row) == min(WIDTH, boundary - i), "missing or extra edge")
            for w, ns in enumerate(row, 1):
                blocks += 1
                positions += w
                if w not in best or ns < best[w]:
                    best[w] = ns
        cost = verify_path(rows, item["perfect128"])
        optimum.append(Fraction(N * 10**9, cost))
    require((blocks, positions) == (222867, 12881571), "wrong sweep size")
    print(
        path.name,
        blocks,
        "edges",
        positions,
        "positions",
        f"median perfect schedule {float(median(optimum)):.3f} tok/s",
    )
    return data["manifest"], [best[w] for w in range(1, WIDTH + 1)]


def mix(prices, n):
    """Any quote is reusable at any position and can run past the final token."""
    require(
        prices and all(type(x) is int and x > 0 for x in prices),
        "bad operation library",
    )
    costs = [0]
    take = [0]
    for left in range(1, n + 1):
        total, width = min(
            (t + costs[max(0, left - w)], w) for w, t in enumerate(prices, 1)
        )
        costs.append(total)
        take.append(width)
    return costs, take


def report(prices, free, target):
    """Compare exact rational rates and show one least-cost schedule."""
    costs, take = mix(prices, N)
    left = N - free
    path = []
    while left > 0:
        w = take[left]
        path.append(w)
        left -= w
    ns = costs[N - free]
    require(
        sum(prices[w - 1] for w in path) == ns and sum(path) >= N - free, "bad witness"
    )
    tokens = N - 1 if free else N
    speed = Fraction(tokens * 10**9, ns)
    # Every block has rate at most the maximum individual ratio.
    peak = max(Fraction(w * 10**9, t) for w, t in enumerate(prices, 1))
    require(speed * (N - free) <= peak * tokens, "peak ratio violated")
    first = next(i for i in range(1, N + 1) if costs[N - i] * target <= (N - 1) * 10**9)
    print(
        "free",
        free,
        "widths",
        path,
        "minimum ns",
        ns,
        f"rate {float(speed):.4f} tok/s",
        "reaches target",
        speed >= target,
    )
    return first


def check(paths, free):
    target = 10 * reference()
    print(f"10x target {float(target):.6f} tok/s")
    meta = None
    prices = None
    engines = set()
    for path in paths:
        manifest, minimum = check_sweep(path)
        source = manifest.pop("engine_sha256")
        require(source not in engines, "duplicate build")
        engines.add(source)
        require(
            not meta or meta == manifest, "different model, prompts, device or driver"
        )
        meta = manifest
        prices = minimum if prices is None else list(map(min, prices, minimum))
    require(prices is not None, "no timings supplied")
    peak, w = max((Fraction(w * 10**9, d), w) for w, d in enumerate(prices, 1))
    print(
        "fastest rate", w, "rows in", prices[w - 1], "ns", f"= {float(peak):.4f} tok/s"
    )
    for count in free:
        first = report(prices, count, target)
    print("smallest free first burst for 10x in this mixture", first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sweeps",
        nargs="*",
        type=Path,
        default=[
            RESULTS / "wide-steps.json.gz",
            RESULTS / "release-wide-steps.json.gz",
        ],
    )
    parser.add_argument(
        "--free",
        type=int,
        action="append",
        help="first tokens supplied for free, repeatable",
    )
    args = parser.parse_args()
    if args.free and any(v < 0 or v >= N for v in args.free):
        parser.error("free prefix must be between 0 and 383")
    check(args.sweeps, args.free or [0, 1, 8, 128])
