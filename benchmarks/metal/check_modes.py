"""Certify optimistic schedules across two greedy policies on recorded answers.

Give any prefix its best possible current proposal, including seven perfect
neural guesses and a free target correction. Allow either arithmetic at any
position. Ignore numerical disagreement, draft cost and the cost of discarded
proposals. A measured price is reusable anywhere, even on another answer.
"""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "metal")]

from check_first_event import RESULTS, ROW, augment, check as markers, segments  # noqa: E402
from compare_restarts import load, signature  # noqa: E402
from mode_sweep import FAST_WIDTH, allowances, check as check_sweep  # noqa: E402
from replay_wide import cold_target, verify  # noqa: E402
from verify_wide import CASES, N, WIDTH  # noqa: E402
from check_ceiling import require  # noqa: E402
from verify_schedule import certify, plan  # noqa: E402


def minimum(caps, prices):
    """Return every suffix optimum and a path, checking with a forward search."""
    n = len(caps)
    require(
        n and all(type(k) is int and 1 <= k <= n - i for i, k in enumerate(caps)),
        "bad accepted lengths",
    )
    # A longer measured block may be cheaper. Permit free truncation.
    require(
        prices
        and all(
            type(w) is int and type(t) is int and t > 0 and w > 0
            for w, t in prices.items()
        ),
        "bad operation",
    )
    require(max(prices) >= max(caps), "missing price for a long block")
    least = [
        min(t for w, t in prices.items() if w >= k) for k in range(1, max(caps) + 1)
    ]
    costs = [least] * n
    entry = plan(costs, caps)
    certify(costs, caps, entry)
    suffix = entry["potential"]
    prefix = [None] * (n + 1)
    prefix[0] = 0
    for i, c in enumerate(caps):
        require(
            any(suffix[i] - suffix[i + k] == least[k - 1] for k in range(1, c + 1)),
            "loose suffix",
        )
        for k in range(1, c + 1):
            candidate = prefix[i] + least[k - 1]
            if prefix[i + k] is None or candidate < prefix[i + k]:
                prefix[i + k] = candidate
    require(prefix[n] == suffix[0], "inconsistent search")
    return entry


def unroll(row, limits, prices, *, fast):
    """Assign a price to each aligned operation, including one-row pipelines."""
    _, free, parts = segments(row, max_width=FAST_WIDTH if fast else WIDTH)
    widths = {}
    for offset, width, kept, *_ in row["steps"]:
        room, matching, other = limits[offset]
        require(
            width <= room and kept <= (other if fast else matching),
            "observed block outside proposal bound",
        )
        widths[offset] = width
    for start, kept, ns in parts:
        if widths[start] == 1:
            # A segment starting with a single step and a pending prediction
            # cannot contain a verification block until the lookahead drains.
            require(
                all(widths[i] == 1 for i in range(start, start + kept)), "bad pipeline"
            )
            width = 1
            ns //= kept
        else:
            width = widths[start]
        require(ns > 0, "empty operation")
        prices[width] = min(prices.get(width, ns), ns)
    return free


@lru_cache(None)
def limits_for(case, encoded):
    return allowances(case, json.loads(encoded))


def observe(regular, fast, reference, origins, prices, engine):
    """Tie every observed response to a plain benchmark without instrumentation."""
    require(len(regular) == len(fast) == len(origins) == 6, "missing HTTP launches")
    traces = {}
    encodings = {}
    for trial, (a, b, control) in enumerate(
        zip(regular, fast, origins, strict=True), 1
    ):
        require(
            control["trial"] == a["trial"] == b["trial"] == trial
            and a["worker"] == b["worker"] == engine
            and set(b) == {"worker", "trial", "override", "rows"}
            and b["override"] == {"match_greedy": False}
            and b["override"]["match_greedy"] is False,
            "wrong probe",
        )
        original = {r["profile"]: r["rows"][18:] for r in control["runs"]}
        for name, probe in (("matching", a), ("fast", b)):
            override = name == "fast"
            end = 0
            require(len(probe["rows"]) == 18, "incomplete launch")
            for row, base in zip(probe["rows"], original[name], strict=True):
                fields = {"steps", "classes"} if override else {"steps"}
                require(
                    set(row) == ROW | fields
                    and all(row[k] == base[k] for k in ROW - {"us"})
                    and signature(row) == signature(base)
                    and row["tokens"] == N
                    and row["cached"] == 0
                    and row["finish"] == "length",
                    "observed output changed",
                )
                us = row["us"]
                require(
                    len(us) >= 4
                    and all(type(t) is int for t in us)
                    and us == sorted(us)
                    and us[0] >= end
                    and us[-1] > us[1],
                    "bad timestamps",
                )
                end = us[-1]
                _, task, effort, _ = row["case"].split("/")
                case = f"{task}_{effort}"
                normal = reference[case]["classes"]
                classes = row["classes"] if override else normal
                require(
                    classes["prompt"] == normal["prompt"]
                    and len(classes["prompt"]) == row["prompt"],
                    "prefix differs",
                )
                encoding = json.dumps(classes, sort_keys=True)
                require(
                    encodings.setdefault((name, case), encoding) == encoding,
                    "answer classes changed between repetitions",
                )
                limits = limits_for(case, encoding)
                free = unroll(row, limits, prices, fast=override)
                k = (name, case)
                bounds, credits = traces.setdefault(k, (limits, []))
                require(limits == bounds, "inconsistent forecasts")
                credits.append(free)
    require(
        len(traces) == 2 * len(CASES) and all(len(c) == 18 for _, c in traces.values()),
        "wrong trace count",
    )
    return traces


def frontier(traces, prices, credit):
    """Certify calls and integer time even if the two policies can be mixed."""
    coupons = {}
    for key, (bounds, _) in sorted(traces.items()):
        caps = [max(a, b) for _, a, b in bounds]
        calls = minimum(caps, {N: 1})
        time = minimum(caps, prices)
        i = min(range(credit + 1), key=time["potential"].__getitem__)
        # Count every activation started before the marker, plus any
        # ordinary chain until its outstanding work drained, as free.
        suffix = minimum(caps[i:], prices)
        require(suffix["cost_ns"] == time["potential"][i], "wrong suffix")
        coupons[key] = dict(
            width=max(caps),
            calls=calls["cost_ns"],
            charged_calls=min(calls["potential"][: credit + 1]),
            full_ns=time["cost_ns"],
            free=i,
            ns=suffix["cost_ns"],
            witness=sorted(Counter(suffix["widths"]).items()),
        )
    return coupons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    args = p.parse_args()
    r = args.results
    (study,) = load([r / "mode-sweep.json.gz"])
    engine = study["manifest"]["engine_sha256"]
    prices = check_sweep(study)
    paths = [
        (r / (prefix + "wide-steps.json.gz"), r / (prefix + "warm-steps.json.gz"))
        for prefix in ("", "release-")
    ]
    for w, ns in enumerate(verify(paths), 1):
        prices[w] = min(prices.get(w, ns), ns)
    tables = [load([a])[0] for a, _ in paths]
    (forecast,) = load([r / "forecast-steps.json.gz"])
    ident = study["manifest"].copy()
    require(
        ident.pop("probe_sha256")
        == sha256(Path(__file__).with_name("mode_sweep.py").read_bytes()).hexdigest()
        and ident == tables[-1]["manifest"],
        "different mode-sweep inputs",
    )
    augment(prices, tables, forecast)
    require(
        all(
            study["cases"][c]["classes"] == forecast["cases"][c]["symbols"]
            for c in CASES
        ),
        "different reference classes",
    )
    regular = load([r / "first-event.jsonl.gz"])
    fast = load([r / "first-fast.jsonl.gz"])
    markers(regular, engine)
    cold = r / "restarts.jsonl.gz"
    target = cold_target(cold, {engine})
    traces = observe(regular, fast, study["cases"], load([cold]), prices, engine)
    counts = Counter(i for _, credits in traces.values() for i in credits)
    free = max(counts)
    print("credited prefixes", sorted(counts.items()), "10x target", float(target))
    report = frontier(traces, prices, free)
    for k, record in report.items():
        print(*k, record)
    for label in ("matching", "fast"):
        rows = [report[label, c] for c in CASES]
        for phase, n, key in (("all", N, "full_ns"), ("suffix", N - 1, "ns")):
            rates = [Fraction(n * 10**9, r[key]) for r in rows]
            print(
                label,
                phase,
                "median",
                round(float(median(rates)), 3),
                "best",
                round(float(max(rates)), 3),
                "pooled",
                round(n * len(rows) * 1e9 / sum(r[key] for r in rows), 3),
            )
        print(
            label,
            "calls before free prefix",
            sum(r["calls"] for r in rows),
            "after",
            sum(r["charged_calls"] for r in rows),
        )
    fastest = max(Fraction((N - 1) * 10**9, r["ns"]) for r in report.values())
    print("best ratio to 10x target", round(float(fastest / target), 5))


if __name__ == "__main__":
    main()
