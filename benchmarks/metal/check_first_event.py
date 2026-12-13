"""Check the causal first-event markers and solve the mixed timing problem.

Each charged operation starts after the client marker and with no earlier
GPU lookahead pending. A consecutive pipeline of single tokens is charged
as a unit through the call that drains it. The operation library can also
include both sweeps, the additional forecast timings and entire replays.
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
from check_ceiling import (
    CASES,
    N,
    ORIGINAL,
    RESULTS,
    WIDTH,
    reference,
    require,
    verify_path,
)  # noqa: E402
from compare_restarts import ROW, load  # noqa: E402
from replay_wide import POLICIES, cold_target, verify  # noqa: E402
from restart_suite import digest, open_requests  # noqa: E402


def segments(row, *, max_width=WIDTH):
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
            and 1 <= kept <= width <= min(max_width, N - at)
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


def add_replays(prices, case, policies):
    """A measured replay is also a legal, freely truncatable 384-token unit."""
    times = []
    for policy in policies:
        entry = case[policy]
        offset = cost = 0
        for w in entry["widths"]:
            require(
                type(w) is int and offset < N and 1 <= w <= len(case["ns"][offset]),
                "invalid replay step",
            )
            cost += case["ns"][offset][w - 1]
            offset += w
        require(offset == N and cost == entry["cost_ns"], "wrong replay path")
        samples = entry["replay_ns"]
        require(
            len(samples) == 3 and all(type(t) is int and t > 0 for t in samples),
            "invalid replay clock",
        )
        times.extend(samples)
    prices[N] = min(times + ([prices[N]] if N in prices else []))
    return len(times)


def augment(prices, sweeps, forecast):
    """Combine all independent operation clocks for the same six answers.

    verify() has already checked sweep settings, widths and warm step prices.
    Here we also admit the shorter forecast sweep and each complete replay.
    The NumPy verifier separately checks the forecast policy at each offset.
    """
    ref = sweeps[-1]
    require(
        all(forecast["manifest"][k] == v for k, v in ref["manifest"].items())
        and set(forecast["cases"]) == CASES,
        "different forecast sweep",
    )
    edges = replays = 0
    for name in CASES:
        case = forecast["cases"][name]
        for sweep in sweeps:
            item = sweep["cases"][name]
            require(item["reference"] == case["reference"], "different reference")
            replays += add_replays(prices, item, POLICIES)
        rows = case["ns"]
        full = ref["cases"][name]["ns"]
        require(len(rows) == len(full) == N, "short forecast table")
        verify_path(rows, case["ideal"])
        for r, limit in zip(rows, full, strict=True):
            require(len(r) <= len(limit), "forecast width outside the full sweep")
            for w, t in enumerate(r, 1):
                edges += 1
                prices[w] = min(prices.get(w, t), t)
        replays += add_replays(prices, case, ("ideal", "recorded"))
    return edges, replays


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


def compare_clocks(prices, free, stamps):
    """Compare with every original request, even the slowest one.

    Give away all prompt work. Charge every generated token for whole-request
    time and only the suffix after the most generous marker for decode.
    """
    require(len(stamps) == 108 and 0 < free < N, "incomplete clock comparison")
    costs, _ = solve(prices)
    for phase, start, rows in (("wall", 0, N), ("decode", 1, N - free)):
        # Favor the candidate by adding one microsecond of rounding
        # allowance to both clocks of each original stream.
        elapsed = [1000 * (ts[-1] - ts[start] + 1) for ts in stamps]
        control_ns = median(map(Fraction, elapsed))
        lower = min(Fraction(rows * t, w) for w, t in prices.items())
        require(lower <= costs[rows], "invalid fractional bound")
        yield dict(
            phase=phase,
            charged=rows,
            median_ns=control_ns,
            min_ns=costs[rows],
            gain=control_ns / costs[rows],
            fractional_gain=control_ns / lower,
            slowest_gain=max(elapsed) / lower,
            below_10=sum(d < 10 * lower for d in elapsed),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="*", type=Path, default=[RESULTS / "first-event.jsonl.gz"]
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="include both full sweeps, the forecast sweep, replays and uncached baselines",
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
        tables = [load([p])[0] for p, _ in pairs]
        require(tables[-1]["manifest"]["engine_sha256"] == engine, "different release")
        for w, t in enumerate(verify(pairs), 1):
            prices[w] = min(prices.get(w, t), t)
        forecast = load([RESULTS / "forecast-steps.json.gz"])[0]
        edges, replays = augment(prices, tables, forecast)
        print(edges, "additional forecast steps and", replays, "complete replays")
        print("Uncached baseline")
        target = cold_target(restarts, {engine})
        report(free, prices, target)
        stamps = [
            r["us"]
            for trial in load([restarts])
            for run in trial["runs"]
            if run["profile"] == "original"
            for r in run["rows"][18:]
        ]
        for result in compare_clocks(prices, max(free), stamps):
            print(
                {
                    k: round(float(v), 6) if isinstance(v, Fraction) else v
                    for k, v in result.items()
                }
            )
    print("Original baseline")
    report(free, prices, 10 * reference())


if __name__ == "__main__":
    main()
