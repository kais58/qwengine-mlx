"""Time each step on a continuous optimal schedule, with and without cache copies.

With --measure, use a single (sweep, new output path) pair and its original
engine on the M4 Max. For analysis, give the saved pairs to plain Python.
The comparison combines timings only for the same prompts, GPU and driver.
"""

import argparse
from copy import deepcopy
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_ceiling import N, WIDTH, check_sweep, reference, report, require  # noqa: E402

POLICIES = ("perfect128", "perfect8", "recorded")
PAIRS = 6


def sequence():
    for i in range(PAIRS):
        # Alternate which treatment goes first, rotating the policies.
        j = i % len(POLICIES)
        for policy in POLICIES[j:] + POLICIES[:j]:
            modes = ("direct", "clone")
            for mode in modes if (i + POLICIES.index(policy)) % 2 == 0 else modes[::-1]:
                yield i + 1, policy, mode


def replay(row, tokens, widths, mode):
    import mlx.core as mx
    from verify_wide import timed

    i = 0
    parts = []
    then = perf_counter_ns()
    for w in widths:
        if mode == "clone":
            # Keep the old state alive during this call, like an isolated
            # edge. Exclude the copy and the barrier from the edge timer.
            old = row.cache
            row.cache = deepcopy(old)
            mx.eval([s.state for s in row.cache])
        parts.append(timed(row, tokens, i, w))
        if mode == "clone":
            del old
        row.tokens.extend(tokens[i : i + w])
        i += w
    elapsed = perf_counter_ns() - then
    require(i == len(tokens) == N, "incomplete path")
    return dict(ns=parts, wall_ns=elapsed)


def measure(checkpoint, sweep, output):
    import asyncio
    import mlx.core as mx
    import verify_wide as wide
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.options import decode_buffers

    require(not output.exists(), "use a fresh result file")
    table = json.loads(gzip.decompress(sweep.read_bytes()))
    wide.check(table["cases"])
    mx.set_cache_limit(1024**3)
    model, tokenizer, _ = load_engine(checkpoint, "gpu")
    examples = asyncio.run(wide.references(model, tokenizer))
    options = decode_buffers(True, 1)
    identity = wide.fingerprint(checkpoint, options, examples)
    require(identity == table["manifest"], "sweep inputs or engine changed")
    cases = {}
    for case, (request, tokens, digests) in examples.items():
        entry = table["cases"][case]
        require(entry["reference"] == digests, "reference changed")
        records = []
        for i, policy, mode in sequence():
            row = wide.fresh(model, tokenizer, options, request)
            result = replay(row, tokens, entry[policy]["widths"], mode)
            records.append(dict(pair=i, policy=policy, mode=mode, **result))
            del row
        cases[case] = records
        print("complete", case, len(records), "passes", flush=True)
    payload = dict(sweep_sha256=sha256(sweep.read_bytes()).hexdigest(), cases=cases)
    with output.open("xb") as f:
        f.write(gzip.compress(wide.encode(payload), mtime=0))


def read_replays(sweep, path, prices):
    """Check every replay against the exact path in its source table."""
    table = json.loads(gzip.decompress(sweep.read_bytes()))
    result = json.loads(gzip.decompress(path.read_bytes()))
    require(
        set(result) == {"sweep_sha256", "cases"}
        and result["sweep_sha256"] == sha256(sweep.read_bytes()).hexdigest(),
        "wrong source sweep",
    )
    require(set(result["cases"]) == set(table["cases"]), "missing cases")
    count = 0
    for case, records in result["cases"].items():
        entry = table["cases"][case]
        durations = {(p, m): [] for p in POLICIES for m in ("direct", "clone")}
        for record, (i, p, m) in zip(records, sequence(), strict=True):
            ns, wall = record["ns"], record["wall_ns"]
            require(
                record == dict(pair=i, policy=p, mode=m, ns=ns, wall_ns=wall),
                "bad replay order",
            )
            require(
                type(wall) is int
                and all(type(t) is int and t > 0 for t in ns)
                and sum(ns) <= wall,
                "invalid replay times",
            )
            widths = entry[p]["widths"]
            require(sum(widths) == N, "incomplete schedule")
            offset = cost = 0
            for w, t in zip(widths, ns, strict=True):
                require(
                    type(w) is int
                    and 1 <= w <= len(entry["ns"][offset])
                    and (p != "perfect8" or w <= 8),
                    "invalid step",
                )
                prices[w - 1] = min(prices[w - 1], t)
                cost += entry["ns"][offset][w - 1]
                offset += w
                count += 1
            require(cost == entry[p]["cost_ns"], "wrong source cost")
            durations[p, m].append((sum(ns), wall))
        for p in POLICIES:
            ns = [entry[p]["cost_ns"]]
            for m in ("direct", "clone"):
                steps, wall = zip(*durations[p, m], strict=True)
                ns.extend([median(steps), median(wall)])
            print(
                case,
                p,
                "table, direct steps and wall, clone steps and wall",
                *(round(N * 1e9 / t, 2) for t in ns),
            )
    return count


def cold_target(restarts, engines):
    """Cross-check the original 10x target on fresh servers without prefix caching."""
    from compare_restarts import compare, expected, load

    data = load([restarts])
    root = Path(__file__).resolve().parents[2]
    compare(data, list(expected(root)))
    rates = []
    for trial in data:
        for run in trial["runs"]:
            if run["profile"] != "original":
                require(run["worker"] in engines, "different release in restarts")
                continue
            for r in run["rows"][18:]:
                require(r["tokens"] == N and r["finish"] == "length", "short baseline")
                elapsed = r["us"][-1] - r["us"][1]
                rates.append(Fraction((N - 1) * 1_000_000, elapsed))
    require(len(rates) == 108, "missing cold observations")
    return 10 * median(rates)


def verify(paths, restarts=None):
    previous = None
    engines = set()
    best = None
    count = 0
    for sweep, path in paths:
        manifest, prices = check_sweep(sweep)
        engine = manifest.pop("engine_sha256")
        require(
            engine not in engines and (previous is None or manifest == previous),
            "duplicate engine or different conditions",
        )
        engines.add(engine)
        previous = manifest
        count += read_replays(sweep, path, prices)
        best = prices if best is None else list(map(min, prices, best))
    require(best is not None and len(best) == WIDTH, "missing operation prices")
    peak, w = max((Fraction(w * 10**9, d), w) for w, d in enumerate(best, 1))
    print(
        count,
        "extra steps, peak width",
        w,
        "time",
        best[w - 1],
        "ns",
        round(float(peak), 4),
        "tok/s",
    )
    targets = {"original": 10 * reference()}
    if restarts:
        targets["no cache"] = cold_target(restarts, engines)
    for label, target in targets.items():
        print(label, "target", round(float(target), 6))
        for free in (0, 8, 128):
            first = report(best, free, target)
        print("smallest free burst for 10x", first)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("SWEEP", "REPLAYS"),
    )
    parser.add_argument("--measure", type=Path, metavar="CHECKPOINT")
    parser.add_argument(
        "--restarts", type=Path, help="also check the cache-free HTTP baseline"
    )
    args = parser.parse_args()
    if args.measure and args.restarts:
        parser.error("supply restarts only when checking")
    if args.measure:
        if len(args.pair) != 1:
            parser.error("measure one build at a time")
        measure(args.measure, *args.pair[0])
    else:
        verify(args.pair, args.restarts)
