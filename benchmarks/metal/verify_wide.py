"""Time every allowed greedy verification width at each reference position.

One frozen prefix per position. Only the verifier call is timed. Each chosen
schedule also runs from start to finish without cache cloning. Its replay
can differ from the exact optimum for the recorded table.
"""

import argparse
import asyncio
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import median
from time import monotonic, perf_counter_ns
from types import SimpleNamespace

from verify_schedule import CASES, N, capacities, certify, constraints, plan, references

WIDTH = 128
TRIALS = 3
METRICS = ("perfect128", "perfect8", "recorded")
REFERENCE = Path(__file__).resolve().parent / "results/2026-12-12-studio"


def rules(directory, case):
    limits = constraints(directory, case, WIDTH)
    return dict(
        perfect128=limits["perfect"],
        perfect8=capacities(case, 8),
        recorded=limits["predicted"],
    )


def check_row(costs, cap):
    if (
        type(costs) is not list
        or len(costs) != cap
        or any(type(t) is not int or t <= 0 for t in costs)
    ):
        raise ValueError("missing or invalid edge times")


def check_plan(costs, caps, entry):
    certify(costs, caps, entry)
    # Also require exact suffix optima at every point, including the ones
    # skipped by the witness. They let us bound work after a free prefix.
    p = entry["potential"]
    for i, cap in enumerate(caps):
        if not any(p[i] == costs[i][w - 1] + p[i + w] for w in range(1, cap + 1)):
            raise ValueError("missing tight edge")
    times = entry["replay_ns"]
    if len(times) != TRIALS or any(type(t) is not int or t <= 0 for t in times):
        raise ValueError("invalid replay timings")


def audit(directory):
    data = json.loads((directory / "precision-audit.json").read_text())
    return {
        row["case"]: {k: row[k] for k in ("text_sha256", "reasoning_sha256")}
        for row in data
        if "case" in row
    }


def check(result, directory=REFERENCE):
    expected = audit(directory)
    if set(result) != set(CASES) or set(expected) != set(CASES):
        raise ValueError("different case set")
    edges = positions = 0
    for case, item in result.items():
        if item["reference"] != expected[case]:
            raise ValueError(f"{case} does not match the reference")
        limits = rules(directory, case)
        costs = item["ns"]
        for row, cap in zip(costs, limits["perfect128"], strict=True):
            check_row(row, cap)
            edges += cap
            positions += cap * (cap + 1) // 2
        for name, caps in limits.items():
            check_plan(costs, caps, item[name])
    print(f"{edges:,} blocks, {positions:,} verified output positions")
    for name in METRICS:
        entries = [case[name] for case in result.values()]
        for label, n, totals in (
            ("table", N, [e["cost_ns"] for e in entries]),
            ("replay", N, [median(e["replay_ns"]) for e in entries]),
            ("free8", N - 1, [min(e["potential"][:9]) for e in entries]),
            ("free128", N - 1, [min(e["potential"][:129]) for e in entries]),
        ):
            rates = [n * 1e9 / t for t in totals]
            print(
                f"{name:>10} {label:<7} {median(rates):.2f} median, "
                f"{len(rates) * n * 1e9 / sum(totals):.2f} pooled tokens/s"
            )


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def store(path, data):
    # Keep a complete, independently resumable row when a run is stopped.
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(data))
    tmp.replace(path)


def widths(index, offset, cap):
    # Start at different widths across the traces and avoid always favoring
    # adjacent widths. The ordinary step advances the anchor and goes last.
    blocks = list(range(2, cap + 1))
    Random(index * N + offset).shuffle(blocks)
    return [*blocks, 1]


def fresh(model, tokenizer, options, request):
    import mlx.core as mx
    from qwengine_mlx.speculative import VerifiedRow

    cache = model.make_cache()
    model.model(mx.array([request.tokens[:-1]]), cache=cache)
    mx.eval([s.state for s in cache])
    generation = SimpleNamespace(
        request=request,
        prompt_cache=cache,
        max_tokens=N,
        eos_token_ids=frozenset(tokenizer.eos_token_ids),
    )
    return VerifiedRow(model, generation, tokenizer, options, None, 0, 8)


def timed(row, tokens, i, width):
    guesses = tokens[i : i + width - 1]
    start = perf_counter_ns()
    kept = row._ordinary(i, 1, False) if width == 1 else row._block(i, width, guesses)
    ns = perf_counter_ns() - start
    if kept != tokens[i : i + width]:
        raise ValueError(f"greedy mismatch at offset {i} width {width}")
    return ns


def replay(new_row, tokens, path):
    row = new_row()
    i = 0
    begin = perf_counter_ns()
    for width in path:
        timed(row, tokens, i, width)
        row.tokens.extend(tokens[i : i + width])
        i += width
    elapsed = perf_counter_ns() - begin
    if i != N:
        raise ValueError("incomplete replay")
    return elapsed


def collect(case, new_row, tokens, caps, work, deadline):
    import mlx.core as mx

    row = new_row()
    base = row.cache
    costs = []
    started = monotonic()
    scored = 0
    for i, cap in enumerate(caps):
        path = work / f"{case}-{i:03}.json"
        if path.exists():
            record = json.loads(path.read_bytes())
            if (record["case"], record["offset"]) != (case, i):
                raise ValueError("wrong checkpoint")
            times = record["ns"]
            check_row(times, cap)
            timed(row, tokens, i, 1)
        else:
            if monotonic() >= deadline:
                return None
            times = [0] * cap
            for w in widths(CASES.index(case), i, cap):
                if w > 1:
                    row.cache = deepcopy(base)
                    mx.eval([s.state for s in row.cache])
                else:
                    row.cache = base
                times[w - 1] = timed(row, tokens, i, w)
            check_row(times, cap)
            store(path, dict(case=case, offset=i, ns=times))
            scored += cap * (cap + 1) // 2
            if (i + 1) % 8 == 0 or i < 3 or i == N - 1:
                print(
                    case,
                    i + 1,
                    "/",
                    N,
                    f"{scored / (monotonic() - started):.1f} positions/s",
                    f"last width {cap} in {times[-1] / 1e6:.2f} ms",
                    flush=True,
                )
        costs.append(times)
        row.tokens.append(tokens[i])
    return costs


def fingerprint(model_dir, options, examples):
    import mlx.core as mx
    import qwengine_mlx

    root = Path(qwengine_mlx.__file__).parent
    h = hashlib.sha256()
    for file in sorted(root.iterdir()):
        if file.suffix in {".py", ".metal"}:
            h.update(file.name.encode())
            h.update(file.read_bytes())
    return dict(
        engine_sha256=h.hexdigest(),
        config_sha256=hashlib.sha256(
            (model_dir / "config.json").read_bytes()
        ).hexdigest(),
        tokens_sha256=hashlib.sha256(
            encode({k: [list(q.tokens), ids] for k, (q, ids, _) in examples.items()})
        ).hexdigest(),
        driver_sha256=hashlib.sha256(
            b"".join(
                Path(__file__).with_name(name).read_bytes()
                for name in ("verify_wide.py", "verify_schedule.py", "traffic.py")
            )
        ).hexdigest(),
        mlx=mx.__version__,
        device=mx.device_info()["device_name"],
        buffers=options,
    )


def measure(args):
    import mlx.core as mx
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.options import MATCH_LOOKUP_LIMIT, decode_buffers
    from qwengine_mlx.verify import supports_ordered

    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + args.seconds if args.seconds else float("inf")
    mx.set_cache_limit(1024**3)
    model, tokenizer, _ = load_engine(args.measure, "gpu")
    if not supports_ordered(model) or MATCH_LOOKUP_LIMIT != WIDTH:
        raise ValueError("requires ordered M4 Max Q4 verification through 128 rows")
    examples = asyncio.run(references(model, tokenizer))
    if {k: v[2] for k, v in examples.items()} != audit(args.reference):
        raise ValueError("ordinary responses changed")
    options = decode_buffers(True, 1)
    identity = fingerprint(args.measure, options, examples)
    manifest = work / "manifest.json"
    if manifest.exists():
        if identity != json.loads(manifest.read_bytes()):
            raise ValueError("cannot resume with different inputs, runtime or device")
    elif any(work.iterdir()):
        raise ValueError("missing run manifest")
    else:
        store(manifest, identity)
    print("Checked all six ordinary references", identity, flush=True)
    # Preflight both ends of the tiled implementation before timing edges.
    query, answer, _ = examples[CASES[0]]
    for width in (8, WIDTH):
        replay(
            lambda: fresh(model, tokenizer, options, query),
            answer,
            [width] * (N // width),
        )
    results = {}
    for case, (request, tokens, meta) in examples.items():

        def new_row(request=request):
            return fresh(model, tokenizer, options, request)

        limits = rules(args.reference, case)
        done = work / f"{case}.json"
        if done.exists():
            results[case] = json.loads(done.read_bytes())
            continue
        print("Measuring", case, flush=True)
        costs = collect(case, new_row, tokens, limits["perfect128"], work, deadline)
        if costs is None:
            print("Time slice complete, resume from", work, flush=True)
            return
        record = dict(reference=meta, ns=costs)
        for name, caps in limits.items():
            record[name] = plan(costs, caps)
            record[name]["replay_ns"] = []
        for t in range(TRIALS):
            for name in METRICS[t:] + METRICS[:t]:
                item = record[name]
                item["replay_ns"].append(replay(new_row, tokens, item["widths"]))
        for name in METRICS:
            check_plan(costs, limits[name], record[name])
            print(
                case,
                name,
                "ns",
                record[name]["cost_ns"],
                record[name]["replay_ns"],
                flush=True,
            )
        store(done, record)
        results[case] = record
    check(results, args.reference)
    payload = encode(dict(manifest=identity, cases=results))
    with args.table.open("xb") as out:
        out.write(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="gzip JSON with timings and witnesses")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--measure", type=Path, metavar="CHECKPOINT")
    parser.add_argument(
        "--work", type=Path, help="private directory for resuming a sweep"
    )
    parser.add_argument(
        "--seconds", type=int, help="finish the current offset on timeout"
    )
    args = parser.parse_args()
    if args.measure:
        if args.work is None or (args.seconds is not None and args.seconds <= 0):
            parser.error("need --work and a positive time budget if supplied")
        measure(args)
    else:
        check(
            json.loads(gzip.decompress(args.table.read_bytes()))["cases"],
            args.reference,
        )
