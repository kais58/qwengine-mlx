"""Certify step counts and remeasure schedules for the updated greedy predictor.

One stream, one 384-token reference at a time. Grant every draft seven
correct predictions, every shorter prompt match, both history mechanisms
at every prefix and a free correction per pass. The call count needs no
timing assumptions. Runtime minima concern the saved blocking steps only.
"""

import argparse
import asyncio
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from check_serial_limit import cheapest, check_source, control, rate
from traffic import proposal_caps
from verify_schedule import capacities, certify, plan, references
from verify_wide import (
    CASES,
    N,
    REFERENCE,
    TRIALS,
    WIDTH,
    audit,
    check_plan,
    check_row,
    collect,
    encode,
    fingerprint,
    fresh,
    replay,
    store,
)

DEST = REFERENCE.parent / "2026-12-13-studio"
MODES = ("recorded", "ideal")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def symbols(prompt, answer, zero):
    """Retain equality and digit values, omitting vocabulary IDs and strings."""
    ids = {zero + i: i for i in range(10)}
    result = [ids.setdefault(t, len(ids)) for t in [*prompt, *answer]]
    return dict(prompt=result[: len(prompt)], answer=result[len(prompt) :])


def matches(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def prompt_runs(prompt, answer):
    """Bound the very first possible learned change, before any substitutions.

    To begin a raw copy, six previous tokens must match. Continuing a fully
    accepted block preserves that condition. Learning an edit requires at
    least 15 more matches plus a correction in a single block. Reject the
    proof if this precondition is possible anywhere on the trace.
    """
    require(6 <= len(prompt) < 128, "short prompts only, with file hints disabled")
    prefix = prompt + answer
    runs, longest = [], 0
    for i in range(len(answer)):
        at = len(prompt) + i
        remaining = answer[i:]
        best = 0
        for j in range(len(prompt)):
            count = matches(remaining, prompt[j:])
            best = max(best, count)
            if j >= 6 and prefix[at - 6 : at] == prompt[j - 6 : j]:
                longest = max(longest, count)
        runs.append(min(best + 1, len(remaining)))
    require(longest < 15, "a learned prompt substitution might be possible")
    return runs, longest


def envelopes(case, data, forecasts, rounds):
    from qwengine_mlx.history import Repetitions, continuation

    prompt, answer = data["prompt"], data["answer"]
    require(
        set(data) == {"prompt", "answer"}
        and len(answer) == N
        and all(type(t) is int and t >= 0 for t in prompt + answer)
        and symbols(prompt, answer, 0) == data,
        "bad token classes",
    )
    copied, longest = prompt_runs(prompt, answer)
    require(copied == forecasts[:, 7].tolist(), "prompt agreement differs")
    require(
        rounds.dtype == np.uint16
        and rounds.ndim == 2
        and rounds.shape[1] == 2
        and np.all((rounds[:, 1] >= 1) & (rounds[:, 1] <= rounds[:, 0]))
        and int(rounds[:, 1].sum()) == N,
        "bad accepted lengths",
    )
    allowed = capacities(case, WIDTH)
    offset = 0
    for width, kept in rounds.tolist():
        require(width <= allowed[offset], "observed block crosses a budget boundary")
        offset += kept
    observed = proposal_caps(forecasts, rounds)
    # All 384 answer positions fit in the predictor's 512-token window.
    # The first ten symbol IDs denote digits, with zero at ID zero.
    history = Repetitions(0, WIDTH, None)
    history.zero = 0
    limits = {key: [] for key in MODES}
    periods = extended = 0
    for i, cap in enumerate(allowed):
        future = answer[i : i + cap]
        past = answer[:i]
        period = max(
            matches(future, continuation(past, 0, min(w, cap) - 1)) + 1
            for w in (64, WIDTH)
        )
        # If any of the seven guesses is wrong the block already ended.
        # Otherwise those seven must be exactly the next seven reference
        # tokens. Test extension on that unique possible draft.
        extra = history.extend(past, future[:7], cap) if cap >= 12 else []
        full = min(cap, 8 + matches(future[7:], extra))
        extended += int(full > 8)
        periods += int(period > 8)
        ideal = min(cap, max(full, period, copied[i]))
        known = max(observed[i], period)
        if forecasts[i, 6] == 8:
            known = max(known, full)
        require(min(known, cap) <= ideal, "an observed pass escaped the envelope")
        limits["recorded"].append(min(cap, known))
        limits["ideal"].append(ideal)
    return limits, dict(longest_anchored=longest, periods=periods, extensions=extended)


def fewest(caps):
    """An independently checked lower bound on causal target calls."""
    unit = [[1] * w for w in caps]
    result = plan(unit, caps)
    certify(unit, caps, result)
    require(result["cost_ns"] == cheapest(unit, caps), "step count mismatch")
    return result["widths"]


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def check(result, reference, routes, source=None):
    manifest = result["manifest"]
    require(manifest["routes"] == signature(routes), "different runtime routes")
    agreement = reference / "precision-agreement.npz"
    require(manifest["agreement"] == signature(agreement), "different forecasts")
    if source:
        check_source(manifest, source)
        require(
            manifest["checker"]
            == signature(source / "benchmarks/metal/forecast_limit.py"),
            "different study code",
        )
    examples = audit(reference)
    require(set(result["cases"]) == set(CASES) == set(examples), "wrong trace set")
    work = {mode: [] for mode in MODES}
    edges = positions = 0
    with (
        np.load(routes, allow_pickle=False) as r,
        np.load(agreement, allow_pickle=False) as p,
    ):
        for name in CASES:
            item = result["cases"][name]
            require(item["reference"] == examples[name], "response digest differs")
            caps, detail = envelopes(
                name, item["symbols"], p[name], r[name + "_rounds"]
            )
            costs = item["ns"]
            for row, cap in zip(costs, caps["ideal"], strict=True):
                check_row(row, cap)
                edges += cap
                positions += cap * (cap + 1) // 2
            report = []
            for mode in MODES:
                widths = caps[mode]
                path = fewest(widths)
                require(path == item[mode]["fewest"], "call count witness differs")
                entry = item[mode]
                check_plan(costs, widths, entry)
                opts = {}
                for free in (0, 8, 128):
                    value = cheapest(costs, widths, free)
                    require(
                        value == min(entry["potential"][: free + 1]),
                        "potential mismatch",
                    )
                    opts[free] = rate(N - int(free > 0), value)
                work[mode].append(
                    (len(path), opts, rate(N, median(entry["replay_ns"])))
                )
                report.append(
                    (
                        mode,
                        len(path),
                        max(widths),
                        round(float(opts[0]), 2),
                        round(float(work[mode][-1][-1]), 2),
                    )
                )
            print(name, detail, report)
    print(edges, "blocks", positions, "positions")
    target = 10 * control()
    print("streaming goal", float(target))
    for mode, rows in work.items():
        print(mode, "passes", sum(n for n, _, _ in rows))
        for free in (0, 8, 128):
            best = median(x[1][free] for x in rows)
            print(
                "free",
                free,
                "median",
                float(best),
                "goal fraction",
                float(best / target),
            )
        print("whole replay median", float(median(x[2] for x in rows)))


def measure(args):
    import mlx.core as mx
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.history import digit_base
    from qwengine_mlx.options import MATCH_LOOKUP_LIMIT, decode_buffers
    from qwengine_mlx.verify import supports_ordered

    mx.set_cache_limit(1024**3)
    model, tok, _ = load_engine(args.measure, "gpu")
    require(
        supports_ordered(model) and MATCH_LOOKUP_LIMIT == WIDTH,
        "requires the M4 Max profile",
    )
    ordinary = asyncio.run(references(model, tok))
    require(
        {k: v[2] for k, v in ordinary.items()} == audit(args.reference),
        "changed ordinary responses",
    )
    options = decode_buffers(True, 1)
    zero = digit_base(tok)
    require(zero is not None, "unexpected digit encoding")
    agreement = args.reference / "precision-agreement.npz"
    manifest = dict(
        fingerprint(args.measure, options, ordinary),
        routes=signature(args.routes),
        agreement=signature(agreement),
        checker=signature(Path(__file__)),
    )
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    path = work / "manifest.json"
    if path.exists():
        require(
            json.loads(path.read_bytes()) == manifest,
            "different source or inputs on resume",
        )
    else:
        require(not any(work.iterdir()), "missing run manifest")
        store(path, manifest)
    result = dict(manifest=manifest, cases={})
    with (
        np.load(args.routes, allow_pickle=False) as r,
        np.load(agreement, allow_pickle=False) as p,
    ):
        for case in CASES:
            request, tokens, meta = ordinary[case]
            record = dict(reference=meta, symbols=symbols(request.tokens, tokens, zero))
            caps, detail = envelopes(
                case, record["symbols"], p[case], r[case + "_rounds"]
            )
            print(
                case,
                detail,
                "max",
                max(caps["ideal"]),
                "steps",
                len(fewest(caps["ideal"])),
                flush=True,
            )
            done = work / f"{case}.json"
            if done.exists():
                result["cases"][case] = json.loads(done.read_bytes())
                continue

            def new_row(request=request):
                return fresh(model, tok, options, request)

            costs = collect(case, new_row, tokens, caps["ideal"], work, float("inf"))
            record["ns"] = costs
            for mode in MODES:
                record[mode] = dict(
                    plan(costs, caps[mode]), fewest=fewest(caps[mode]), replay_ns=[]
                )
            for t in range(TRIALS):
                for mode in MODES if t % 2 == 0 else reversed(MODES):
                    item = record[mode]
                    item["replay_ns"].append(replay(new_row, tokens, item["widths"]))
            store(done, record)
            result["cases"][case] = record
    check(result, args.reference, args.routes)
    with args.table.open("xb") as out:
        out.write(gzip.compress(encode(result), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "table", type=Path, nargs="?", default=DEST / "forecast-steps.json.gz"
    )
    parser.add_argument("--measure", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--routes", type=Path, default=DEST / "history-routes.npz")
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.measure:
        if not args.work or args.table.exists():
            parser.error("measurement needs --work and an unused output path")
        measure(args)
    else:
        check(
            json.loads(gzip.decompress(args.table.read_bytes())),
            args.reference,
            args.routes,
            args.source,
        )


if __name__ == "__main__":
    main()
