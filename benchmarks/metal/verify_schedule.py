"""Exhaust all widths and offsets of the blocking greedy verifier.

This second experiment uses *measured* edge times. A shortest path is exact
for the table. Measurements are noisy, so we also rerun the selected paths.
The byte certificates in traffic.py are independent of all timing data.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from traffic import proposal_caps

N = 384
MAX_WIDTH = 8
CASES = tuple(
    f"{kind}_{effort}"
    for effort in ("off", "high")
    for kind in ("code", "prose", "json")
)


def capacities(case, max_width=MAX_WIDTH):
    # The thinking delimiter can depend on earlier sampled positions.
    # Keep it in its own step, as in VerifiedRow.advance().
    stops = (96, 97, N) if case.endswith("_high") else (N,)
    return [min(max_width, next(x for x in stops if i < x) - i) for i in range(N)]


def sweep(caps, width, phase):
    """Visit every possible full block once across the width phase shifts."""
    i = 0
    while i < len(caps):
        take = min((phase - i) % width or width, caps[i])
        yield take
        i += take


def plan(costs, limits):
    """Cheapest suffix from each position using exact integer nanoseconds."""
    n = len(costs)
    best = [0] * (n + 1)
    choices = [0] * n
    for i in range(n - 1, -1, -1):
        best[i], choices[i] = min(
            (costs[i][w - 1] + best[i + w], w) for w in range(1, limits[i] + 1)
        )
    i, path = 0, []
    while i < n:
        path.append(choices[i])
        i += choices[i]
    return dict(cost_ns=best[0], potential=best, widths=path)


def certify(costs, limits, entry):
    """Check all edge inequalities, then attain the lower bound by replaying the witness."""
    p = entry["potential"]
    if any(type(v) is not int or v < 0 for v in p):
        raise ValueError("expected nonnegative integer potentials")
    if len(p) != len(limits) + 1 or p[-1] != 0 or p[0] != entry["cost_ns"]:
        raise ValueError("wrong endpoint")
    for i, row in enumerate(costs):
        for w in range(1, limits[i] + 1):
            if p[i] - p[i + w] > row[w - 1]:
                raise ValueError("infeasible potential")
    i, total = 0, 0
    for width in entry["widths"]:
        if i >= len(limits) or type(width) is not int or not 1 <= width <= limits[i]:
            raise ValueError("inadmissible width")
        total += costs[i][width - 1]
        i += width
    if i != len(limits) or total != p[0]:
        raise ValueError("witness fails to attain bound")


def constraints(directory, case, max_width=MAX_WIDTH):
    with (
        np.load(directory / "precision-agreement.npz", allow_pickle=False) as p,
        np.load(directory / "precision-routes.npz", allow_pickle=False) as r,
    ):
        available = proposal_caps(p[case], r[case + "_rounds"])
    caps = capacities(case, max_width)
    return dict(
        perfect=caps,
        predicted=[min(c, a) for c, a in zip(caps, available, strict=True)],
    )


def check(directory):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    audit = json.loads((directory / "precision-audit.json").read_text())
    expected = {r["case"]: r for r in audit if "case" in r}
    results = json.loads((directory / "steps.json").read_text())
    assert set(results) == set(expected) == set(CASES)
    count = tokens = 0
    for case in CASES:
        record = results[case]
        for key in ("text_sha256", "reasoning_sha256"):
            assert record[key] == expected[case][key]
        costs = record["ns"]
        limits = constraints(directory, case)
        for row, cap in zip(costs, limits["perfect"], strict=True):
            assert len(row) == MAX_WIDTH and all(type(n) is int for n in row)
            assert all(n > 0 for n in row[:cap]) and not any(row[cap:])
            count += cap
            tokens += cap * (cap + 1) // 2
        for name, rules in limits.items():
            certify(costs, rules, record[name])
            repeats = record[name]["replay_ns"]
            assert len(repeats) == 3 and all(type(t) is int and t > 0 for t in repeats)
    print(f"Measured {count:,} blocks with {tokens:,} verified output positions")
    for name in ("perfect", "predicted"):
        entries = [r[name] for r in results.values()]
        for label, ns in (
            ("table", [r["cost_ns"] for r in entries]),
            ("replay", [median(r["replay_ns"]) for r in entries]),
        ):
            print(
                f"{name} {label} {median(N * 1e9 / t for t in ns):.2f} median, {len(entries) * N * 1e9 / sum(ns):.2f} pooled tokens/s"
            )


async def references(model, tokenizer):
    from mlx_lm.server_v2.chat.rendering import from_messages
    from mlx_lm.server_v2.settings import EngineConfig
    from qwengine_mlx.chat import GenerationParams, QwenEngine
    from suite import PROMPTS, msg

    config = EngineConfig(
        context_length=131072,
        max_tokens=N,
        decode_concurrency=1,
        prefill_step_size=1024,
        prompt_cache_size=0,
        prompt_cache_bytes=0,
    )
    engine = QwenEngine(model, tokenizer, config=config, gpu_ple=True)
    await engine.start()
    examples = {}
    try:
        for case in CASES:
            kind, effort = case.split("_")
            request = from_messages(
                tokenizer,
                msg(PROMPTS[kind]),
                params=GenerationParams(
                    temperature=0.0, max_tokens=N, match_greedy=True
                ),
                template_kwargs=dict(enable_thinking=None, reasoning_effort=effort),
                parse_tool_calls=False,
            )
            answer, reasoning, tokens = [], [], []
            handle = engine.submit(request)
            async for update in engine.updates(handle):
                for event in update.events:
                    tokens.extend(event.token_ids)
                    answer.append(event.delta.content)
                    reasoning.append(event.delta.reasoning)
            assert len(tokens) == N and update.end is not None
            meta = dict(
                text_sha256=hashlib.sha256("".join(answer).encode()).hexdigest(),
                reasoning_sha256=hashlib.sha256(
                    "".join(reasoning).encode()
                ).hexdigest(),
            )
            examples[case] = (request, tokens, meta)
    finally:
        await engine.close()
    return examples


def measure(checkpoint, directory):
    import mlx.core as mx
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.options import decode_buffers
    from qwengine_mlx.speculative import VerifiedRow
    from qwengine_mlx.verify import supports_ordered

    mx.set_cache_limit(1024**3)
    model, tokenizer, _ = load_engine(checkpoint, "gpu")
    if not supports_ordered(model):
        raise ValueError("requires M4 Max single-row Q4 profile")
    examples = asyncio.run(references(model, tokenizer))
    options = decode_buffers(True, 1)
    result = {}
    for case, (request, tokens, meta) in examples.items():
        print("Measuring", case, flush=True)
        limits = constraints(directory, case)
        costs = [[0] * MAX_WIDTH for _ in tokens]

        def run(widths, record=0):
            cache = model.make_cache()
            model.model(mx.array([request.tokens[:-1]]), cache=cache)
            mx.eval([s.state for s in cache])
            generation = SimpleNamespace(
                request=request,
                prompt_cache=cache,
                max_tokens=N,
                eos_token_ids=frozenset(tokenizer.eos_token_ids),
            )
            row = VerifiedRow(model, generation, tokenizer, options, None, 0, MAX_WIDTH)
            i = 0
            begin = perf_counter_ns()
            for w in widths:
                guesses = tokens[i : i + w - 1]
                start = perf_counter_ns()
                if w == 1:
                    kept = row._ordinary(i, 1, False)
                else:
                    kept = row._block(i, w, guesses)
                elapsed = perf_counter_ns() - start
                if kept != tokens[i : i + w]:
                    raise ValueError(f"greedy mismatch at {case} offset {i}, width {w}")
                if record == w:
                    assert not costs[i][w - 1]
                    costs[i][w - 1] = elapsed
                row.tokens.extend(kept)
                i += w
            elapsed = perf_counter_ns() - begin
            assert i == N
            return elapsed

        for width in range(1, MAX_WIDTH + 1):
            for phase in range(width):
                run(sweep(limits["perfect"], width, phase), width)
        entry = dict(**meta, ns=costs)
        for name, allowed in limits.items():
            entry[name] = plan(costs, allowed)
            entry[name]["replay_ns"] = []
        for trial in range(3):
            for name in list(limits) if trial % 2 == 0 else reversed(limits):
                entry[name]["replay_ns"].append(run(entry[name]["widths"]))
        result[case] = entry
        print(
            case,
            {name: median(entry[name]["replay_ns"]) / 1e9 for name in limits},
            flush=True,
        )

    with (directory / "steps.json").open("x") as out:
        json.dump(result, out, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    if args.measure:
        measure(args.measure, args.directory)
    else:
        check(args.directory)
