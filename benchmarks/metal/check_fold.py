"""Compare two ways to retain the accepted part of a real Qwen4 block.

The native replay computes the query outputs again. The Metal fold only
updates the recurrent state. Both start with exactly the same FP32 state
and projected inputs. One measurement includes all 30 linear attention
layers and the convolution windows. No draft or model forward pass is timed.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

CASES = {
    8: (1, 2, 3, 4, 5, 6, 7),
    128: (1, 8, 63, 127),
    768: (1, 64, 383, 767),
}
OFFSET = 3411
REPEATS = 12


def replay(steps, count):
    import mlx.core as mx

    # Make input and output lifetimes the same across repeated runs.
    for step in steps:
        step.cache[1] = None
    start = perf_counter_ns()
    for step in steps:
        step.truncate(count)
    mx.eval([step.cache for step in steps])
    return perf_counter_ns() - start


def compare(width, steps, queries, count):
    import mlx.core as mx

    def build(reference):
        result = []
        for step, query in zip(steps, queries, strict=True):
            # These are the only two fields changed by _DeltaStep.truncate.
            cache = [step.cache[0], None]
            row = replace(step, cache=cache, q=query if reference else None)
            result.append(row)
        return result

    paths = {"native": build(True), "fold": build(False)}
    for rows in paths.values():
        replay(rows, count)

    checks = []
    sizes = [0, 0]
    for a, b in zip(*paths.values(), strict=True):
        for j, (x, y) in enumerate(zip(a.cache, b.cache, strict=True)):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError("incompatible retained states")
            sizes[j] += x.size
            checks.append(mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)))
    if not mx.all(mx.stack(checks)).item():
        raise ValueError(f"different cache bits after keeping {count} of {width}")

    times = {name: [] for name in paths}
    for index in range(REPEATS):
        for name in reversed(paths) if index % 2 else paths:
            times[name].append(replay(paths[name], count))
    return dict(
        offset=OFFSET,
        width=width,
        keep=count,
        layers=len(steps),
        conv_elements=sizes[0],
        state_elements=sizes[1],
        matching_arrays=len(checks),
        ns=times,
        gain=median(times["native"]) / median(times["fold"]),
    )


def measure(model, tokens, width):
    import mlx.core as mx
    from qwengine_mlx import delta
    from qwengine_mlx.verify import Verifier

    cache = model.make_cache()
    for i in range(0, OFFSET, 1024):
        model.model(tokens[:, i : min(i + 1024, OFFSET)], cache=cache)
        mx.eval([s.state for s in cache])
    verifier = Verifier(model, match_greedy=width <= 128)
    queries = []
    native = delta.gated_delta_kernel

    def capture(q, *args, **kwargs):
        queries.append(q)
        return native(q, *args, **kwargs)

    with patch.object(delta, "gated_delta_kernel", capture):
        logits = verifier(tokens[:, OFFSET : OFFSET + width], cache)
        mx.eval(logits, queries, [s.state for s in cache])
    steps = verifier.steps
    if len(steps) != 30 or len(queries) != 30 or any(s.q is not None for s in steps):
        raise ValueError("requires the M4 Max state-only replay on all 30 layers")
    for count in CASES[width]:
        yield compare(width, steps, queries, count)
    verifier.commit(width)


def main():
    from edit_suite import edit_case
    import mlx.core as mx
    from qwengine_mlx.backend import load_engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    mx.set_cache_limit(1024**3)
    model, tokenizer, _ = load_engine(args.checkpoint, "gpu")
    _, text = edit_case(192, 93, "update")
    tokens = mx.array([tokenizer.encode(text, add_special_tokens=False)])
    if tokens.shape[1] < OFFSET + max(CASES):
        raise ValueError("short file")
    for width in CASES:
        for row in measure(model, tokens, width):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
