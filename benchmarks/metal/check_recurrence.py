"""Measure Qwen4-shaped recurrences with different thread groups and chunk lengths.

The control uses the MLX-LM Metal kernel. All variants must match both the
BF16 output and FP32 state. A numeric key other than zero splits time into
chunks and passes the state forward. Tuple keys give lanes per row, threads
per group and optional unrolling. This benchmark never changes the worker.
"""

from functools import cache
import json
from pathlib import Path
import random
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm.kernels.gated_delta import gated_delta_kernel


@cache
def kernel(unroll):
    code = Path(__file__).with_name("recurrence.metal").read_text()
    if unroll > 1:
        code = code.replace(
            "for (int t =", f"#pragma clang loop unroll_count({unroll})\nfor (int t ="
        )
    return mx.fast.metal_kernel(
        name=f"recurrence_{unroll}",
        input_names=["q", "k", "v", "g", "beta", "before", "count"],
        output_names=["out", "after"],
        source=code,
    )


def sample(n):
    def x(*shape):
        return mx.random.normal((1, n, *shape)).astype(mx.bfloat16)

    q = x(16, 128)
    k = mx.fast.rms_norm(x(16, 128), None, eps=1e-6) * (128**-0.5)
    v = x(32, 128)
    g = mx.random.uniform(0.5, 1, (1, n, 32))
    beta = mx.sigmoid(x(32))
    state = mx.random.normal((1, 32, 128, 128))
    mx.eval(q, k, v, g, beta, state)
    return q, k, v, g, beta, state


def run(data, choice):
    if choice == 0:
        return gated_delta_kernel(*data)
    width = data[0].shape[1]
    if isinstance(choice, int):
        parts = []
        state = data[-1]
        for start in range(0, width, choice):
            result, state = gated_delta_kernel(
                *(x[:, start : start + choice] for x in data[:5]), state
            )
            parts.append(result)
        return mx.concatenate(parts, axis=1), state
    lanes, group, unroll = choice
    return kernel(unroll)(
        inputs=[*data, width],
        template=[("LANES", lanes), ("T", mx.bfloat16)],
        grid=(4096 * lanes, 1, 1),
        threadgroup=(group, 1, 1),
        output_shapes=[data[2].shape, data[-1].shape],
        output_dtypes=[mx.bfloat16, mx.float32],
    )


def compare(width):
    variants = [
        0,
        (8, 64, 0),
        (8, 64, 2),
        (8, 128, 0),
        (8, 256, 0),
        (16, 64, 0),
        (32, 128, 0),
    ]
    if width > 768:
        variants.extend([512, 768, 1024])
    data = [sample(width) for _ in range(max(2, min(24, 1024 // width)))]
    refs = [run(d, 0) for d in data]
    mx.eval(refs)
    rng = random.Random(width + 40231)
    times = {key: [] for key in variants}
    for i in range(13):
        rng.shuffle(variants)
        for key in variants:
            start = perf_counter_ns()
            actual = [run(d, key) for d in data]
            mx.eval(actual)
            elapsed = perf_counter_ns() - start
            if i:
                times[key].append(elapsed)
            else:
                checks = [
                    mx.array_equal(x.view(mx.uint8), y.view(mx.uint8))
                    for a, b in zip(refs, actual, strict=True)
                    for x, y in zip(a, b, strict=True)
                ]
                if not mx.all(mx.stack(checks)).item():
                    raise ValueError(f"output changed at width {width} for {key}")
            del actual
    return dict(width=width, n=len(data), ns={str(k): v for k, v in times.items()})


if __name__ == "__main__":
    mx.set_cache_limit(512 * 1024**2)
    mx.random.seed(137)
    for width in (1, 2, 4, 6, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 2048):
        print(json.dumps(compare(width)), flush=True)
