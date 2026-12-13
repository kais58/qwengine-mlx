"""Test the Q4 adaptation of upstream 4ead38a on shared expert outputs.

With --synthetic, exercise every supported width with three random Q4
projections. With a checkpoint, also alternate full prefill or scoring
passes with fusion on and off and compare the caches after every pass.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
from mlx import nn

from check_blocks import check_cache
from check_shortcuts import measure
from edit_suite import edit_case
from qwengine_mlx.backend import combine_experts, load_engine, shared_down
from qwengine_mlx.verify import supports_ordered

SIZES = (128, 129, 256, 384, 511, 513, 768, 1024)


def sample(n, scale=False):
    def bf(*shape):
        return mx.random.normal((1, n, *shape)).astype(mx.bfloat16)

    src = bf(512)
    if scale:
        src = src * mx.array(
            [2.0 ** (i % 15 - 7) for i in range(512)], dtype=mx.bfloat16
        )
    data = src, bf(8, 2048), mx.softmax(mx.random.normal((1, n, 8)), axis=-1), bf(1)
    mx.eval(data)
    return data


def apply(down, data, fused):
    x, routed, weights, gate = data
    if fused:
        return shared_down(down, x, routed, weights, gate)
    return combine_experts(routed, weights, down(x), gate)


def exhaustive():
    mx.random.seed(20261213)
    for seed in range(3):
        down = nn.QuantizedLinear(512, 2048, bias=False, group_size=64, bits=4)
        down.set_dtype(mx.bfloat16)
        data = sample(1024, seed == 2)
        checked = 0
        for n in range(129, 1025):
            sample_rows = tuple(t[:, :n] for t in data)
            a = apply(down, sample_rows, False)
            b = apply(down, sample_rows, True)
            if not mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item():
                raise ValueError(f"changed output at width {n}")
            checked += a.size
        print(json.dumps(dict(sample=seed, widths=896, identical=checked)), flush=True)


def component(model):
    layers = [model.layers[i].mlp.shared_expert.down_proj for i in (0, 9, 19, 29, 39)]
    for n in SIZES[1:]:
        data = [sample(n) for _ in layers]

        def run(mode):
            return [
                apply(layer, x, mode == "fused")
                for layer, x in zip(layers, data, strict=True)
            ]

        measure("shared_down", n, len(layers), run, ["separate", "fused"])


def full(model, tokenizer):
    prompt = tokenizer.apply_chat_template(
        edit_case(192, 96, "rename")[0],
        add_generation_prompt=True,
        enable_thinking=None,
        reasoning_effort="off",
    )
    base = model.make_cache()
    for i in range(0, 2048, 1024):
        model.model(mx.array(prompt[i : i + 1024])[None], cache=base)
        mx.eval([s.state for s in base])
    for index, n in enumerate(SIZES):
        ids = mx.array(prompt[2048 : 2048 + n])[None]
        ref = None
        times = {"separate": [], "fused": []}
        score = n in (129, 384, 768)
        fn = model if score else model.model
        for iteration in range(7):
            order = list(times)
            if (index + iteration) % 2:
                order.reverse()
            for mode in order:
                for layer in model.layers:
                    layer.mlp.fuse_down = mode == "fused"
                cache = deepcopy(base)
                mx.eval(ids, [s.state for s in cache])
                start = perf_counter_ns()
                result = fn(ids, cache=cache)
                mx.eval(result, [s.state for s in cache])
                ns = perf_counter_ns() - start
                if ref is None:
                    ref, expected = result, cache
                else:
                    if not mx.array_equal(
                        ref.view(mx.uint8), result.view(mx.uint8)
                    ).item():
                        raise ValueError(f"changed output on {n} tokens")
                    arrays = check_cache(expected, cache)
                if iteration:
                    times[mode].append(ns)
                del cache, result
        print(
            json.dumps(
                dict(
                    component="score" if score else "prefill",
                    width=n,
                    offset=2048,
                    layers=len(model.layers),
                    arrays=arrays,
                    elements=ref.size,
                    ns=times,
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    mx.set_cache_limit(1024**3)
    if args.synthetic:
        exhaustive()
    if args.checkpoint:
        model, tokenizer, _ = load_engine(args.checkpoint, "gpu")
        if not supports_ordered(model) or not all(
            layer.mlp.fuse_down for layer in model.layers
        ):
            raise ValueError("requires the M4 Max Q4 model")
        mx.random.seed(413)
        component(model)
        full(model, tokenizer)
    elif not args.synthetic:
        parser.error("give a checkpoint or --synthetic")


if __name__ == "__main__":
    main()
