"""Test dense index keys and two CUDA-inspired expert changes on the Studio.

Use actual Qwen4 weights with fixed synthetic BF16 activations. One observation
covers the listed layers once. These are component timings, excluding model
load, compilation, layout conversion and correctness checks.
"""

import argparse
from copy import copy
from functools import cache
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from qwengine_mlx import qmv
from qwengine_mlx.backend import (
    MetalExperts,
    combine_experts,
    load_engine,
    select_experts,
)
from qwengine_mlx.ordered import ordered
from qwengine_mlx.verify import supports_ordered

PAIRS = 12


def measure(name, width, layers, run, variants):
    """Compare outputs every time and rotate which implementation runs first."""
    reference = run(variants[0])
    mx.eval(reference)
    times = {label: [] for label in variants}
    for iteration in range(PAIRS + 1):
        shift = iteration % len(variants)
        for label in variants[shift:] + variants[:shift]:
            start = perf_counter_ns()
            actual = run(label)
            mx.eval(actual)
            elapsed = perf_counter_ns() - start
            same = [
                x.shape == y.shape and x.dtype == y.dtype and mx.array_equal(x, y)
                for x, y in zip(actual, reference, strict=True)
            ]
            if any(x is False for x in same) or not mx.all(mx.stack(same)).item():
                raise ValueError(f"{name} changed at {width} rows for {label}")
            if iteration:
                times[label].append(elapsed)
            del actual
    print(
        json.dumps(
            dict(
                component=name,
                width=width,
                layers=layers,
                arrays=len(reference),
                elements=sum(a.size for a in reference),
                ns=times,
            )
        ),
        flush=True,
    )


def keys(layers, width):
    x = mx.random.normal((1, width, 2048)).astype(mx.bfloat16)
    current = [layer.self_attn.base.indexer for layer in layers]
    if not all(index.key_proj is not None for index in current):
        raise ValueError("requested key slice did not match checkpoint")
    complete = [copy(index) for index in current]
    for index in complete:
        index.key_proj = None
    versions = {"full": complete, "keys": current}
    if width > 1:
        versions = {k: list(map(ordered, v)) for k, v in versions.items()}
    mx.eval(x)

    def run(label):
        result = []
        for index in versions[label]:
            kv = KVCache()
            if index(x, kv) is not None:
                raise ValueError("unexpected sparse ranking")
            result.extend(kv.keys_and_values())
        return result

    measure("index", width, len(layers), run, tuple(versions))


def overlap(layers, width, auxiliary):
    x = mx.random.normal((1, width, 2048)).astype(mx.bfloat16)
    mx.eval(x)
    blocks = [layer.mlp for layer in layers]
    if width > 1:
        blocks = list(map(ordered, blocks))

    def apply(mlp, label):
        if label == "serial":
            return mlp(x)
        with mx.stream(auxiliary):
            shared = mlp.shared_expert(x)
            gate = mlp.shared_expert_gate(x)
        ids, scores = select_experts(mlp.gate(x.astype(mx.float32)))
        weights = mx.softmax(scores, axis=-1)
        return combine_experts(mlp.switch_mlp(x, ids), weights, shared, gate)

    def run(label):
        return [apply(mlp, label) for mlp in blocks]

    measure("overlap", width, len(layers), run, ("serial", "auxiliary"))


def tiled(linear):
    """Place each 16-channel by 128-input rectangle together as in fc5f34e."""

    def reorder(a):
        e, n, k = a.shape
        chunk = k * 128 // (linear.weight.shape[-1] * 8)
        tiles = a.reshape(e, n // 16, 16, k // chunk, chunk)
        return mx.contiguous(tiles.transpose(0, 1, 3, 2, 4)).reshape(a.shape)

    return SimpleNamespace(
        **{k: reorder(linear[k]) for k in ("weight", "scales", "biases")}
    )


@cache
def tile_kernel(name, inputs, output):
    """Change only the weight addresses in the two trusted local kernels."""
    if name not in ("verify_qmv", "expert_qmm"):
        return normal_kernel(name, inputs, output)
    source = Path(qmv.__file__).with_name(name + ".metal").read_text()

    def replace(row, col, divisor, original):
        nonlocal source
        offset = (
            f"(({row}) / 16 * (16*K/{divisor}) + ({col}) / 128 * (16*128/{divisor})"
            f" + ({row}) % 16 * (128/{divisor}) + ({col}) % 128 / {divisor})"
        )
        if source.count(original) != 1:
            raise ValueError("kernel layout has changed")
        source = source.replace(original, offset)

    if name == "verify_qmv":
        row = "base_channel + (GATED ? 0 : f)"
        replace(row, "col", 1, f"({row}) * K + col")
    else:
        row = "first + (GATED ? 0 : f * 8)"
        replace(row, "base", 64, f"({row}) * (K / 64) + base / 64")
        replace(row, "base + j + c", 2, f"({row}) * (K / 2) + (base + j + c) / 2")
    return mx.fast.metal_kernel(
        name="qwengine_tiled_" + name,
        input_names=list(inputs),
        output_names=[output],
        source=source,
    )


normal_kernel = qmv.kernel


def layout(layer):
    linear = layer.mlp.switch_mlp.base
    packed = SimpleNamespace(
        **{k: tiled(linear[k]) for k in ("gate_proj", "up_proj", "down_proj")}
    )
    mx.eval([list(vars(proj).values()) for proj in vars(packed).values()])
    for width in (4, 8, 32, 64, 128, 256, 384, 512, 768, 1024):
        x = mx.random.normal((1, width, 2048)).astype(mx.bfloat16)
        ids, _ = select_experts(layer.mlp.gate(x.astype(mx.float32)))
        groups = None
        if width <= 128:
            groups = qmv.compact_groups(ids) if width >= 64 else qmv.peer_groups(ids)
            mx.eval(groups)
        mx.eval(x, ids)
        repeats = max(1, min(16, 256 // width))

        def project(proj):
            if groups is None:
                return qmv.grouped(proj, x, ids)
            h = qmv.project(proj.gate_proj, x, groups, up=proj.up_proj)
            return qmv.project(proj.down_proj, h, groups)

        def run(label):
            kernel, proj = (
                (normal_kernel, linear) if label == "rows" else (tile_kernel, packed)
            )
            with patch.object(qmv, "kernel", kernel):
                return [project(proj) for _ in range(repeats)]

        measure("layout", width, 1, run, ("rows", "tiles"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    mx.set_cache_limit(512 * 1024**2)
    mx.random.seed(5103)
    model, _, _ = load_engine(args.checkpoint, "gpu")
    if not supports_ordered(model) or not all(
        isinstance(layer.mlp, MetalExperts) for layer in model.layers
    ):
        parser.error("requires M4 Max and the Q4 checkpoint")
    mx.eval(model.parameters())
    layers = [layer for layer in model.layers if layer.layer_type == "full_attention"]
    for width in (1, 4, 8, 16, 32, 64, 128):
        keys(layers, width)
    auxiliary = mx.new_stream(mx.gpu)
    for width in (1, 2, 4, 8, 16, 32, 64, 128):
        overlap(layers, width, auxiliary)
    layout(layers[0])


if __name__ == "__main__":
    main()
