"""Time two BF16 load schedules suggested by upstream 623163a.

Only the benchmark loads these variations of qsa_partial.metal. Keep the
per-query order of valid keys, the arithmetic and the final reduction fixed.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import unittest
from unittest.mock import patch

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_blocks import check_cache  # noqa: E402
from edit_suite import edit_case  # noqa: E402
from qwengine_mlx import attention, indexer, kernels  # noqa: E402

NAMES = ("current", "paired", "ahead")
WIDTHS = (1, 8, 32, 128)

# Fetch the next valid key/value vectors while working on the prior pair.
AHEAD = """
T next_k[8] = {}, next_v[8] = {};
bool ready = valid[selection + split];
if (ready) {
    uint p = base + uint(idx[selection + split]) * 256;
    for (uint j = 0; j < 8; ++j) {
        next_k[j] = k[p + j];
        next_v[j] = v[p + j];
    }
}
for (uint s = split; s < 2052; s += SPLITS) {
    bool use = ready;
    T packed_k[8], packed_v[8];
    for (uint j = 0; j < 8; ++j) {
        packed_k[j] = next_k[j];
        packed_v[j] = next_v[j];
    }
    uint other = selection + s + SPLITS;
    ready = s + SPLITS < 2052 && valid[other];
    if (ready) {
        uint p = base + uint(idx[other]) * 256;
        for (uint j = 0; j < 8; ++j) {
            next_k[j] = k[p + j];
            next_v[j] = v[p + j];
        }
    }
    if (!use) continue;
"""

# Stage two independent reads before consuming them in the original order.
PAIRED = """
for (uint s = split; s < 2052; s += 2 * SPLITS) {
    T packed_k[2][8], packed_v[2][8];
    bool ready[2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint at = selection + s + i * SPLITS;
        ready[i] = s + i * SPLITS < 2052 && valid[at];
        if (!ready[i]) continue;
        uint p = base + uint(idx[at]) * 256;
        for (uint j = 0; j < 8; ++j) {
            packed_k[i][j] = k[p + j];
            packed_v[i][j] = v[p + j];
        }
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        if (!ready[i]) continue;
"""


@lru_cache(maxsize=3)
def source(mode):
    text = files("qwengine_mlx").joinpath("qsa_partial.metal").read_text()
    if mode == "current":
        return text
    start = text.index("for (uint s = split;")
    body = text.index("    #pragma unroll\n    for (uint g", start)
    end = text.index("\n}\n#pragma unroll", body)
    if mode == "ahead":
        return text[:start] + AHEAD + text[body:]
    if mode != "paired":
        raise ValueError(mode)
    compute = text[body:end]
    for name in ("packed_k", "packed_v"):
        compute = compute.replace(name + "[j]", name + "[i][j]")
    return text[:start] + PAIRED + compute + "\n    }" + text[end:]


@lru_cache(maxsize=3)
def loader(mode):
    @lru_cache(maxsize=None)
    def kernel(name, inputs, output):
        if name != "qsa_partial" or mode == "current":
            return kernels.kernel(name, inputs, output)
        return mx.fast.metal_kernel(
            name="qwengine_partial_" + mode,
            input_names=list(inputs),
            output_names=list(output),
            source=source(mode),
        )

    return kernel


@contextmanager
def select(name, calls=None):
    resolve = loader(name)
    before = resolve.cache_info()
    with patch.object(attention, "kernel", resolve):
        yield
    # The partial and the reduction each look up one kernel per invocation.
    # Count both outside the timed interval, including first-time compilation.
    after = resolve.cache_info()
    lookups = after.hits + after.misses - before.hits - before.misses
    if calls is not None and lookups != 2 * calls:
        raise ValueError(f"expected {calls} sparse invocations, saw {lookups} lookups")


def check_variants():
    root = Path(__file__).resolve().parents[2] / "metal/tests"
    for name in NAMES:
        with select(name):
            tests = unittest.defaultTestLoader.discover(
                str(root), pattern="test_attention.py"
            )
            if tests.countTestCases() < 7:
                raise RuntimeError("missing mask tests")
            result = unittest.TextTestRunner().run(tests)
            if not result.wasSuccessful() or result.skipped:
                raise RuntimeError("attention check failed on " + name)


def orders(rounds):
    yield NAMES
    for i in range(rounds):
        order = NAMES[i % 3 :] + NAMES[: i % 3]
        yield order[::-1] if i % 2 else order


def record(component, length, width, calls, times, compared, states):
    data = dict(
        component=component,
        device=mx.device_info()["device_name"],
        length=length,
        width=width,
        calls=calls,
        ns=times,
        checked_elements=compared,
        active_arrays=states,
        sources={name: sha256(source(name).encode()).hexdigest() for name in NAMES},
    )
    print(json.dumps(data), flush=True)


def isolated(length, width):
    mx.random.seed(length + width)

    def generate(heads, n, dim=256):
        return mx.random.normal((1, heads, n, dim)).astype(mx.bfloat16)

    data = generate(1, length, 128)
    query = mx.random.normal((1, 4, width, 128))
    pad = mx.array([0])
    scores = indexer.block_scores(query, data, pad, length)
    pos, valid = indexer.selected_positions(scores, pad, length)
    q, k, v = generate(16, width), generate(2, length), generate(2, length)
    mx.eval(pos, valid, q, k, v)
    del data, query, scores
    times = {name: [] for name in NAMES}
    calls = max(1, 32 // width)
    expected = None
    for trial, order in enumerate(orders(12)):
        for name in order:
            with select(name, calls):
                mx.synchronize()
                begin = perf_counter_ns()
                outputs = [
                    attention.indexed_attention(q, k, v, pos, valid)
                    for _ in range(calls)
                ]
                mx.eval(outputs)
                ns = perf_counter_ns() - begin
            if trial:
                times[name].append(ns)
            if expected is None:
                expected = outputs[0]
            checks = [
                mx.array_equal(expected.view(mx.uint16), x.view(mx.uint16))
                for x in outputs
            ]
            if not mx.all(mx.stack(checks)).item():
                raise RuntimeError("different attention output")
            del outputs
    record("attention", length, width, calls, times, expected.size * calls, 0)


def full(checkpoint):
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.options import decode_buffers
    from qwengine_mlx.verify import Verifier
    from session_suite import archive

    model, tok, _ = load_engine(checkpoint, "gpu")
    limits = decode_buffers(True, 1)
    if (
        len(limits) != 2
        or sum(
            isinstance(layer.self_attn, attention.MetalAttention)
            for layer in model.layers
            if layer.layer_type != "linear_attention"
        )
        != 10
    ):
        raise RuntimeError("requires M4 Max sparse attention and default MLX buffers")
    docs = tok.encode(archive(100) + archive(101), add_special_tokens=False)
    _, answer = edit_case(192, 93, "update")
    supplied = tok.encode(answer, add_special_tokens=False)[:128]
    if len(supplied) != 128 or len(docs) < 20971:
        raise RuntimeError("short sequence")

    def run(name, width, cache):
        view = Verifier(model, match_greedy=True) if width > 1 else None
        chunks = [mx.array(supplied[i : i + width])[None] for i in range(0, 128, width)]
        state = deepcopy(cache)
        mx.eval(chunks, [c.state for c in state])
        outputs = []
        settings = (
            dict(MLX_MAX_OPS_PER_BUFFER=220, MLX_MAX_MB_PER_BUFFER=320)
            if view
            else limits
        )
        with select(name, 10 * len(chunks)), mx.config.scoped_update(**settings):
            mx.synchronize()
            begin = perf_counter_ns()
            for ids in chunks:
                y = view(ids, state) if view else model(ids, cache=state)
                selected = mx.argmax(
                    y - mx.logsumexp(y, axis=-1, keepdims=True), axis=-1
                )
                mx.eval(selected)
                if view:
                    view.commit(width)
                outputs.append(selected)
            elapsed = perf_counter_ns() - begin
        return mx.concatenate(outputs, axis=1), state, elapsed

    for length in (4095, 20971):
        base = model.make_cache()
        ids = mx.array(docs[:length])[None]
        for i in range(0, length, 1024):
            model.model(ids[:, i : i + 1024], cache=base)
            mx.eval([c.state for c in base])
        expected, reference, _ = run("current", 1, base)
        mx.eval(expected, [c.state for c in reference])
        for width in WIDTHS:
            times = {name: [] for name in NAMES}
            for trial, order in enumerate(orders(6)):
                for name in order:
                    actual, state, elapsed = run(name, width, base)
                    if not mx.array_equal(actual, expected).item():
                        raise ValueError("greedy predictions changed")
                    arrays = check_cache(reference, state)
                    if trial:
                        times[name].append(elapsed)
                    del state
            record("model", length, width, 128 // width, times, expected.size, arrays)
        del base, reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tests", action="store_true")
    p.add_argument("--isolated", action="store_true")
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if not any((args.tests, args.isolated, args.model)):
        p.error("choose --tests, --isolated or --model")
    mx.set_cache_limit(1024**3)
    if args.tests:
        check_variants()
    if args.isolated:
        for length in (4095, 20971, 131072):
            for width in WIDTHS:
                isolated(length, width)
    if args.model:
        full(args.model)


if __name__ == "__main__":
    main()
