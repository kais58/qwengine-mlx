"""Compare the two shared input projections with a joint Metal SwiGLU.

Upstream 39d539c retiled the FP8 shared projections at specific widths.
Here the alternative uses the existing affine Q4 gate/up kernel on dense
inputs in the matching verifier. No changes to the server are required.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import mlx.core as mx
from mlx import nn
from mlx_lm.models.qwen4_exp.layers import MLP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_blocks import check_cache, paired_order  # noqa: E402
from edit_suite import edit_case  # noqa: E402
from qwengine_mlx.ordered import ordered  # noqa: E402
from qwengine_mlx.qmv import project  # noqa: E402

WIDTHS = (2, 4, 8, 16, 32, 64, 128)
N = 128


def equal(a, b):
    if (
        a.shape != b.shape
        or a.dtype != b.dtype
        or not mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
    ):
        raise ValueError(f"changed {a.dtype} output at {a.shape}")


class Joint(nn.Module):
    def __init__(self, layer):
        super().__init__()
        gate, up = layer.gate_proj, layer.up_proj
        if not (
            type(layer) is MLP
            and gate.fused
            and up.fused
            and gate.weight.shape == up.weight.shape == (512, 256)
        ):
            raise ValueError("expected Q4 shared expert")
        self.gate = gate.base
        self.up = up.base
        self.down = layer.down_proj

    def hidden(self, x):
        return project(self.gate, x, up=self.up)

    def __call__(self, x):
        return self.down(self.hidden(x))


def separate(layer, x):
    return nn.silu(layer.gate_proj(x)) * layer.up_proj(x)


def emit(**data):
    print(json.dumps(dict(device=mx.device_info()["device_name"], **data)), flush=True)


def synthetic():
    mx.random.seed(39539)
    for seed in range(3):
        base = MLP(2048, 512)
        nn.quantize(base, group_size=64, bits=4)
        base.set_dtype(mx.bfloat16)
        base.eval()
        layer = ordered(base)
        joint = Joint(layer)
        values = mx.random.normal((1, N, 2048))
        if seed == 2:
            values *= 2.0 ** mx.random.randint(-10, 8, (1, N, 1))
        x = values.astype(mx.bfloat16)
        count = 0
        for n in range(2, N + 1):
            original = separate(layer, x[:, :n])
            equal(original, joint.hidden(x[:, :n]))
            count += original.size
        emit(test="synthetic", sample=seed, checked=count)


def component(model):
    mx.random.seed(39540)
    layers = [ordered(layer.mlp.shared_expert) for layer in model.layers]
    joint = [Joint(layer) for layer in layers]
    data = mx.random.normal((len(layers), 1, N, 2048)).astype(mx.bfloat16)
    for pair, width, order in paired_order(WIDTHS, seed=39540):
        inputs = [mx.contiguous(t[:, :width]) for t in data]
        mx.eval(inputs)
        out, times = {}, {}
        for name in order:
            mx.synchronize()
            start = perf_counter_ns()
            if name == "previous":
                results = [
                    separate(layer, x) for layer, x in zip(layers, inputs, strict=True)
                ]
            else:
                results = [
                    layer.hidden(x) for layer, x in zip(joint, inputs, strict=True)
                ]
            mx.eval(results)
            times[name] = perf_counter_ns() - start
            out[name] = mx.concatenate(results, axis=0)
        equal(out["previous"], out["current"])
        if pair:
            emit(
                test="shared",
                pair=pair,
                width=width,
                order=order,
                ns=times,
                checked=out["previous"].size,
            )


def full(model, tokenizer):
    from qwengine_mlx.verify import Verifier

    offset = 3411
    _, example = edit_case(192, 93, "update")
    sequence = tokenizer.encode(example, add_special_tokens=False)
    if len(sequence) < offset + N or len(model.layers) != 40:
        raise ValueError("short input or wrong model")
    prefix = mx.array(sequence[:offset])[None]
    cache = model.make_cache()
    for i in range(0, offset, 1024):
        model.model(prefix[:, i : i + 1024], cache=cache)
        mx.eval([c.state for c in cache])

    def run(width, fused):
        view = Verifier(model, match_greedy=True) if width > 1 else None
        if fused:
            for layer in view.model.layers:
                layer.mlp.shared_expert = Joint(layer.mlp.shared_expert)
            if any(type(layer.mlp.shared_expert) is not MLP for layer in model.layers):
                raise RuntimeError("shared expert changed on the original model")
        spans = [
            mx.array(sequence[i : i + width])[None]
            for i in range(offset, offset + N, width)
        ]
        state = deepcopy(cache)
        mx.eval(spans, [c.state for c in state])
        result = []
        with mx.config.scoped_update(
            MLX_MAX_OPS_PER_BUFFER=220, MLX_MAX_MB_PER_BUFFER=320
        ):
            mx.synchronize()
            begin = perf_counter_ns()
            for ids in spans:
                y = view(ids, state) if view else model(ids, cache=state)
                predicted = mx.argmax(
                    y - mx.logsumexp(y, axis=-1, keepdims=True), axis=-1
                )
                mx.eval(predicted)
                if view:
                    view.commit(width)
                result.append(y)
            elapsed = perf_counter_ns() - begin
        return mx.concatenate(result, axis=1), state, elapsed

    expected, reference, _ = run(1, False)
    mx.eval(expected, [c.state for c in reference])
    for pair, width, order in paired_order(WIDTHS, seed=39541):
        times, counts = {}, {}
        for name in order:
            output, state, times[name] = run(width, name == "current")
            equal(expected, output)
            counts[name] = check_cache(reference, state)
            del output, state
        if pair:
            emit(
                test="model",
                pair=pair,
                width=width,
                order=order,
                ns=times,
                checked=expected.size,
                arrays=counts,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    synthetic()
    if args.model:
        from qwengine_mlx.backend import load_engine
        from qwengine_mlx.verify import supports_ordered

        mx.set_cache_limit(1024**3)
        model, tokenizer, _ = load_engine(args.model, "gpu")
        if not supports_ordered(model):
            raise ValueError("requires the M4 Max matching profile")
        component(model)
        full(model, tokenizer)
