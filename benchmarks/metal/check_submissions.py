"""Time early layer submissions and decode-only buffer limits for Qwen4.

Run in a private process. The submission hook is installed only around one
forward loop. Each case warms every variant and compares complete BF16 output
and active cache bytes against that case's unmodified run. See MLXSERVE.md.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from restart_suite import fingerprint  # noqa: E402

# Mode, rows, width, steps, prompt length. Timed forwards start after a
# common prefix. Batch rows get distinct one-token suffixes before timing.
SERIAL = (
    ("single", 1, 1, 24, 4101),
    *(
        ("match", 1, w, max(1, min(16, 128 // w)), 4101)
        for w in (2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128)
    ),
    ("fast", 1, 8, 16, 4101),
    ("fast", 1, 768, 1, 4101),
    ("prefill", 1, 256, 4, 4101),
    ("prefill", 1, 1024, 3, 4101),
)
BATCH = tuple(
    ("batch", b, 1, 12, offset)
    for offset, b in ((128, 2), (128, 8), (128, 32), (8192, 8), (32768, 4), (65536, 2))
)
# A label maps to (layer stride, operations, MB). Zero leaves a setting alone.
SUBMIT = {"base": (0, 0, 0), **{f"every{i}": (i, 0, 0) for i in (2, 4, 8, 10, 20)}}
BUFFERS = {
    "base": (0, 0, 0),
    "mb512": (0, 0, 512),
    "ops220": (0, 220, 512),
    "ops600": (0, 600, 1024),
    "every4": (4, 0, 0),
    "both": (4, 0, 512),
}
OPS, MB = "MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"


def order(choices, seed):
    """A warm-up and a balanced Williams design for six variants."""
    if len(choices) != 6:
        raise ValueError("expected six choices")
    labels = list(choices)
    rng = Random(seed)
    rng.shuffle(labels)
    shifts = list(range(6))
    rng.shuffle(shifts)
    yield list(choices)
    for i in shifts:
        yield [labels[(i + j) % 6] for j in (0, 1, 5, 2, 4, 3)]


def limits(mode, stride, ops, mb):
    if mode == "single":
        return {OPS: 600, MB: 1024}
    if mode in ("match", "fast"):
        return {OPS: 220, MB: 320}
    return {k: v for k, v in ((OPS, ops), (MB, mb)) if v}


@contextmanager
def submit(block, stride, steps, enqueue):
    if not stride:
        yield
        return
    original = block.__call__
    seen = 0

    def call(self, x):
        nonlocal seen
        result = original(self, x)
        seen += 1
        if seen % stride == 0:
            enqueue(result)
        return result

    with patch.object(block, "__call__", call):
        yield
    if seen != steps * 40:
        raise RuntimeError(f"observed {seen} expert calls for {steps} steps")


def prefill(model, tokens, start, end, cache):
    import mlx.core as mx

    for offset in range(start, end, 1024):
        model.model(tokens[:, offset : min(offset + 1024, end)], cache=cache)
        mx.eval([c.state for c in cache])


def batch_prefix(model, prefix, rows):
    import mlx.core as mx
    from mlx_lm.generate import _merge_caches

    state = _merge_caches([prefix] * rows)
    ids = mx.arange(rows, dtype=mx.int32)[:, None] + 1151
    model.model(ids, cache=state)
    mx.eval([c.state for c in state])
    return state


def compare(left, right):
    """Check shapes and bytes, keeping large comparison buffers short-lived."""
    import mlx.core as mx

    checks = []
    count = size = 0

    def verify():
        mx.eval(checks)
        if not all(x.item() for x in checks):
            raise ValueError("output or state changed")
        checks.clear()

    for a, b in zip(left, right, strict=True):
        if type(a) is not type(b):
            raise ValueError("type changed")
        if not isinstance(a, mx.array):
            if a != b:
                raise ValueError("scalar changed")
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("shape or dtype changed")
        bits = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[a.itemsize]
        checks.append(mx.array_equal(a.view(bits), b.view(bits)))
        size += a.nbytes
        count += 1
        if size >= 256 * 1024**2:
            verify()
            size = 0
    if checks:
        verify()
    return count


def case(model, tokens, prefix, config, seed):
    import mlx.core as mx
    from check_batch import contents
    from check_blocks import active_state
    from qwengine_mlx.backend import MetalExperts
    from qwengine_mlx.verify import Verifier

    mode, rows, width, steps, offset = config
    batched = mode == "batch"
    base = batch_prefix(model, prefix, rows) if batched else prefix
    variants = BUFFERS if batched else SUBMIT

    def state_arrays(state):
        if batched:
            yield from contents(state)
        else:
            for layer in state:
                yield from active_state(layer)

    def run(label):
        state = deepcopy(base)
        verify = (
            Verifier(model, match_greedy=(mode == "match"))
            if mode in ("match", "fast")
            else None
        )
        spans = [
            mx.contiguous(tokens[:, offset + i * width : offset + (i + 1) * width])
            for i in range(steps)
        ]
        ids = mx.arange(rows, dtype=mx.int32)[:, None] + 271
        mx.eval(spans, ids, [c.state for c in state])
        mx.synchronize()
        y = []
        pending = None
        settings = limits(mode, *variants[label])
        stride = variants[label][0]
        mx.reset_peak_memory()
        with (
            mx.config.scoped_update(**settings),
            submit(MetalExperts, stride, steps, mx.async_eval),
        ):
            start = perf_counter_ns()
            for span in spans:
                if mode == "prefill":
                    y.append(model.model(span, cache=state))
                    mx.eval(y[-1], [c.state for c in state])
                    continue
                if verify:
                    scores = verify(span, state)
                else:
                    scores = model(ids, cache=state)
                y.append(scores)
                if mode != "fast":
                    scores = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
                ids = mx.argmax(scores, axis=-1).astype(mx.int32)
                if verify:
                    mx.eval(ids)
                    verify.commit(width)
                else:
                    mx.async_eval(ids)
                    if pending is not None:
                        mx.eval(pending)
                    pending = ids
            mx.eval(ids, [c.state for c in state])
            elapsed = perf_counter_ns() - start
        return y, state, elapsed, mx.get_peak_memory()

    records = []
    counts = None
    for trial, labels in enumerate(order(variants, seed)):
        ns, peak = {}, {}
        for label in labels:
            result, state, ns[label], peak[label] = run(label)
            if not trial and label == "base":
                reference = result, state
            elif compare(reference[0], result) != steps:
                raise ValueError("wrong step count")
            arrays = compare(state_arrays(reference[1]), state_arrays(state))
            if counts is not None and counts != arrays:
                raise ValueError("number of state arrays changed")
            counts = arrays
            del result, state
            if peak[label] > int(47.5 * 1024**3):
                raise RuntimeError("MLX memory budget exceeded")
        if trial:
            records.append(dict(order=labels, ns=ns, peak=peak))
    return dict(
        config=config,
        settings={k: [v[0], limits(mode, *v)] for k, v in variants.items()},
        arrays=counts,
        output=sum(x.size for x in reference[0]),
        records=records,
    )


def identity():
    return sha256(HERE.read_bytes()).hexdigest()


def execute(args):
    import mlx.core as mx
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.verify import supports_ordered
    import qwengine_mlx

    if mx.device_info()["device_name"] != "Apple M4 Max":
        raise ValueError("requires M4 Max")
    mx.set_cache_limit(1024**3)
    model, _, _ = load_engine(args.checkpoint, "gpu")
    mx.eval(model.parameters())
    if not supports_ordered(model):
        raise ValueError("requires the ordered Q4 build")
    engine = fingerprint(Path(qwengine_mlx.__file__).resolve().parents[1])
    defaults = {name: mx.config.get(name, 50) for name in (OPS, MB)}
    if defaults != {OPS: 50, MB: 50}:
        raise ValueError(f"unexpected MLX defaults {defaults}")
    values = Random(45373).choices(range(32, 32000), k=70000)
    tokens = mx.array(values, dtype=mx.int32)[None]
    mx.eval(tokens)
    cases = BATCH if args.group == "batch" else SERIAL
    if args.quick:
        cases = cases[:2]
    state = model.make_cache()
    pos = 0
    for i, config in enumerate(cases):
        end = config[-1]
        prefill(model, tokens, pos, end, state)
        pos = end
        row = case(model, tokens, state, config, 24383 + i)
        if defaults != {name: mx.config.get(name, 50) for name in (OPS, MB)}:
            raise ValueError("failed to restore defaults")
        row.update(engine=engine, driver=identity(), defaults=defaults)
        print(json.dumps(row), flush=True)
        mx.clear_cache()


def describe(row, config, index, engine):
    mode, rows, width, steps, offset = config
    variants = BUFFERS if mode == "batch" else SUBMIT
    if (
        tuple(row["config"]) != config
        or row["driver"] != identity()
        or row["engine"] != engine
        or row["defaults"] != {OPS: 50, MB: 50}
        or row["settings"] != {k: [v[0], limits(mode, *v)] for k, v in variants.items()}
        or row["arrays"] < 80
        or row["output"]
        != rows * width * steps * (2048 if mode == "prefill" else 248320)
    ):
        raise ValueError(f"incorrect measurement at {config}")
    times = {v: [] for v in variants}
    peak = 0
    for data, labels in zip(
        row["records"], list(order(variants, 24383 + index))[1:], strict=True
    ):
        if (
            data["order"] != labels
            or set(data["ns"]) != set(variants)
            or set(data["peak"]) != set(variants)
        ):
            raise ValueError("incomplete or unbalanced comparison")
        for v in labels:
            ns = data["ns"][v]
            mem = data["peak"][v]
            if (
                type(ns) is not int
                or ns <= 0
                or type(mem) is not int
                or not 0 < mem <= 47.5 * 1024**3
            ):
                raise ValueError("invalid timing or memory")
            times[v].append(ns)
            peak = max(peak, mem)
    rates = {
        v: median(a / b for a, b in zip(times["base"], seq)) for v, seq in times.items()
    }
    wins = {
        v: sum(a > b for a, b in zip(times["base"], seq)) for v, seq in times.items()
    }
    return dict(
        mode=mode,
        rows=rows,
        offset=offset,
        width=width,
        steps=steps,
        baseline_ms=median(times["base"]) / steps / 1e6,
        rates=rates,
        wins=wins,
        peak=peak,
    )


def summarize(args):
    engine = fingerprint(args.candidate)
    cases = BATCH if args.group == "batch" else SERIAL
    variants = BUFFERS if args.group == "batch" else SUBMIT
    records = list(map(json.loads, args.input.read_text().splitlines()))
    print(
        "| Test | Rows | Context | Width | Base ms | "
        + " | ".join(list(variants)[1:])
        + " | Peak GiB |"
    )
    print("| --- |" + " ---: |" * 10)
    for i, (row, config) in enumerate(zip(records, cases, strict=True)):
        d = describe(row, config, i, engine)
        stats = " | ".join(
            f"{d['rates'][v]:.3f}× ({d['wins'][v]})" for v in list(variants)[1:]
        )
        print(
            f"| {d['mode']} | {d['rows']} | {d['offset']:,} | {d['width']} | {d['baseline_ms']:.3f} | {stats} | {d['peak'] / 1024**3:.2f} |"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["serial", "batch"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--input", type=Path)
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    a = p.parse_args()
    if bool(a.checkpoint) == bool(a.input) or (a.input and a.quick):
        p.error("use --checkpoint for a new run or --input to check a complete run")
    if a.input:
        summarize(a)
    else:
        execute(a)
