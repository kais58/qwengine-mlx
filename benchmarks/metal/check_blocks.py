"""Compare full target logits and active Qwen4 state at verification boundaries.

Run on the pinned Studio profile. This loads the actual model. No saved logits,
token fixtures or draft model are required. The random inputs exercise dense
and sparse attention, two SDPA transitions and KV capacity changes.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path


CASES = ((61, 8), (384, 8), (511, 3), (1022, 7), (2046, 8), (2600, 8))


def active_state(layer):
    from mlx_lm.models.cache import ArraysCache, CacheList

    if isinstance(layer, CacheList):
        # Allocated slack can differ on opposite sides of a growth boundary.
        for child in layer.caches:
            yield child.offset
            yield from child.keys_and_values()
    elif isinstance(layer, ArraysCache):
        tensors, padding, lengths = layer.state
        yield from tensors
        yield padding
        yield lengths
    else:
        raise TypeError(f"unsupported cache type {type(layer)}")


def check_cache(reference, actual):
    import mlx.core as mx

    checks = []
    for i, (a, b) in enumerate(zip(reference, actual, strict=True)):
        if type(a) is not type(b):
            raise ValueError(f"layer {i} changed cache type")
        for j, (x, y) in enumerate(zip(active_state(a), active_state(b), strict=True)):
            if type(x) is not type(y):
                raise ValueError(f"layer {i} field {j} changed type")
            if isinstance(x, mx.array):
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError(f"layer {i} field {j} changed shape or dtype")
                checks.append((i, j, mx.array_equal(x, y)))
            elif x != y:
                raise ValueError(f"layer {i} field {j} changed from {x} to {y}")
    mx.eval([equal for _, _, equal in checks])
    for i, j, equal in checks:
        if not equal.item():
            raise ValueError(f"state differs at layer {i} field {j}")
    return len(checks)


def compare(model, offset, width, keep):
    import mlx.core as mx

    from qwengine_mlx.verify import Verifier

    ids = mx.random.randint(0, 3850, (1, offset + width))
    cache = model.make_cache()
    for i in range(0, offset, 256):
        model.model(ids[:, i : min(offset, i + 256)], cache=cache)
        mx.eval([c.state for c in cache])
    other = deepcopy(cache)
    reference = []
    for i in range(offset, offset + keep):
        reference.append(model(ids[:, i : i + 1], cache=cache))
        mx.eval(reference[-1])
    expected = mx.concatenate(reference, axis=1)
    verify = Verifier(model, match_greedy=True)
    actual = verify(ids[:, offset:], other)[:, :keep]
    verify.commit(keep)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("different logits shape or dtype")
    different = mx.sum(actual != expected).item()
    if different:
        raise ValueError(f"{offset=} {width=} {keep=} changed {different} logits")
    return dict(
        offset=offset,
        width=width,
        keep=keep,
        logits=actual.size,
        different=different,
        identical_state_arrays=check_cache(cache, other),
    )


# Also test a partial final tile, a rejected suffix and each change in
# partitioning across a lookup block. Each tuple is (offset, width, kept).
WIDE = (
    (55, 9, 9),
    (61, 16, 16),
    (384, 33, 32),
    (511, 24, 24),
    (1016, 32, 32),
    (1023, 64, 63),
    (2016, 128, 102),
    (2600, 128, 128),
    (8191, 64, 43),
    (16416, 32, 9),
)
WIDTHS = (8, 16, 24, 32, 64, 96, 128)
DRAFT_WIDTHS = tuple(range(2, 9))


def paired_order(widths, *, seed=653, pairs=6):
    """One warm-up and balanced, alternating pairs at every width."""
    from random import Random

    random = Random(seed)
    order = list(widths)
    starts = {w: random.getrandbits(1) for w in order}
    for rep in range(pairs + 1):
        random.shuffle(order)
        for w in order:
            labels = ("previous", "current")
            if (rep + starts[w]) % 2:
                labels = labels[::-1]
            yield rep, w, labels


def paired_projections(run, widths, previous, check, *, kernel_name="verify_qmv"):
    """Swap projection kernels, including the previous expert tile sizes."""
    from functools import lru_cache
    from hashlib import sha256
    from importlib.resources import files
    from unittest.mock import patch

    import mlx.core as mx

    from qwengine_mlx import qmv

    original = qmv.kernel
    baseline = previous.read_bytes()
    current = files("qwengine_mlx").joinpath(kernel_name + ".metal").read_bytes()
    if baseline == current:
        raise ValueError("identical projection kernels")

    @lru_cache(None)
    def prior(inputs, output):
        return mx.fast.metal_kernel(
            name=f"qwengine_{kernel_name}_prior",
            input_names=list(inputs),
            output_names=[output],
            source=baseline.decode(),
        )

    def dispatch(name, inputs, output):
        if name == kernel_name:
            return prior(inputs, output)
        return original(name, inputs, output)

    hashes = {
        k: sha256(v).hexdigest()
        for k, v in (("previous", baseline), ("current", current))
    }
    for rep, width, order in paired_order(widths):
        counts, timings = {}, {}
        for name in order:
            before = prior.cache_info()
            rows = qmv.EXPERT_ROWS
            if name == "previous" and kernel_name == "expert_qmm":
                rows = 8 if width <= 384 else 16
            with (
                patch.object(
                    qmv, "kernel", dispatch if name == "previous" else original
                ),
                patch.object(qmv, "EXPERT_ROWS", rows),
            ):
                actual, state, ns = run(width)
            if (prior.cache_info() != before) != (name == "previous"):
                raise ValueError("expected the previous kernel only on its own pass")
            counts[name] = check(width, actual, state)
            timings[name] = ns
        if rep:
            yield dict(
                pair=rep,
                width=width,
                order=order,
                sha256=hashes,
                ns=timings,
                identical_state_arrays=counts,
            )


def measure_lookups(model, tokenizer, *, draft=False, previous=None):
    """Score the same supplied positions starting at one saved state."""
    from random import Random
    from statistics import median
    from time import perf_counter_ns

    import mlx.core as mx

    from edit_suite import edit_case
    from qwengine_mlx.verify import Verifier

    offset = 3411
    # Use a multiple of all widths to avoid timing a partial last block.
    length = 840 if draft else 384
    widths = DRAFT_WIDTHS if draft else WIDTHS
    _, example = edit_case(192, 93, "update")
    sequence = tokenizer.encode(example, add_special_tokens=False)
    assert len(sequence) >= offset
    seed = mx.array(sequence[:offset])[None]
    cache = model.make_cache()
    for i in range(0, offset, 1024):
        model.model(seed[:, i : i + 1024], cache=cache)
        mx.eval([c.state for c in cache])

    def run(width):
        if length % width:
            raise ValueError("Choose a width that divides the supplied length")
        view = Verifier(model, match_greedy=True)
        spans = [
            mx.array(sequence[i : i + width])[None] for i in range(0, length, width)
        ]
        current = deepcopy(cache)
        mx.eval(spans, [c.state for c in current])
        out = []
        with mx.config.scoped_update(
            MLX_MAX_OPS_PER_BUFFER=220, MLX_MAX_MB_PER_BUFFER=320
        ):
            start = perf_counter_ns()
            for ids in spans:
                y = view(ids, current)
                prediction = mx.argmax(
                    y - mx.logsumexp(y, axis=-1, keepdims=True), axis=-1
                )
                mx.eval(prediction)
                view.commit(width)
                out.append(prediction)
            elapsed = perf_counter_ns() - start
        return mx.concatenate(out, axis=1), current, elapsed

    reference, state, _ = run(8)
    mx.eval(reference, [c.state for c in state])

    def check(width, actual, current):
        if not mx.array_equal(actual, reference).item():
            raise ValueError(f"Predictions changed at width {width}")
        return check_cache(state, current)

    if previous is not None:
        for result in paired_projections(run, widths, previous, check):
            yield dict(offset=offset, positions=length, **result)
        return
    order = list(widths)
    samples = {w: [] for w in order}
    counts = {}
    rng = Random(653)
    for rep in range(4):
        if rep:
            rng.shuffle(order)
        for width in order:
            actual, current, elapsed = run(width)
            arrays = check(width, actual, current)
            if not rep:
                counts[width] = arrays
            else:
                samples[width].append(elapsed)
    for width, times in samples.items():
        yield dict(
            offset=offset,
            width=width,
            positions=length,
            identical_state_arrays=counts[width],
            ns=times,
            rows_s=length * 1e9 / median(times),
        )


def main():
    import mlx.core as mx

    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.verify import supports_ordered

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--wide", action="store_true", help="Test matching copies across 9 to 128 rows"
    )
    parser.add_argument(
        "--time",
        action="store_true",
        help="Also time supplied file rows in matching mode",
    )
    parser.add_argument(
        "--draft-time",
        action="store_true",
        help="Also time target verification at each neural draft width, from 2 to 8",
    )
    parser.add_argument(
        "--previous-qmv",
        type=Path,
        help="with --time or --draft-time, alternate with a trusted earlier verify_qmv.metal",
    )
    args = parser.parse_args()
    if args.previous_qmv and not (args.time or args.draft_time):
        parser.error("--previous-qmv needs --time or --draft-time")
    mx.set_cache_limit(1024**3)
    mx.random.seed(526)
    model, tokenizer, _ = load_engine(args.checkpoint, "gpu")
    if not supports_ordered(model):
        parser.error("requires the M4 Max Q4 profile")
    mx.eval(model.parameters())
    if args.wide:
        checks = WIDE
    else:
        checks = [(n, w, w) for n, w in CASES]
        checks.extend(
            (n, w, k) for (n, w), k in zip(CASES, (1, 4, 2, 3, 5, 7), strict=True)
        )
    for offset, width, keep in checks:
        print(json.dumps(compare(model, offset, width, keep)), flush=True)
    for enabled, draft in ((args.time, False), (args.draft_time, True)):
        if enabled:
            for row in measure_lookups(
                model, tokenizer, draft=draft, previous=args.previous_qmv
            ):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
