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


def main():
    import mlx.core as mx

    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.verify import supports_ordered

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    mx.set_cache_limit(1024**3)
    mx.random.seed(526)
    model, _, _ = load_engine(args.checkpoint, "gpu")
    if not supports_ordered(model):
        parser.error("requires the M4 Max Q4 profile")
    mx.eval(model.parameters())
    for offset, width in CASES:
        print(json.dumps(compare(model, offset, width, width)), flush=True)
    for (offset, width), keep in zip(CASES, (1, 4, 2, 3, 5, 7), strict=True):
        print(json.dumps(compare(model, offset, width, keep)), flush=True)


if __name__ == "__main__":
    main()
