"""Compare the same merged decode batches across builds, including active state.

Run once without --reference, then rerun with the first JSONL as the reference.
A batch can use a different reduction from an isolated request. Compare like for
like, holding every input, left pad, cache offset and batch size fixed.
"""

import argparse
import hashlib
import json
from pathlib import Path

CASES = ((2, 47), (5, 83), (8, 127), (32, 61), (3, 2050))


def fingerprint(tensors):
    import mlx.core as mx
    import numpy as np

    sha = hashlib.sha256()
    count = 0
    for tensor in tensors:
        if tensor is None:
            sha.update(b"None")
            continue
        sha.update(repr((tensor.shape, tensor.dtype)).encode())
        if tensor.dtype == mx.bfloat16:
            tensor = tensor.view(mx.uint16)
        sha.update(memoryview(np.ascontiguousarray(tensor)).cast("B"))
        count += 1
    return count, sha.hexdigest()


def contents(cache):
    from mlx_lm.models.cache import ArraysCache, CacheList

    for layer in cache:
        if isinstance(layer, CacheList):
            for child in layer.caches:
                yield child.offset
                yield child.left_padding
                yield child.keys[:, :, : child._idx]
                yield child.values[:, :, : child._idx]
        elif isinstance(layer, ArraysCache):
            state, padding, lengths = layer.state
            yield from state
            yield padding
            yield lengths
        else:
            raise TypeError(type(layer))


def exercise(model, batch, length):
    import mlx.core as mx
    from mlx_lm.generate import _merge_caches

    # Form a real padded cache, with unequal lengths and independent histories.
    histories = []
    for seq in range(batch):
        n = length - (seq * 7) % 23
        ids = (mx.arange(n, dtype=mx.int32) * (seq + 3) + 1511 * seq) % 32000
        state = model.make_cache()
        for i in range(0, n, 1024):
            model.model(ids[None, i : i + 1024], cache=state)
            mx.eval([c.state for c in state])
        histories.append(state)
    merged = _merge_caches(histories)
    mx.eval([c.state for c in merged])
    del histories, state
    logits = []
    ids = mx.arange(batch, dtype=mx.int32)[:, None] + 7
    for i in range(4):
        if i == 2 and batch > 2:
            # Retire one sequence, then reorder every survivor.
            order = mx.arange(batch - 1, 0, -1)
            ids = ids[order]
            for layer in merged:
                layer.filter(order)
        y = model(ids, cache=merged)
        mx.eval(y, [c.state for c in merged])
        logits.append(y)
        ids = mx.argmax(y, axis=-1)
    count, state_sha = fingerprint(contents(merged))
    return dict(
        batch=batch,
        length=length,
        logits=sum(x.size for x in logits),
        logits_sha256=fingerprint(logits)[1],
        state_arrays=count,
        state_sha256=state_sha,
    )


def run(checkpoint, reference):
    import mlx.core as mx
    from qwengine_mlx.backend import load_engine

    expected = None
    if reference is not None:
        expected = [json.loads(line) for line in reference.read_text().splitlines()]
        if len(expected) != len(CASES):
            raise ValueError("incorrect number of reference cases")
    mx.set_cache_limit(1024**3)
    model, _, _ = load_engine(checkpoint, "gpu")
    for index, case in enumerate(CASES):
        result = exercise(model, *case)
        print(json.dumps(result), flush=True)
        if expected is not None and expected[index] != result:
            raise ValueError(f"batch check failed at {case}")
        mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    run(args.checkpoint, args.reference)
