"""Stress the 128-position matching limit on an isolated M4 Max.

This is a private verifier experiment. It never changes a worker's options.
Larger blocks use sorted routes so that at most four uses of a single expert
share one projection tile. All inputs are supplied in advance.
"""

import argparse
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx

from check_blocks import check_cache, compare
from check_score_memory import ledger
from edit_suite import edit_case
from qwengine_mlx import indexer, ordered, qmv, verify

SIZES = (64, 128, 192, 256, 384, 768)
N = 768
REPEATS = 6
CUTS = (
    (2007, 129, 128),
    (1020, 192, 137),
    (2499, 256, 256),
    (3337, 384, 291),
    (3411, 768, 768),
)


def sorted_groups(indices):
    if indices.ndim != 3 or indices.shape[0] != 1 or indices.shape[2] != 8:
        raise ValueError("expected a single sequence with eight routes")
    if indices.shape[1] <= 128:
        return (
            qmv.compact_groups(indices) if indices.shape[1] >= 64 else _peers(indices)
        )
    order, tiles = qmv.expert_tiles(indices, 256, 4)
    start, expert, count = mx.split(tiles, 3, axis=1)
    slot = mx.minimum(start + mx.arange(4, dtype=mx.uint32), order.size - 1)
    return mx.concatenate([count, expert, order[slot]], axis=1)


_peers = qmv.peer_groups


@contextmanager
def extended():
    with ExitStack() as stack:
        for module in (indexer, ordered, qmv, verify):
            stack.enter_context(patch.object(module, "MATCH_LOOKUP_LIMIT", N))
        stack.enter_context(patch.object(qmv, "peer_groups", sorted_groups))
        yield


def order():
    yield 0, SIZES
    for i in range(REPEATS):
        values = SIZES[i:] + SIZES[:i]
        yield i + 1, values if i % 2 == 0 else values[::-1]


def prefill(model, prefix):
    cache = model.make_cache()
    for start in range(0, prefix.shape[1], 1024):
        x = prefix[:, start : start + 1024]
        model.model(x, cache=cache)
        mx.async_eval([s.state for s in cache])
        mx.clear_cache()
    mx.eval([s.state for s in cache])
    return cache


def measure(model, prefix, tokens):
    offset = prefix.shape[1]
    cache = prefill(model, prefix)
    steps = {
        size: [mx.contiguous(tokens[:, i : i + size]) for i in range(0, N, size)]
        for size in SIZES
    }
    mx.eval(list(steps.values()))
    expected = None
    for attempt, sizes in order():
        for size in sizes:
            state = deepcopy(cache)
            view = verify.Verifier(model, match_greedy=True)
            mx.eval([s.state for s in state])
            mx.synchronize()
            mx.clear_cache()
            mx.reset_peak_memory()
            before = mx.get_active_memory()
            predictions = []
            ns = []
            with mx.config.scoped_update(
                MLX_MAX_OPS_PER_BUFFER=220 if offset <= 32768 else 50,
                MLX_MAX_MB_PER_BUFFER=320 if offset <= 32768 else 50,
            ):
                for ids in steps[size]:
                    start = perf_counter_ns()
                    y = view(ids, state)
                    choice = mx.argmax(
                        y - mx.logsumexp(y, axis=-1, keepdims=True), axis=-1
                    )
                    mx.eval(choice)
                    view.commit(size)
                    ns.append(perf_counter_ns() - start)
                    predictions.append(choice)
                    del y
            extra = mx.get_peak_memory() - before
            result = mx.concatenate(predictions, axis=1)
            if expected is None:
                expected, reference = result, state
            if not mx.array_equal(result, expected).item():
                raise ValueError(f"changed target choice at width {size}")
            arrays = check_cache(reference, state)
            if attempt:
                yield dict(
                    offset=offset,
                    trial=attempt,
                    width=size,
                    positions=N,
                    ns=ns,
                    extra_bytes=extra,
                    identical_state_arrays=arrays,
                )
            del state, view


def main():
    from qwengine_mlx.backend import load_engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--long", action="store_true", help="also use a 123,948-token prefix"
    )
    args = parser.parse_args()
    mx.random.seed(528)
    mx.set_cache_limit(1024**3)
    model, tokenizer, _ = load_engine(args.checkpoint, "gpu")
    if not verify.supports_ordered(model):
        raise ValueError("expected M4 Max and the pinned Q4 checkpoint")
    mx.eval(model.state)
    _, example = edit_case(192, 93, "update")
    ids = mx.array([tokenizer.encode(example, add_special_tokens=False)])
    if ids.size < 3411:
        raise ValueError("unexpected source length")
    with extended():
        for case in CUTS:
            print(json.dumps(compare(model, *case)), flush=True)
        for row in measure(model, ids[:, :3411], ids[:, :N]):
            print(json.dumps(row), flush=True)
        if args.long:
            mx.clear_cache()
            for row in measure(model, ledger(tokenizer), ids[:, :N]):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
