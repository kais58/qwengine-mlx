"""Compare full and staged QSA score buffers on the M4.

The isolated index uses synthetic queries and BF16 cache entries. With a
checkpoint, also time complete 3,072-token spans of the long ledger after
an identical prefill. All measurements check the selected positions, or
every hidden output and every active cache array on the full model.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx

from check_blocks import check_cache
from long_edits import ledgers
from qwengine_mlx import indexer
from suite import Run

TILES = (0, 256, 512)
CASES = (
    (1024, 65536),
    (1024, 65540),
    (1024, 69632),
    (1024, 98304),
    (1024, 123948),
    (1024, 131072),
    (768, 98304),
    (768, 123948),
    (768, 131072),
)
OFFSETS = (65536, 98304, 120832)
CHUNKS = 3


def order(rounds, variants):
    """Warm up once, then rotate the labels and their direction."""
    yield 0, variants
    for i in range(rounds):
        labels = variants[i % 3 :] + variants[: i % 3]
        yield i + 1, labels if i % 2 == 0 else labels[::-1]


def trial(name, offset, width, parts, prepare, run, check, rounds, variants):
    ns = {tile: [] for tile in variants}
    memory = {tile: [] for tile in variants}
    reference = None
    counts = None
    for i, labels in order(rounds, variants):
        for tile in labels:
            state = prepare()
            mx.synchronize()
            mx.reset_peak_memory()
            before = mx.get_active_memory()
            start = perf_counter_ns()
            actual = run(tile, state)
            elapsed = perf_counter_ns() - start
            extra = mx.get_peak_memory() - before
            if reference is None:
                reference = actual
            comparisons = check(reference, actual)
            if counts is not None and counts != comparisons:
                raise ValueError("comparison changed shape")
            counts = comparisons
            if i:
                ns[tile].append(elapsed)
                memory[tile].append(extra)
            del actual, state
    print(
        json.dumps(
            dict(
                component=name,
                offset=offset,
                width=width,
                parts=parts,
                ns=ns,
                extra_bytes=memory,
                compared=counts,
            )
        ),
        flush=True,
    )


def equal(reference, actual):
    checks = []
    for a, b in zip(reference, actual, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("shape or dtype changed")
        checks.append(mx.array_equal(a, b))
    if not mx.all(mx.stack(checks)).item():
        raise ValueError("output changed")
    return sum(a.size for a in actual)


def index(width, length, variants=TILES):
    q = mx.random.normal((1, 4, width, 128))
    data = mx.random.normal((1, 1, length + 91, 128)).astype(mx.bfloat16)
    pad = mx.array([17], mx.int32)
    mx.eval(q, data, pad)

    def run(tile, state):
        if tile:
            result = indexer._large_prefill(q, data, pad, length, tile)
        else:
            scores = indexer._prefill_scores(q, data, pad, length)
            result = indexer.selected_positions(scores, pad, length)
        mx.eval(result)
        return result

    trial("index", length - width, width, 1, lambda: None, run, equal, 12, variants)
    mx.clear_cache()


def ledger(tokenizer):
    client = Run.__new__(Run)
    client.tokenizer = tokenizer
    _, messages, _, _ = list(ledgers(client))[-1]
    tokens = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=None,
        reasoning_effort="off",
    )
    if len(tokens) != 123948:
        raise ValueError("unexpected ledger tokenization")
    return mx.array([tokens])


def span(model, base, ids, offset, variants):
    inputs = [
        mx.contiguous(ids[:, start : start + 1024])
        for start in range(offset, offset + CHUNKS * 1024, 1024)
    ]
    mx.eval(inputs)

    def prepare():
        state = deepcopy(base)
        mx.eval([s.state for s in state])
        mx.clear_cache()
        return state

    expected = CHUNKS * sum(
        layer.layer_type == "full_attention" for layer in model.layers
    )
    if not expected:
        raise ValueError("missing attention layers")
    staged = indexer._large_prefill

    def run(tile, state):
        hidden = []
        calls = 0

        def counted(*args):
            nonlocal calls
            calls += 1
            return staged(*args)

        # Force all three policies even if the production cutoff changes.
        with (
            patch.object(indexer, "_PREFILL_TILE", tile),
            patch.object(indexer, "_stage_scores", lambda rows, blocks: True),
            patch.object(indexer, "_large_prefill", counted),
        ):
            for x in inputs:
                h = model.model(x, cache=state)
                hidden.append(h)
                mx.async_eval(h, [s.state for s in state])
                mx.clear_cache()
        mx.eval(hidden, [s.state for s in state])
        if calls != (expected if tile else 0):
            raise ValueError(f"unexpected staged count {calls} for tile {tile}")
        return hidden, state

    def check(reference, actual):
        return dict(
            attention_calls=expected,
            hidden=equal(reference[0], actual[0]),
            arrays=check_cache(reference[1], actual[1]),
        )

    trial("model", offset, 1024, CHUNKS, prepare, run, check, 6, variants)


def full(checkpoint, variants=TILES):
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.verify import supports_ordered

    model, tokenizer, _ = load_engine(checkpoint, "gpu")
    if not supports_ordered(model):
        raise ValueError("requires M4 Max and the Q4 checkpoint")
    ids = ledger(tokenizer)
    mx.eval(model.parameters(), ids)
    cache = model.make_cache()
    for start in range(0, max(OFFSETS) + 1, 1024):
        if start in OFFSETS:
            mx.eval([s.state for s in cache])
            span(model, cache, ids, start, variants)
        if start < max(OFFSETS):
            model.model(ids[:, start : start + 1024], cache=cache)
            mx.async_eval([s.state for s in cache])
            mx.clear_cache()


def main():
    # Compare the explicit waits originally tested at 056479f, or keep
    # the same 256-row grouping and change only submission timing.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument(
        "--nonblocking",
        action="store_true",
        help="compare lazy and queued groups against one matrix",
    )
    args = parser.parse_args()
    mx.set_cache_limit(1024**3)
    mx.random.seed(118)
    grouped = indexer._large_prefill

    def measured(q, data, pad, length, tile):
        if tile == "queued":
            return grouped(q, data, pad, length, 256)
        if tile == "lazy":
            return grouped(q, data, pad, length, 256, submit=lambda _: None)
        return grouped(q, data, pad, length, tile, submit=mx.eval)

    variants = (0, "lazy", "queued") if args.nonblocking else TILES
    with patch.object(indexer, "_large_prefill", measured):
        for width, length in CASES:
            index(width, length, variants)
        if args.checkpoint:
            full(args.checkpoint, variants)


if __name__ == "__main__":
    main()
