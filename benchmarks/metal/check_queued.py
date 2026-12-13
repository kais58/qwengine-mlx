"""Repeat the staged index test without waiting after each group of queries.

Run against the same engine as check_score_memory.py. All other components,
input shapes and measurement boundaries are unchanged.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

import check_score_memory as trial
from qwengine_mlx import indexer


def split(q, data, pad, length, policy):
    keys = indexer._key_matrix(data, pad, length)
    rows = q.shape[2]
    top = []
    for start in range(0, rows, 256):
        stop = min(start + 256, rows)
        scores = indexer._pool_queries(
            q[:, :, start:stop], keys, pad, length - rows + stop
        )
        top.append(indexer._top_blocks(scores))
        del scores
        if stop < rows and policy == "queued":
            mx.async_eval(top[-1])
    return indexer._positions(mx.concatenate(top, axis=1), pad, length)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    args = parser.parse_args()
    mx.set_cache_limit(1024**3)
    mx.random.seed(118)
    with (
        patch.object(trial, "TILES", (0, "lazy", "queued")),
        patch.object(indexer, "_large_prefill", split),
    ):
        for w, n in trial.CASES:
            trial.index(w, n)
        if args.checkpoint:
            trial.full(args.checkpoint)


if __name__ == "__main__":
    main()
