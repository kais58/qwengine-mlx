"""Score Qwen4 sparse-attention blocks directly in each sequence's cache."""

from copy import copy

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import BatchKVCache, KVCache

from .kernels import kernel
from .options import MATCH_LOOKUP_LIMIT


def block_scores(q, data, pad, length):
    n = length // 4
    batch, _, rows, _ = q.shape
    return kernel("qsa_scores", ("q", "data", "pad", "length", "capacity"), "out")(
        inputs=[q, data, pad, length, data.shape[2]],
        template=[("T", data.dtype)],
        grid=(n, batch, rows),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, rows, n)],
        output_dtypes=[mx.float32],
    )[0]


def _key_matrix(data, pad, length):
    blocks = length // 4
    ends = pad[:, None] + mx.arange(3, blocks * 4, 4)
    keys = mx.take_along_axis(
        data[:, 0], mx.minimum(ends, length - 1)[..., None], axis=1
    )
    return keys[:, None].astype(mx.float32).swapaxes(-1, -2)


def _pool_queries(q, keys, pad, length):
    blocks = keys.shape[-1]
    rows = q.shape[2]
    scores = q @ keys
    return kernel("qsa_pool", ("raw", "pad", "length"), "out")(
        inputs=[scores, pad, length],
        grid=(blocks, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, blocks)],
        output_dtypes=[mx.float32],
    )[0]


def _prefill_scores(q, data, pad, length):
    """Use MLX's matrix product for many queries over one sequence."""
    return _pool_queries(q, _key_matrix(data, pad, length), pad, length)


def _top_blocks(scores):
    """Select in score order, breaking ties by the original block number."""
    n = scores.shape[-1]
    m = scores.size // n
    if n < 2048 or (m == 1 and n < 4096):
        return mx.argpartition(scores, 511, axis=-1)[..., :512]
    # One run per 1024 inputs. Later rounds halve the number of runs,
    # using only 512 IDs per run. The first round ignores the prev alias.
    select = kernel("qsa_top", ("scores", "prev", "stride", "n"), "out")
    prev = scores
    first = True
    while True:
        stride = prev.shape[-1]
        tiles = (stride + 1023) // 1024
        threads = 256 if first else 128
        prev = select(
            inputs=[scores, prev, stride, n],
            template=[("FIRST", first)],
            grid=(tiles * threads, m, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(m, tiles * 512)],
            output_dtypes=[mx.uint32],
        )[0]
        if tiles == 1:
            return prev.reshape(*scores.shape[:-1], 512)
        first = False


def selected_positions(scores, pad, length):
    return _positions(_top_blocks(scores), pad, length)


def _positions(top, pad, length):
    batch, rows, _ = top.shape
    return kernel("qsa_positions", ("top", "pad", "length"), ("tok", "valid"))(
        inputs=[top, pad, length],
        grid=(2052, batch, rows),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, rows, 2052)] * 2,
        output_dtypes=[mx.int32, mx.bool_],
    )


# Split very large score matrices along the query axis. Keep the full
# block axis and the original four FP32 reductions within each group.
_PREFILL_TILE = 256


def _large_prefill(q, data, pad, length, tile, *, submit=mx.async_eval):
    keys = _key_matrix(data, pad, length)
    rows = q.shape[2]
    top = []
    for i in range(0, rows, tile):
        stop = min(i + tile, rows)
        # The causal boundary belongs to the last query of this tile.
        # Keep the original full length when expanding and clamping IDs.
        scores = _pool_queries(q[:, :, i:stop], keys, pad, length - rows + stop)
        top.append(_top_blocks(scores))
        del scores
        if stop < rows:
            # Submit early without stalling the next layer. Waiting for each
            # tile saves memory but slows down the complete model.
            submit(top[-1])
    return _positions(mx.concatenate(top, axis=1), pad, length)


def _stage_scores(rows, blocks):
    # The complete 1,024-row prefill trials benefited above 384 MiB of
    # raw scores (four FP32 planes). Keep smaller queries on one matrix.
    return rows == 1024 and rows * blocks > 24 * 1024**2


class MetalIndexer(nn.Module):
    def __init__(self, indexer):
        super().__init__()
        self.base = indexer
        self.ordered = False
        self.fused = (
            (indexer.n_heads, indexer.head_dim) == (4, 128)
            and indexer.token_budget == 2048
            and indexer.compress_ratio == 4
            and indexer.index_qk_proj.weight.shape[0] == 640
        )

        # Upstream b1f2895 retains block keys even before any ranking is
        # needed. Share the final 128 rows of the loaded affine projection.
        projection = indexer.index_qk_proj
        self.key_proj = None
        if (
            self.fused
            and type(projection) is nn.QuantizedLinear
            and projection.mode == "affine"
            and projection.group_size == 64
            and projection.bits == 4
            and projection.weight.shape == (640, 256)
            and projection.scales.dtype == projection.biases.dtype == mx.bfloat16
            and "bias" not in projection
        ):
            self.key_proj = copy(projection)
            for name in ("weight", "scales", "biases"):
                self.key_proj[name] = projection[name][512:]

    def __call__(self, x, cache=None, positions=None):
        layer = self.base
        if positions is not None:
            return layer(x, cache, positions)
        batch, rows = x.shape[:2]
        if not self.fused or type(cache) not in (KVCache, BatchKVCache):
            return layer(x, cache)
        offset = cache.offset
        start = cache._idx if isinstance(cache, BatchKVCache) else offset
        length = start + rows
        # Bound the four FP32 prefill score planes to 512 MiB. Keep MLX's
        # chunked implementation for larger allocations and mixed batches.
        blocks = length // 4
        prefill = (
            batch == 1
            and not self.ordered
            and 8 < rows <= 1024
            and blocks >= 4096
            and blocks * rows <= 32 * 1024**2
        )
        # The matrix prefill kernel changes the FP32 dot-product order.
        limit = MATCH_LOOKUP_LIMIT if self.ordered else 8
        narrow = rows == 1 or (batch == 1 and 2 <= rows <= limit)
        pad = getattr(cache, "left_padding", None)
        if length <= 2048:
            # MLX matrix prefill can choose a different reduction at
            # 128 outputs. Only narrow a single vector or a verifier
            # using ordered single-vector arithmetic on every row.
            if (
                self.key_proj is not None
                and batch == 1
                and x.dtype == mx.bfloat16
                and (rows == 1 or (self.ordered and 2 <= rows <= MATCH_LOOKUP_LIMIT))
            ):
                layer._update_cache(self.key_proj(x), cache, pad, None)
                return None
            return layer(x, cache)
        if not (narrow or prefill):
            return layer(x, cache)
        qk = layer.index_qk_proj(x)
        raw = layer._update_cache(qk[..., 512:], cache, pad, None)
        q = layer.q_layernorm(qk[..., :512].reshape(batch, rows, 4, 128))
        q = layer.rope(q.transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
        if pad is None:
            pad = mx.zeros((batch,), mx.int32)
        if prefill and _PREFILL_TILE and _stage_scores(rows, blocks):
            return _large_prefill(q, cache.values, pad, raw.shape[1], _PREFILL_TILE)
        score = _prefill_scores if prefill else block_scores
        scores = score(q, cache.values, pad, raw.shape[1])
        return selected_positions(scores, pad, raw.shape[1])
