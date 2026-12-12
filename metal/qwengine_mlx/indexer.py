"""Score Qwen4 sparse-attention blocks directly in each sequence's cache."""

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import BatchKVCache, KVCache

from .kernels import kernel


def block_scores(q, data, pad, length):
    n = length // 4
    batch = q.shape[0]
    return kernel("qsa_scores", ("q", "data", "pad", "length", "capacity"), "out")(
        inputs=[q, data, pad, length, data.shape[2]],
        template=[("T", data.dtype)],
        grid=(n, batch, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, 1, n)],
        output_dtypes=[mx.float32],
    )[0]


def selected_positions(scores, pad, length):
    top = mx.argpartition(scores, 511, axis=-1)[..., :512]
    batch = scores.shape[0]
    return kernel("qsa_positions", ("top", "pad", "length"), ("tok", "valid"))(
        inputs=[top, pad, length],
        grid=(2052, batch, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, 1, 2052)] * 2,
        output_dtypes=[mx.int32, mx.bool_],
    )


class MetalIndexer(nn.Module):
    def __init__(self, indexer):
        super().__init__()
        self.base = indexer
        self.fused = (
            (indexer.n_heads, indexer.head_dim) == (4, 128)
            and indexer.token_budget == 2048
            and indexer.compress_ratio == 4
            and indexer.index_qk_proj.weight.shape[0] == 640
        )

    def __call__(self, x, cache=None):
        layer = self.base
        if (
            not self.fused
            or x.shape[1] != 1
            or type(cache) not in (KVCache, BatchKVCache)
            or (cache._idx if isinstance(cache, BatchKVCache) else cache.offset) < 2048
        ):
            return layer(x, cache)
        offset = cache.offset
        pad = getattr(cache, "left_padding", None)
        qk = layer.index_qk_proj(x)
        raw = layer._update_cache(qk[..., 512:], cache, pad)
        batch = x.shape[0]
        q = layer.q_layernorm(qk[..., :512].reshape(batch, 1, 4, 128))
        q = layer.rope(q.transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
        if pad is None:
            pad = mx.zeros((batch,), mx.int32)
        scores = block_scores(q, cache.values, pad, raw.shape[1])
        return selected_positions(scores, pad, raw.shape[1])
