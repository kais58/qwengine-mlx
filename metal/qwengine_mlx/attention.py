"""Use fixed key partitions for M4 Max decode and short verification blocks."""

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import BatchKVCache, KVCache

from .kernels import kernel


def indexed_attention(q, k, v, tok, valid):
    """Read 512 selected four-token blocks and the partial block in place."""
    # Flatten batch and heads, leaving each sequence's time axis intact.
    # As in upstream 1aa5bbd, other sequences never change a reduction.
    batch, heads, rows, _ = q.shape
    flat_heads = batch * heads
    parts, weights = kernel(
        "qsa_partial", ("q", "k", "v", "idx", "valid", "length"), ("parts", "weights")
    )(
        inputs=[q, k, v, tok, valid, k.shape[2]],
        # A SIMD group handles two adjacent heads sharing one KV head.
        grid=(32 * (flat_heads // 2), 128, rows),
        threadgroup=(64, 1, 1),
        template=[("T", q.dtype), ("SPLITS", 128)],
        output_shapes=[(flat_heads, rows, 128, 256), (flat_heads, rows, 128, 2)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return kernel("qsa_reduce", ("parts", "weights"), "out")(
        inputs=[parts, weights],
        grid=(32 * 32, flat_heads, rows),
        threadgroup=(128, 1, 1),
        template=[("T", q.dtype), ("SPLITS", 128), ("V", 8)],
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


def _dense(q, k, v, start, width):
    # Above 4 rows MLX changes reductions for 16 query and 2 key heads.
    # On M4 Max, 1024 visible keys also changes from one pass to two, and
    # 1025 changes the number of partials from 64 to 128.
    parts = []
    i = 0
    while i < width:
        end = min(i + 4, width)
        if start + i < 1023:
            end = min(end, 1023 - start)
        elif start + i == 1023:
            end = i + 1
        parts.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, i:end],
                k[:, :, : start + end],
                v[:, :, : start + end],
                scale=1 / 16,
                mask="causal" if end - i > 1 else None,
            )
        )
        i = end
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)


def attend(q, k, v, start, selection):
    # A block straddling the sparse threshold must attend to its early
    # positions in sequence order, before switching to score order.
    width = q.shape[2]
    cut = min(max(0, 2048 - start), width)
    if not cut:
        return indexed_attention(q, k, v, *selection)
    left = _dense(q, k, v, start, cut)
    if cut == width:
        return left
    tok, valid = selection
    right = indexed_attention(q[:, :, cut:], k, v, tok[:, cut:], valid[:, cut:])
    return mx.concatenate([left, right], axis=2)


class MetalAttention(nn.Module):
    """Keep general masks and multi-user prefill on the original path."""

    def __init__(self, layer, *, verify_limit=1):
        super().__init__()
        self.base = layer
        self.verify_limit = verify_limit

    @staticmethod
    def supports(layer):
        return (
            (layer.n_heads, layer.n_kv_heads, layer.head_dim) == (16, 2, 256)
            and layer.sparse_attention
            and layer.indexer.fused
            and mx.device_info()["device_name"] == "Apple M4 Max"
            and mx.config.get("MLX_SDPA_BLOCKS", 0) in (0, 128)
        )

    def _image_block(self, x, mask, cache, positions):
        """Text after the last image, entirely before sparse attention."""
        batch, width, _ = x.shape
        return (
            positions.offset is not None
            and batch == 1
            and 2 <= width <= self.verify_limit
            and x.dtype == mx.bfloat16
            and cache is not None
            and type(cache[0]) is KVCache
            and cache[0].offset + width <= 2048
            and isinstance(mask, str)
            and mask == "causal"
            and not self.base.training
        )

    def _verify_image(self, x, cache, positions):
        """Match single-token reductions, rotating by the visual position."""
        layer = self.base
        _, width, _ = x.shape
        state = cache[0]
        start = state.offset
        q, gate = mx.split(layer.q_proj(x).reshape(1, width, 16, -1), 2, axis=-1)
        k = layer.k_proj(x).reshape(1, width, 2, 256)
        v = layer.v_proj(x).reshape(1, width, 2, 256).transpose(0, 2, 1, 3)
        offset = positions.offset
        q = layer.rope(layer.q_norm(q).transpose(0, 2, 1, 3), offset=offset)
        k = layer.rope(layer.k_norm(k).transpose(0, 2, 1, 3), offset=offset)
        k, v = state.update_and_fetch(k, v)
        layer.indexer(x, cache[1], positions)
        state.keys = mx.depends(state.keys, (cache[1].keys, cache[1].values))
        h = _dense(q, k, v, start, width)
        h = h.transpose(0, 2, 1, 3).reshape(1, width, 4096)
        return layer.o_proj(h * mx.sigmoid(gate.reshape(1, width, 4096)))

    def __call__(self, x, mask=None, cache=None, positions=None):
        layer = self.base
        if positions is not None:
            if self._image_block(x, mask, cache, positions):
                return self._verify_image(x, cache, positions)
            return layer(x, mask, cache, positions)
        batch, width, _ = x.shape
        if not (
            # Each query uses just over a MiB of partials. Bound scratch.
            1 <= batch <= 32
            and x.dtype == mx.bfloat16
            and (width == 1 or (batch == 1 and 2 <= width <= self.verify_limit))
            and cache is not None
            and type(cache[0]) in (KVCache, BatchKVCache)
            and not layer.training
        ):
            return layer(x, mask, cache)
        state = cache[0]
        start = state._idx if isinstance(state, BatchKVCache) else state.offset
        if start < 2048 and (
            width == 1
            or type(state) is not KVCache
            or not isinstance(mask, str)
            or mask != "causal"
        ):
            return layer(x, mask, cache)
        q, gate = mx.split(layer.q_proj(x).reshape(batch, width, 16, -1), 2, axis=-1)
        k = layer.k_proj(x).reshape(batch, width, 2, 256)
        v = layer.v_proj(x).reshape(batch, width, 2, 256)
        q = layer.rope(layer.q_norm(q).transpose(0, 2, 1, 3), offset=state.offset)
        k = layer.rope(layer.k_norm(k).transpose(0, 2, 1, 3), offset=state.offset)
        state.update_and_fetch(k, v.transpose(0, 2, 1, 3))
        selection = layer.indexer(x, cache[1])
        if selection is None:
            state.keys = mx.depends(state.keys, (cache[1].keys, cache[1].values))
        h = attend(q, state.keys, state.values, start, selection)
        h = h.transpose(0, 2, 1, 3).reshape(batch, width, 4096)
        return layer.o_proj(h * mx.sigmoid(gate.reshape(batch, width, 4096)))
