"""Share one immutable Qwen4 prefix across a fixed, equal-length decode batch.

Experimental M4 Max path for an already materialized prefix. Every call adds
one token per row. No cache admission, row removal, padding or rollback.
"""

from copy import copy
from functools import lru_cache
from importlib.resources import files

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList, KVCache
from qwengine_mlx.attention import MetalAttention
from qwengine_mlx.indexer import selected_positions
from qwengine_mlx.kernels import kernel

# Reuse four rows in each private suffix so the first indexer window sees
# its three preceding keys. New keys get their original rotary positions.
OVERLAP = 4


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("expected the original reduction")
    return text.replace(before, after)


@lru_cache(None)
def segmented(name):
    """Change addressing only, retaining the worker's reduction order."""
    source = files("qwengine_mlx").joinpath(name + ".metal").read_text()
    if name == "qsa_scores":
        inputs = ("q", "data", "pad", "length", "capacity", "prefix", "split_at")
        outputs = ["out"]
        source = replace_once(
            source,
            "data + (size_t(seq) * capacity + end) * 128;",
            """end < split_at ? prefix + end * 128 :
    data + (size_t(seq) * capacity + end - split_at) * 128;""",
        )
    elif name == "qsa_partial":
        inputs = (
            "q",
            "k",
            "v",
            "idx",
            "valid",
            "length",
            "pk",
            "pv",
            "original",
            "split_at",
        )
        outputs = ["parts", "weights"]
        source = replace_once(
            source,
            "uint p = base + uint(idx[at]) * 256;",
            """const int pos = idx[at];
        const bool shared = pos < split_at;
        const uint p = shared ?
            ((head % 16) / 8 * original + pos) * 256 + col :
            base + uint(pos - split_at) * 256;""",
        )
        for field in ("k", "v"):
            source = replace_once(
                source,
                f"= {field}[p + j];",
                f"= shared ? p{field}[p + j] : {field}[p + j];",
            )
    else:
        raise ValueError("unknown operation")
    return mx.fast.metal_kernel(
        name="qw_shared_" + name,
        input_names=list(inputs),
        output_names=outputs,
        source=source,
    )


def score(q, state):
    base = state.shared
    split = base.offset - OVERLAP
    length = split + state._idx
    n = length // 4
    batch = q.shape[0]
    return segmented("qsa_scores")(
        inputs=[
            q,
            state.values,
            state.left_padding,
            length,
            state.values.shape[2],
            base.values,
            split,
        ],
        template=[("T", state.values.dtype)],
        grid=(n, batch, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, 1, n)],
        output_dtypes=[mx.float32],
    )[0]


def read(q, state, tokens, valid):
    base = state.shared
    split = base.offset - OVERLAP
    flat = q.shape[0] * 16
    parts, weights = segmented("qsa_partial")(
        inputs=[
            q,
            state.keys,
            state.values,
            tokens,
            valid,
            state.keys.shape[2],
            base.keys,
            base.values,
            base.keys.shape[2],
            split,
        ],
        template=[("T", q.dtype), ("SPLITS", 128)],
        grid=(32 * (flat // 2), 128, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(flat, 1, 128, 256), (flat, 1, 128, 2)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return kernel("qsa_reduce", ("parts", "weights"), "out")(
        inputs=[parts, weights],
        grid=(32 * 32, flat, 1),
        threadgroup=(128, 1, 1),
        template=[("T", q.dtype), ("SPLITS", 128), ("V", 8)],
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


def suffix(prefix, rows):
    if (
        type(prefix) is not KVCache
        or not 2048 <= prefix.offset < 131072
        or not 2 <= rows <= 32
    ):
        raise ValueError("expected one long, unpadded prefix and 2 to 32 rows")
    if (
        prefix.keys.shape != prefix.values.shape
        or prefix.keys.shape[0] != 1
        or (prefix.keys.shape[1], prefix.keys.shape[3]) not in ((2, 256), (1, 128))
        or prefix.offset > prefix.keys.shape[2]
        or prefix.keys.dtype != mx.bfloat16
        or prefix.values.dtype != mx.bfloat16
    ):
        raise ValueError("unexpected KV axes, length or element type")
    end = prefix.offset

    def repeat(t):
        return mx.broadcast_to(
            t[..., end - OVERLAP : end, :], (rows, t.shape[1], OVERLAP, t.shape[3])
        )

    result = BatchKVCache([0] * rows)
    result.update_and_fetch(repeat(prefix.keys), repeat(prefix.values))
    result.offset += end - OVERLAP
    result.shared = prefix
    return result


def fork(prefix, rows):
    """Duplicate only the recurrent and convolutional states and the overlap."""
    out = []
    for item in prefix:
        if type(item) is CacheList and len(item.caches) == 2:
            out.append(CacheList(*(suffix(k, rows) for k in item.caches)))
        elif type(item) is ArraysCache:
            out.append(item.merge([item] * rows))
        else:
            raise TypeError("expected Qwen4 attention or recurrent state")
    return out


def selection(layer, x, state):
    batch = x.shape[0]
    split = state.shared.offset - OVERLAP
    qk = layer.index_qk_proj(x)
    offset = state.offset
    layer._update_cache(qk[..., 512:], state, state.left_padding - split, None)
    q = layer.q_layernorm(qk[..., :512].reshape(batch, 1, 4, 128))
    q = layer.rope(q.transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
    return selected_positions(score(q, state), state.left_padding, split + state._idx)


class SegmentedAttention(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base = layer

    def __call__(self, x, mask=None, cache=None, positions=None):
        if positions is not None:
            raise ValueError("Shared-prefix decoding requires a text-only prompt")
        b, w, _ = x.shape
        if w != 1 or not 2 <= b <= 32 or x.dtype != mx.bfloat16:
            raise ValueError("decode only")
        state, index = cache.caches
        if not (
            state.keys.shape[:2] == (b, 2)
            and state.keys.shape[-1] == 256
            and index.keys.shape[:2] == (b, 1)
            and index.keys.shape[-1] == 128
            and OVERLAP <= state._idx <= state.keys.shape[2]
            and index._idx <= index.keys.shape[2]
        ):
            raise ValueError("mismatched cache and input")
        if (
            state._idx != index._idx
            or state.shared.offset != index.shared.offset
            or state.shared.offset + state._idx - OVERLAP >= 131072
        ):
            raise ValueError("bad prefix cursor")
        layer = self.base
        q, gate = mx.split(layer.q_proj(x).reshape(b, 1, 16, -1), 2, axis=-1)
        k = layer.k_proj(x).reshape(b, 1, 2, 256)
        v = layer.v_proj(x).reshape(b, 1, 2, 256)
        q = layer.rope(layer.q_norm(q).transpose(0, 2, 1, 3), offset=state.offset)
        k = layer.rope(layer.k_norm(k).transpose(0, 2, 1, 3), offset=state.offset)
        state.update_and_fetch(k, v.transpose(0, 2, 1, 3))
        positions, valid = selection(layer.indexer.base, x, index)
        h = read(q, state, positions, valid)
        return layer.o_proj(
            h.reshape(b, 1, 4096) * mx.sigmoid(gate.reshape(b, 1, 4096))
        )


def decoder(model):
    """A read-only model view. Use the original model for prefill."""
    view = copy(model)
    body = view.model = copy(model.model)
    layers = []
    full = 0
    for old in model.layers:
        layer = copy(old)
        if old.layer_type == "full_attention":
            if type(old.self_attn) is not MetalAttention or old.self_attn.base.training:
                raise ValueError("requires the M4 Max inference path")
            layer.self_attn = SegmentedAttention(old.self_attn.base)
            full += 1
        layers.append(layer)
    if full != 10 or len(layers) != 40:
        raise ValueError("expected Qwen4-35B-A3B")
    body.layers = layers
    return view
