"""Gated DeltaNet for Qwen4, with optional replay of a verified prefix."""

from dataclasses import dataclass

import mlx.core as mx
from mlx import nn
from mlx_lm.kernels.gated_delta import gated_delta_kernel
from mlx_lm.layers.recurrent import compute_g, normalize_qk

from .kernels import kernel


def delta_conv(seq, weights):
    batch, n = seq.shape[0], seq.shape[1] - 3
    return kernel("delta_conv", ("seq", "weights"), ("q", "k", "v"))(
        inputs=[seq, weights],
        template=[("T", seq.dtype)],
        grid=(2048, n, batch),
        threadgroup=(64, 1, 1),
        output_shapes=[(batch, n, heads, 128) for heads in (16, 16, 32)],
        output_dtypes=[seq.dtype] * 3,
    )


def delta_gate(x, z, weights):
    return kernel("delta_gate", ("x", "z", "w"), "out")(
        inputs=[x, z, weights],
        template=[("T", x.dtype)],
        grid=(1024, x.shape[0] * x.shape[1], 1),
        threadgroup=(64, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


def _fold_state(k, v, g, beta, initial, count):
    """Advance the FP32 state without producing outputs from a rejected block."""
    return kernel("delta_fold", ("k", "v", "g", "beta", "before", "count"), "after")(
        inputs=[k, v, g, beta, initial, count],
        template=[("LANES", 8)],
        grid=(4096 * 8, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[initial.shape],
        output_dtypes=[initial.dtype],
    )[0]


@dataclass
class _DeltaStep:
    cache: object
    inputs: mx.array
    initial: mx.array
    q: mx.array | None
    k: mx.array
    v: mx.array
    g: mx.array
    beta: mx.array

    def truncate(self, count):
        window = self.cache[0].shape[1]
        self.cache[0] = mx.contiguous(self.inputs[:, count : count + window])

        if self.q is None:
            self.cache[1] = _fold_state(
                self.k, self.v, self.g, self.beta, self.initial, count
            )
            return
        _, self.cache[1] = gated_delta_kernel(
            self.q[:, :count],
            self.k[:, :count],
            self.v[:, :count],
            self.g[:, :count],
            self.beta[:, :count],
            self.initial,
        )


class MetalDelta(nn.Module):
    """Share the narrow decode path between ordinary and speculative steps."""

    def __init__(self, layer, steps=None):
        super().__init__()
        if isinstance(layer, MetalDelta):
            layer = layer.base
        self.base = layer
        self._steps = steps
        self.fused = (
            (layer.n_k, layer.n_v, layer.dk, layer.dv) == (16, 32, 128, 128)
            and layer.conv1d.weight.shape == (8192, 4, 1)
            and layer.conv1d.weight.dtype == mx.bfloat16
            and layer.norm.weight.dtype == mx.bfloat16
            and layer.norm.eps == 1e-6
            and layer.norm.activation == "sigmoid"
            and mx.device_info()["device_name"] == "Apple M4 Max"
        )

    def __call__(self, x, mask=None, cache=None):
        layer = self.base
        batch, length = x.shape[:2]
        ready = (
            mask is None
            and cache is not None
            and cache[0] is not None
            and cache[1] is not None
            and (
                batch == 1
                or (length == 1 and self._steps is None and cache.lengths is None)
            )
        )
        fused = (
            ready
            and self.fused
            and 1 <= batch * length <= 1024
            and x.dtype == mx.bfloat16
        )
        if self._steps is None and not fused:
            return layer(x, mask, cache)
        if not ready:
            # Recording the first prefill chunk has no earlier recurrent state.
            # Match the stock layer's zero history and keep fused=False here
            # so the cold request still uses the normal convolution and gate.
            empty = (
                self._steps is not None
                and mask is None
                and batch == 1
                and cache is not None
                and cache.lengths is None
                and cache[0] is None
                and cache[1] is None
            )
            if not empty:
                raise ValueError("verification requires one unpadded row")
            cache[0] = mx.zeros(
                (1, layer.conv_kernel_size - 1, layer.conv_dim), dtype=x.dtype
            )
            cache[1] = mx.zeros((1, layer.n_v, layer.dv, layer.dk), dtype=mx.float32)

        seq = mx.concatenate([cache[0], layer.in_proj_qkv(x)], axis=1)
        cache[0] = mx.contiguous(seq[:, length:])
        if fused:
            q, k, v = delta_conv(seq, layer.conv1d.weight)
        else:
            q, k, v = mx.split(
                nn.silu(layer.conv1d(seq)), [layer.key_dim, 2 * layer.key_dim], axis=-1
            )
            q, k = normalize_qk(
                q.reshape(batch, length, layer.n_k, layer.dk),
                k.reshape(batch, length, layer.n_k, layer.dk),
                inv_scale=layer.dk**-0.5,
                eps=1e-6,
            )
            v = v.reshape(batch, length, layer.n_v, layer.dv)
        g = compute_g(layer.A_log, layer.in_proj_a(x), layer.dt_bias)
        beta = mx.sigmoid(layer.in_proj_b(x))
        if self._steps is not None:
            # With a single chain, upstream's accepted path is just a prefix.
            # Only the generic replay needs to hold the queries for readout.
            fold = fused and g.ndim == 3 and cache[1].dtype == mx.float32
            self._steps.append(
                _DeltaStep(cache, seq, cache[1], None if fold else q, k, v, g, beta)
            )
        out, cache[1] = gated_delta_kernel(q, k, v, g, beta, cache[1])
        cache.advance(length)
        z = layer.in_proj_z(x).reshape(batch, length, layer.n_v, layer.dv)
        result = (
            delta_gate(out, z, layer.norm.weight) if fused else layer.norm(out, gate=z)
        )
        return layer.out_proj(result.reshape(batch, length, -1))
