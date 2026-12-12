"""Share affine Q4 weight reads across short groups of independent vectors."""

import mlx.core as mx
from mlx import nn
from mlx_lm.layers.common import SwiGLU
from mlx_lm.layers.moe import QuantizedSwitchLinear, SwitchGLU

from .kernels import kernel

GROUP = 4


def project(layer, x, groups=None, *, up=None):
    """Match the reduction order of the single-input Q4 path."""
    routed = groups is not None
    gated = up is not None
    n = layer.weight.shape[-2]
    shape = (1, x.shape[1], 8, n) if routed else (1, x.shape[1], n)
    # Unused inputs of the dense and down specializations are aliases.
    extra = up if gated else layer
    weights = layer.weight, layer.scales, layer.biases
    second = extra.weight, extra.scales, extra.biases
    return kernel(
        "verify_qmv", ("src", "w", "sc", "bi", "groups", "uw", "us", "ub"), "out"
    )(
        inputs=[x, *weights, groups if routed else layer.weight, *second],
        template=[
            ("T", x.dtype),
            ("K", x.shape[-1]),
            ("ROWS", GROUP if routed else x.shape[1]),
            ("ROUTED", routed),
            ("GATED", gated),
            ("STRIDE", 8 if routed and x.ndim == 3 else 1),
        ],
        grid=((32 if gated else 16) * n, len(groups) if routed else 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[shape],
        output_dtypes=[x.dtype],
    )[0]


def peer_groups(indices):
    return kernel("peer_groups", ("idx",), "groups")(
        inputs=[indices],
        template=[("COUNT", indices.size), ("ROWS", GROUP)],
        grid=(indices.size, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(indices.size, GROUP + 2)],
        output_dtypes=[mx.uint32],
    )[0]


class MetalSwitch(nn.Module):
    """Reuse one routing map for two input projections and the output."""

    def __init__(self, layer):
        super().__init__()
        self.base = layer
        self.train(layer.training)

    @staticmethod
    def supports(layer):
        if type(layer) is not SwitchGLU or type(layer.activation) is not SwiGLU:
            return False
        for linear, k, n in (
            (layer.up_proj, 2048, 512),
            (layer.gate_proj, 2048, 512),
            (layer.down_proj, 512, 2048),
        ):
            if not (
                type(linear) is QuantizedSwitchLinear
                and linear.bits == 4
                and linear.group_size == 64
                and linear.mode == "affine"
                and linear.global_scale is None
                and "bias" not in linear
                and linear.weight.shape == (256, n, k // 8)
                and linear.scales.dtype == linear.biases.dtype == mx.bfloat16
            ):
                return False
        return True

    def __call__(self, x, indices):
        layer = self.base
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and 3 <= x.shape[1] <= 8
            and x.shape[2] == 2048
            and x.dtype == mx.bfloat16
            and indices.shape == (1, x.shape[1], 8)
            and indices.dtype == mx.uint32
            and not self.training
        ):
            return layer(x, indices)
        groups = peer_groups(indices)
        hidden = project(layer.gate_proj, x, groups, up=layer.up_proj)
        return project(layer.down_proj, hidden, groups)
