"""Share affine Q4 weight reads across short groups of independent vectors."""

from functools import cache

import mlx.core as mx
from mlx import nn
from mlx_lm.layers.common import SwiGLU
from mlx_lm.layers.moe import QuantizedSwitchLinear, SwitchGLU

from .kernels import kernel
from .options import MATCH_LOOKUP_LIMIT

GROUP = 4


@cache
def _striped_reductions():
    # Preserve simd_sum on GPUs whose shuffle tree hasn't been checked.
    return mx.device_info().get("device_name") in ("Apple M4", "Apple M4 Max")


def _activation_sums(x):
    """Precompute the affine offset terms once per lane on wide blocks."""
    elements = 8 if x.shape[-1] == 256 else 16
    count = x.size // elements
    return kernel("activation_sums", ("src",), "sums")(
        inputs=[x],
        template=[("E", elements)],
        grid=(count, 1, 1),
        threadgroup=(min(256, count), 1, 1),
        output_shapes=[(count,)],
        output_dtypes=[mx.float32],
    )[0]


def project(layer, x, groups=None, *, up=None):
    """Match the reduction order of the single-input Q4 path."""
    routed = groups is not None
    gated = up is not None
    n = layer.weight.shape[-2]
    shape = (1, x.shape[1], 8, n) if routed else (1, x.shape[1], n)
    # Unused inputs of the dense and down specializations are aliases.
    extra = up if gated else layer
    # Up to six positions fit best in a single dense tile. The seventh
    # and eighth rows benefit from two smaller tiles on the M4 Max.
    rows = GROUP if routed else (4 if x.shape[1] > 6 else x.shape[1])
    shared = x.shape[1] >= 16
    sums = _activation_sums(x) if shared else layer.weight
    tiles = len(groups) if routed else (x.shape[1] + rows - 1) // rows
    weights = layer.weight, layer.scales, layer.biases
    second = extra.weight, extra.scales, extra.biases
    return kernel(
        "verify_qmv",
        ("src", "w", "sc", "bi", "groups", "uw", "us", "ub", "sums"),
        "out",
    )(
        inputs=[x, *weights, groups if routed else layer.weight, *second, sums],
        template=[
            ("T", x.dtype),
            ("K", x.shape[-1]),
            ("ROWS", rows),
            ("STRIPES", _striped_reductions()),
            ("TILED", not routed and tiles > 1),
            ("PARTIAL", not routed and x.shape[1] % rows != 0),
            ("PRECOMPUTE", shared),
            ("ROUTED", routed),
            ("GATED", gated),
            ("STRIDE", 8 if routed and x.ndim == 3 else 1),
        ],
        grid=((32 if gated else 16) * n, tiles, 1),
        threadgroup=(64 if routed and x.shape[1] >= 64 else 128, 1, 1),
        output_shapes=[shape],
        output_dtypes=[x.dtype],
    )[0]


def peer_groups(indices):
    return kernel("peer_groups", ("idx",), "groups")(
        inputs=[indices],
        template=[("ROWS", GROUP)],
        grid=(indices.size, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(indices.size, GROUP + 2)],
        output_dtypes=[mx.uint32],
    )[0]


def compact_groups(indices):
    """Pack up to 1,024 routes to 256 experts in one threadgroup."""
    n = indices.size
    if not 512 <= n <= 1024 or indices.shape != (1, n // 8, 8):
        raise ValueError("expected eight routes on each of 64 to 128 rows")
    threads = (n + 31) // 32 * 32
    # Each nonempty expert gets one group. Each additional group
    # requires at least GROUP more routes to the same expert.
    capacity = 256 + (n - 256) // GROUP
    return kernel("compact_groups", ("idx",), "groups")(
        inputs=[indices],
        template=[("ROWS", GROUP)],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(capacity, GROUP + 2)],
        output_dtypes=[mx.uint32],
    )[0]


def expert_tiles(indices, experts, rows):
    """Use one sorted route order for the three large projections."""
    flattened = indices.flatten()
    order = mx.argsort(flattened)
    tiles = kernel("expert_tiles", ("idx",), "tiles")(
        inputs=[flattened[order]],
        template=[("B", rows)],
        grid=(experts, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(experts + indices.size // rows, 3)],
        output_dtypes=[mx.uint32],
    )[0]
    return order, tiles


def grouped(layer, x, indices):
    """Score sorted expert tiles without expanding and copying the input."""
    rows = 8 if x.shape[1] <= 384 else 16
    order, tiles = expert_tiles(indices, layer.gate_proj.weight.shape[0], rows)

    def run(linear, src, up=None):
        gated = up is not None
        extra = up if gated else linear
        n = linear.weight.shape[1]
        return kernel(
            "expert_qmm",
            ("src", "w", "sc", "bi", "uw", "us", "ub", "tiles", "order"),
            "out",
        )(
            inputs=[
                src,
                linear.weight,
                linear.scales,
                linear.biases,
                extra.weight,
                extra.scales,
                extra.biases,
                tiles,
                order,
            ],
            template=[
                ("T", x.dtype),
                ("B", rows),
                ("K", src.shape[-1]),
                ("N", n),
                ("GATED", gated),
            ],
            grid=((4 if gated else 2) * n, len(tiles), 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(*indices.shape, n)],
            output_dtypes=[x.dtype],
        )[0]

    hidden = run(layer.gate_proj, x, up=layer.up_proj)
    return run(layer.down_proj, hidden)


class MetalSwitch(nn.Module):
    """Reuse one routing map for two input projections and the output."""

    def __init__(self, layer):
        super().__init__()
        self.base = layer
        self.ordered = False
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
        limit = MATCH_LOOKUP_LIMIT if self.ordered else 8
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and (
                3 <= x.shape[1] <= limit
                or (not self.ordered and 128 <= x.shape[1] <= 1024)
            )
            and x.shape[2] == 2048
            and x.dtype == mx.bfloat16
            and indices.shape == (1, x.shape[1], 8)
            and indices.dtype == mx.uint32
            and not self.training
        ):
            return layer(x, indices)
        if not self.ordered and x.shape[1] >= 128:
            # Sorted MLX gather_qmm uses matrix products once at least
            # four routes per expert are present on average (8 * 128 / 256).
            return grouped(layer, x, indices)
        groups = (
            compact_groups(indices) if 64 <= x.shape[1] <= 128 else peer_groups(indices)
        )
        hidden = project(layer.gate_proj, x, groups, up=layer.up_proj)
        return project(layer.down_proj, hidden, groups)
