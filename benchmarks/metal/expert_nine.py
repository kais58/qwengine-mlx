"""Test shared activation sums and a ninth output in the ordered Q4 projection.

For the short, fixed-width benchmark only, the last tiles of a routed
dispatch run the shared expert for each token in addition to the eight
routed choices. The weight buffers themselves stay separate.
"""

from functools import lru_cache
from importlib.resources import files

import mlx.core as mx

from qwengine_mlx import qmv
from qwengine_mlx.backend import combine_experts, select_experts
from qwengine_mlx.ordered import OrderedLinear


class Prepared:
    """A single-entry cache for one synchronous forward on immutable inputs."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = self.hits = 0
        self.clear()

    def clear(self):
        self.last = self.sums = None

    def __call__(self, x):
        self.calls += 1
        if x is self.last:
            self.hits += 1
        else:
            self.sums = self.fn(x)
            self.last = x
        return self.sums


@lru_cache(None)
def joined():
    source = files("qwengine_mlx").joinpath("verify_qmv.metal").read_text()

    def sub(text, old, new):
        if text.count(old) != 1:
            raise ValueError("unrecognized verify_qmv kernel")
        return text.replace(old, new)

    source = sub(
        source,
        "if constexpr (ROUTED) {",
        """const uint tile = thread_position_in_grid.y;
const bool common = tile >= groups_shape[0];
const uint first_private = uint(width) * 8;
const uint begin = common ? (tile - groups_shape[0]) * ROWS : 0;
if (common) {
    count = min(uint(ROWS), uint(width) - begin);
    for (uint t=0;t<ROWS;++t) source[t]=first_private + begin + t;
} else if constexpr (ROUTED) {""",
    )
    for name, a, b in (("w", "uw", "w"), ("sc", "us", "sc"), ("bi", "ub", "bi")):
        source = sub(
            source,
            f"(up ? {a} : {b})",
            f"(common ? (up ? dense_{a} : dense_{b}) : (up ? {a} : {b}))",
        )
    source = sub(
        source,
        "uint row = source[t] / STRIDE;",
        "uint row = common && GATED ? source[t] - first_private : source[t] / STRIDE;",
    )
    source = sub(
        source,
        "address = groups[thread_position_in_grid.y",
        "address = common ? first_private + begin + row : groups[thread_position_in_grid.y",
    )
    return mx.fast.metal_kernel(
        name="qwengine_ninth",
        input_names=[
            "src",
            "w",
            "sc",
            "bi",
            "groups",
            "uw",
            "us",
            "ub",
            "sums",
            "dense_w",
            "dense_sc",
            "dense_bi",
            "dense_uw",
            "dense_us",
            "dense_ub",
            "width",
        ],
        output_names=["out"],
        source=source,
    )


def fields(layer):
    return (layer.weight, layer.scales, layer.biases)


def project(x, groups, width, routed, dense, up=None, dense_up=None):
    gated = up is not None
    if not (
        1 <= width <= 128
        and groups.ndim == 2
        and groups.shape[1] == 6
        and groups.dtype == mx.uint32
        and x.dtype == mx.bfloat16
        and x.shape == ((1, width, 2048) if gated else (1, width * 9, 512))
        and gated == (dense_up is not None)
    ):
        raise ValueError("wrong input, width or experts")
    if not gated:
        up, dense_up = routed, dense
    n = routed.weight.shape[-2]
    precompute = width >= 16
    sums = qmv._activation_sums(x) if precompute else routed.weight
    return joined()(
        inputs=[
            x,
            *fields(routed),
            groups,
            *fields(up),
            sums,
            *fields(dense),
            *fields(dense_up),
            width,
        ],
        template=[
            ("T", x.dtype),
            ("K", x.shape[-1]),
            ("ROWS", 4),
            ("STRIPES", qmv._striped_reductions()),
            ("TILED", False),
            ("PARTIAL", False),
            ("PRECOMPUTE", precompute),
            ("ROUTED", True),
            ("GATED", gated),
            ("STRIDE", 8 if gated else 1),
        ],
        grid=((32 if gated else 16) * n, len(groups) + (width + 3) // 4, 1),
        threadgroup=(64 if width >= 64 else 128, 1, 1),
        output_shapes=[(1, width * 9, n)],
        output_dtypes=[x.dtype],
    )[0]


def both(x, ids, routed, dense):
    width = x.shape[1]
    groups = qmv.compact_groups(ids) if width >= 64 else qmv.peer_groups(ids)
    hidden = project(
        x,
        groups,
        width,
        routed.gate_proj,
        dense.gate_proj,
        routed.up_proj,
        dense.up_proj,
    )
    values = project(hidden, groups, width, routed.down_proj, dense.down_proj)
    return values[:, : 8 * width].reshape(1, width, 8, 2048), values[:, 8 * width :]


def layer_view(block):
    from types import SimpleNamespace

    if (
        block.training
        or not block.switch_mlp.ordered
        or block.top_k != 8
        or block.gate.weight.shape != (256, 2048)
        or not qmv.MetalSwitch.supports(block.switch_mlp.base)
    ):
        raise ValueError("expected ordered Qwen4 expert block")
    fields = {}
    for field, n, size in (
        ("up_proj", 512, 2048),
        ("gate_proj", 512, 2048),
        ("down_proj", 2048, 512),
    ):
        item = getattr(block.shared_expert, field)
        if (
            type(item) is not OrderedLinear
            or not item.fused
            or item.weight.shape != (n, size // 8)
        ):
            raise ValueError("expected ordered Q4 shared expert")
        fields[field] = item.base
    dense = SimpleNamespace(**fields)

    def apply(x):
        logits = block.gate(x.astype(mx.float32))
        idx, values = select_experts(logits)
        weights = mx.softmax(values, axis=-1)
        routed, shared = both(x, idx, block.switch_mlp.base, dense)
        return combine_experts(routed, weights, shared, block.shared_expert_gate(x))

    return apply
