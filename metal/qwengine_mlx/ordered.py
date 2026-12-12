"""Use single-input reductions on an independent view of a Qwen4 block."""

from copy import copy

import mlx.core as mx
from mlx import nn

from .kernels import kernel


def qmv(layer, x):
    n = layer.weight.shape[0]
    return kernel("verify_qmv", ("src", "w", "sc", "bi"), "out")(
        inputs=[x, layer.weight, layer.scales, layer.biases],
        template=[("T", x.dtype), ("K", x.shape[-1]), ("ROWS", x.shape[1])],
        grid=(16 * n, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, x.shape[1], n)],
        output_dtypes=[x.dtype],
    )[0]


class OrderedLinear(nn.Module):
    """Match one vector's reduction even when scoring several vectors."""

    def __init__(self, layer):
        super().__init__()
        self.base = layer
        self.quantized = isinstance(layer, nn.QuantizedLinear)
        self.fused = (
            self.quantized
            and layer.bits == 4
            and layer.group_size == 64
            and layer.mode == "affine"
            and "bias" not in layer
            and layer.weight.shape[0] % 2 == 0
            and layer.scales.dtype == mx.bfloat16
            and layer.weight.shape[1] * 8 in (256, 512, 2048, 4096, 8192)
        )

    @property
    def weight(self):
        return self.base.weight

    def __call__(self, x):
        layer = self.base
        if x.ndim != 3 or x.shape[0] != 1 or not 2 <= x.shape[1] <= 8:
            return layer(x)
        if self.fused and x.dtype == mx.bfloat16:
            return qmv(layer, x)
        n = x.shape[1]
        inputs = x.reshape(n, 1, -1)
        if self.quantized:
            # A singleton weight batch selects one vector per matrix even
            # for projections with an odd number of channels (shared gate).
            y = mx.quantized_matmul(
                inputs,
                layer.weight[None],
                layer.scales[None],
                layer.biases[None],
                group_size=layer.group_size,
                bits=layer.bits,
            )
        elif layer.weight.shape[0] == 256:
            y = mx.gather_mm(
                inputs, layer.weight.T[None], rhs_indices=mx.zeros((n,), mx.uint32)
            )
        else:
            # Smaller routers use a different kernel in gather_mm.
            return mx.concatenate([layer(x[:, i : i + 1]) for i in range(n)], axis=1)
        y = y.reshape(1, n, -1)
        return y + layer.bias if "bias" in layer else y


def ordered(module):
    """Clone only paths leading to a projection. The parameter arrays stay shared.

    The pinned Qwen4 layer stores its projections as named children. The
    routed experts already use independent vector products up to width 8.
    """
    if type(module) is nn.QuantizedLinear and module.mode == "affine":
        return OrderedLinear(module)
    if type(module) is nn.Linear and module.weight.shape[1] == 2048:
        return OrderedLinear(module)
    view = module
    for name, child in module.items():
        if isinstance(child, nn.Module):
            replacement = ordered(child)
            if replacement is not child:
                if view is module:
                    view = copy(module)
                view[name] = replacement
    return view
