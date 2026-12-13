"""Use single-input reductions on an independent view of a Qwen4 block."""

from copy import copy

import mlx.core as mx
from mlx import nn

from .indexer import MetalIndexer
from .options import MATCH_LOOKUP_LIMIT
from .qmv import MetalSwitch, project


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
        if x.ndim != 3 or x.shape[0] != 1 or not 2 <= x.shape[1] <= MATCH_LOOKUP_LIMIT:
            return layer(x)
        if self.fused and x.dtype == mx.bfloat16:
            return project(layer, x)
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
    indexer and routed experts need single-input kernels on longer runs too.
    """
    if type(module) is nn.QuantizedLinear and module.mode == "affine":
        return OrderedLinear(module)
    if type(module) is nn.Linear and module.weight.shape[1] == 2048:
        return OrderedLinear(module)
    view = module
    if isinstance(module, (MetalSwitch, MetalIndexer)):
        view = copy(module)
        view.ordered = True
        if isinstance(module, MetalSwitch):
            return view  # Its expert weights are already in the right format.
    for name, child in module.items():
        if isinstance(child, nn.Module):
            replacement = ordered(child)
            if replacement is not child:
                if view is module:
                    view = copy(module)
                view[name] = replacement
    return view
