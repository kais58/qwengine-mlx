"""Check single-input reductions and the verifier's private module views."""

import unittest

import mlx.core as mx
from mlx import nn

from qwengine_mlx.draft import _Tap
from qwengine_mlx.ordered import OrderedLinear, ordered


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class OrderedTests(unittest.TestCase):
    def check_widths(self, layer, inputs):
        block = ordered(layer)
        self.assertIsInstance(block, OrderedLinear)
        self.assertIs(block.weight, layer.weight)
        single = mx.concatenate([layer(inputs[:, i : i + 1]) for i in range(8)], axis=1)
        for width in range(1, 9):
            with self.subTest(width=width, projection=layer.weight.shape):
                actual = block(inputs[:, :width])
                self.assertTrue(mx.array_equal(actual, single[:, :width]).item())
        self.assertTrue(mx.array_equal(block(inputs), layer(inputs)).item())

    def test_q4_projections_and_single_output_gate(self):
        mx.random.seed(230)
        for k, n in [(k, 512) for k in (256, 512, 2048, 4096, 8192)] + [(2048, 1)]:
            layer = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=4)
            layer.set_dtype(mx.bfloat16)
            self.check_widths(layer, mx.random.normal((1, 9, k)).astype(mx.bfloat16))

    def test_router(self):
        mx.random.seed(232)
        for outputs in (32, 256):
            layer = nn.Linear(2048, outputs, bias=False)
            self.check_widths(layer, mx.random.normal((1, 9, 2048)))

    def test_nested_tap_shares_only_weights_and_captured_features(self):
        class Mixer(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.QuantizedLinear(256, 32, bias=False, bits=4)
                self.proj.set_dtype(mx.bfloat16)

            def __call__(self, h, normed):
                return self.proj(h), None

        original = _Tap(Mixer())
        view = ordered(original)
        self.assertIsNot(view.mixer, original.mixer)
        self.assertIs(view.mixer.proj.base, original.mixer.proj)
        self.assertIsInstance(original.mixer.proj, nn.QuantizedLinear)
        for module in (view, original, view):
            inputs = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
            features, _ = module(inputs)
            self.assertTrue(mx.array_equal(original.last, features).item())
            self.assertIs(view.last, original.last)
            self.assertNotIn("_capture", module.parameters())
