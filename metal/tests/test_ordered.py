"""Check single-input reductions and the verifier's private module views."""

import unittest

import mlx.core as mx
from mlx import nn

from qwengine_mlx.draft import _Tap
from qwengine_mlx.options import MATCH_LOOKUP_LIMIT
from qwengine_mlx.ordered import OrderedLinear, ordered


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class OrderedTests(unittest.TestCase):
    def check_widths(self, layer, inputs):
        block = ordered(layer)
        self.assertIsInstance(block, OrderedLinear)
        self.assertIs(block.weight, layer.weight)
        end = MATCH_LOOKUP_LIMIT
        single = mx.concatenate(
            [layer(inputs[:, i : i + 1]) for i in range(end)], axis=1
        )
        for width in (*range(1, 10), 15, 24, 33, 62, 96, end - 1, end):
            with self.subTest(width=width, projection=layer.weight.shape):
                actual = block(inputs[:, :width])
                self.assertTrue(mx.array_equal(actual, single[:, :width]).item())
        self.assertTrue(mx.array_equal(block(inputs), layer(inputs)).item())

    def test_q4_projections_and_single_output_gate(self):
        mx.random.seed(230)
        for k, n in [(k, 512) for k in (256, 512, 2048, 4096, 8192)] + [(2048, 1)]:
            layer = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=4)
            layer.set_dtype(mx.bfloat16)
            self.check_widths(
                layer,
                mx.random.normal((1, MATCH_LOOKUP_LIMIT + 1, k)).astype(mx.bfloat16),
            )

    def test_all_halfword_combinations_in_wide_projection(self):
        # Both halves span every possible bit pattern, in opposite order.
        layer = nn.QuantizedLinear(512, 1024, bias=False, group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        word = mx.arange(65536, dtype=mx.uint32)
        layer.weight = (word | ((65535 - word) << 16)).reshape(layer.weight.shape)
        layer.scales = mx.ones_like(layer.scales)
        layer.biases = mx.zeros_like(layer.biases)
        # Read all 512 columns separately to avoid hiding a wrong field
        # behind a BF16 rounding or a sum with another field.
        positions = mx.arange(512)
        for start in range(0, 512, 64):
            ids = positions[start : start + 64]
            x = (ids[:, None] == positions).astype(mx.bfloat16)[None]
            y = ordered(layer)(x)
            values = layer.weight[:, ids // 8].T
            expected = (values >> (4 * (ids.astype(mx.uint32)[:, None] % 8))) & 15
            self.assertTrue(mx.array_equal(y[0], expected.astype(mx.bfloat16)).item())

    def test_cancellation_distinguishes_four_term_groups(self):
        # A sequential matrix product gives 1 for both rows. Single-token
        # affine Q4 sums each group of four before combining the groups.
        high = 2.0**34
        rows = mx.array(
            [[high, 0, 0, 0, -high, 1], [high, -high, 0, 0, 1, 0]],
            mx.bfloat16,
        )
        n = MATCH_LOOKUP_LIMIT + 1
        for k in (256, 2048):
            layer = nn.QuantizedLinear(k, 64, bias=False, group_size=64, bits=4)
            layer.weight = mx.full(layer.weight.shape, 0x11111111, mx.uint32)
            x = mx.pad(rows, [(0, 0), (0, k - rows.shape[1])])
            x = mx.tile(x, ((n + 1) // 2, 1))[None, :n]
            # Isolate the dot product and the affine offset in turn.
            for scale in (0, 1):
                with self.subTest(columns=k, scale=scale):
                    layer.scales = mx.full(layer.scales.shape, scale, mx.bfloat16)
                    layer.biases = mx.full(layer.biases.shape, 1 - scale, mx.bfloat16)
                    self.assertEqual(layer(x[:, :1])[0, 0, 0].item(), 0.0)
                    self.assertEqual(layer(x[:, 1:2])[0, 0, 0].item(), 1.0)
                    self.check_widths(layer, x)

    def test_cancellation_across_simd_lanes(self):
        # All ordered pairs of shuffle distances. When the two large
        # terms meet first the unit survives, otherwise it is rounded away.
        for k in (256, 512, 2048):
            layer = nn.QuantizedLinear(k, 64, bias=False, group_size=64, bits=4)
            layer.weight = mx.full(layer.weight.shape, 0x11111111, mx.uint32)
            layer.scales = mx.ones(layer.scales.shape, mx.bfloat16)
            layer.biases = mx.zeros(layer.biases.shape, mx.bfloat16)
            stride = 8 if k == 256 else 16
            cases = []
            for i in range(5):
                for j in range(5):
                    if i == j:
                        continue
                    row = [0.0] * k
                    row[0] = 2.0**34
                    row[stride << i] = -(2.0**34)
                    row[stride << j] = 1.0
                    cases.append(row)
            x = mx.array((cases * 7)[: MATCH_LOOKUP_LIMIT + 1], mx.bfloat16)
            self.check_widths(layer, x[None])

    def test_high_dynamic_range_partial_tile(self):
        # Small differences in the intermediate sums are easier to expose
        # when terms in the same group have widely varying exponents.
        mx.random.seed(106)
        layer = nn.QuantizedLinear(2048, 2048, bias=False, group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        values = mx.random.normal((1, 111, 2048))
        x = (values * mx.exp(3 * mx.random.normal(values.shape))).astype(mx.bfloat16)
        single = mx.concatenate(
            [layer(x[:, i : i + 1]) for i in range(x.shape[1])], axis=1
        )
        self.assertTrue(mx.array_equal(single, ordered(layer)(x)).item())

    def test_router(self):
        mx.random.seed(232)
        for outputs in (32, 256):
            layer = nn.Linear(2048, outputs, bias=False)
            self.check_widths(
                layer, mx.random.normal((1, MATCH_LOOKUP_LIMIT + 1, 2048))
            )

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
