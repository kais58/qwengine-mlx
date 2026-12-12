"""Check route sharing against independent MLX-LM projections."""

import unittest

import mlx.core as mx
from mlx import nn
from mlx_lm.layers.moe import SwitchGLU

from qwengine_mlx.qmv import GROUP, MetalSwitch, peer_groups


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class ExpertTests(unittest.TestCase):
    def test_group_ownership(self):
        for m in range(1, 9):
            with self.subTest(m=m):
                inputs = [
                    [j if j < 4 else row * 8 + j for j in range(8)] for row in range(m)
                ]
                indices = mx.array([inputs], mx.uint32)
                groups = peer_groups(indices).tolist()
                flat = indices.flatten().tolist()
                seen = []
                for i, (count, expert, *slots) in enumerate(groups):
                    if not count:
                        continue
                    self.assertLessEqual(count, GROUP)
                    self.assertEqual(i, slots[0])
                    self.assertEqual(
                        slots[:count],
                        [j for j in range(i, len(flat)) if flat[j] == expert][:GROUP],
                    )
                    seen.extend(slots[:count])
                self.assertEqual(sorted(seen), list(range(8 * m)))

    def test_scattered_outputs_match_switch_glu(self):
        mx.random.seed(771)
        # Keep the test small. The inference path checks for 256 experts.
        layer = SwitchGLU(2048, 512, 64)
        nn.quantize(layer, group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        mx.eval(layer.parameters())
        self.assertFalse(MetalSwitch.supports(layer))
        fused = MetalSwitch(layer)
        x = mx.random.normal((1, 8, 2048)).astype(mx.bfloat16)
        disjoint = mx.arange(64, dtype=mx.uint32).reshape(1, 8, 8)
        repeated = mx.broadcast_to(disjoint[:, :1], (1, 8, 8))
        mixed = mx.argsort(mx.random.normal((1, 8, 64)), axis=-1)[..., :8]
        for ids in (disjoint, repeated, mixed):
            for m in (1, 2, 3, 4, 5, 6, 7, 8):
                with self.subTest(m=m):
                    inputs = x[:, :m], ids[:, :m]
                    expected = layer(*inputs)
                    actual = fused(*inputs)
                    self.assertTrue(mx.array_equal(actual, expected).item())
