"""Check route sharing against independent MLX-LM projections."""

import unittest

import mlx.core as mx
from mlx import nn
from mlx_lm.layers.moe import SwitchGLU

from qwengine_mlx.ordered import ordered
from qwengine_mlx.qmv import (
    GROUP,
    MetalSwitch,
    compact_groups,
    expert_tiles,
    peer_groups,
)


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class ExpertTests(unittest.TestCase):
    def test_group_ownership(self):
        for m in (*range(1, 9), 9, 49, 96, 127, 128):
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

    def test_compact_groups_have_one_owner_per_route(self):
        for m in (64, 65, 93, 96, 125, 127, 128):
            for unique in (1, 8, 137, 256):
                # Mix a long run and scattered experts. With 256 experts
                # and all spare routes to one expert, the bound is tight.
                n = 8 * m
                raw = (
                    [i % unique for i in range(n)]
                    if unique < 256
                    else (list(range(256)) + [255] * (n - 256))
                )
                with self.subTest(rows=m, experts=unique):
                    idx = mx.array(raw, mx.uint32).reshape(1, m, 8)
                    groups = compact_groups(idx).tolist()
                    seen = []
                    totals = {}
                    for count, expert, *slots in groups:
                        if not count:
                            continue
                        self.assertLessEqual(count, GROUP)
                        totals[expert] = totals.get(expert, 0) + 1
                        for route in slots[:count]:
                            self.assertEqual(raw[route], expert)
                            seen.append(route)
                    self.assertEqual(sorted(seen), list(range(n)))
                    self.assertEqual(
                        totals,
                        {i: (raw.count(i) + GROUP - 1) // GROUP for i in set(raw)},
                    )
        for m in (63, 129):
            with self.assertRaises(ValueError):
                compact_groups(mx.zeros((1, m, 8), mx.uint32))

    def test_wide_groups_cover_sorted_routes_once(self):
        for rows in (8, 16):
            for size in (128, 129, 255, 256, 1024):
                # Leave most experts empty, including the last one. Vary
                # tile boundaries so even consecutive short runs get a slot.
                raw = [(i * 31 % 29) if i % 3 else 71 for i in range(size * 8)]
                idx = mx.array(raw, mx.uint32).reshape(1, size, 8)
                with self.subTest(rows=rows, size=size):
                    order, tiles = expert_tiles(idx, 256, rows)
                    ordered = [raw[j] for j in order.tolist()]
                    self.assertEqual(ordered, sorted(raw))
                    next_slot = 0
                    for start, expert, count in tiles.tolist():
                        self.assertEqual(start, next_slot)
                        self.assertLessEqual(count, rows)
                        self.assertEqual(
                            ordered[start : start + count], [expert] * count
                        )
                        next_slot += count
                    self.assertEqual(next_slot, size * 8)

    def test_sorted_matrix_products_match_switch_glu(self):
        mx.random.seed(2010)
        layer = SwitchGLU(2048, 512, 32)
        nn.quantize(layer, group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        fused = MetalSwitch(layer)
        x = mx.random.normal((1, 1024, 2048)).astype(mx.bfloat16)
        lanes = mx.arange(8, dtype=mx.uint32)
        repeated = mx.broadcast_to(lanes, (1, 1024, 8))
        # Shared routes on every row plus a changing set of rare experts.
        scores = mx.random.normal((1, 1024, 32))
        scores[..., :3] += 100
        mixed = mx.argsort(scores, axis=-1)[..., :8]
        for size, routes in (
            (127, mixed),
            (128, repeated),
            (129, mixed),
            (384, mixed),
            (385, mixed),
            (768, repeated),
            (1024, mixed),
        ):
            with self.subTest(size=size):
                inputs = x[:, :size], routes[:, :size]
                expected = layer(*inputs)
                actual = fused(*inputs)
                self.assertTrue(mx.array_equal(actual, expected).item())

    def test_shared_experts_with_every_tail_from_one_to_sixteen(self):
        # Seven experts appear on every row. Each of the other experts
        # sees exactly one final tile, including both sides of the split.
        mx.random.seed(123)
        layer = SwitchGLU(2048, 512, 32)
        nn.quantize(layer, group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        ids = [[*range(7), 6 + count] for count in range(1, 17) for _ in range(count)]
        x = mx.random.normal((1, len(ids), 2048)).astype(mx.bfloat16)
        ids = mx.array([ids], mx.uint32)
        actual = MetalSwitch(layer)(x, ids)
        self.assertTrue(mx.array_equal(actual, layer(x, ids)).item())

    def test_ordered_projection_keeps_single_row_reductions_at_128(self):
        mx.random.seed(818)
        layer = SwitchGLU(2048, 512, 32)
        nn.quantize(layer, group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        base = MetalSwitch(layer)
        view = ordered(base)
        self.assertIs(view.base, base.base)
        self.assertFalse(base.ordered)
        self.assertTrue(view.ordered)
        x = mx.random.normal((1, 128, 2048)).astype(mx.bfloat16)
        scores = mx.random.normal((1, 128, 32))
        scores[..., :3] += 100
        ids = mx.argsort(scores, axis=-1)[..., :8]
        expected = mx.concatenate(
            [layer(x[:, i : i + 1], ids[:, i : i + 1]) for i in range(128)], axis=1
        )
        for width in (9, 15, 16, 17, 32, 63, 64, 65, 127, 128):
            with self.subTest(width=width):
                actual = view(x[:, :width], ids[:, :width])
                self.assertTrue(mx.array_equal(actual, expected[:, :width]).item())

    def test_ordered_sparse_tails_at_both_grouping_methods(self):
        mx.random.seed(126)
        layer = SwitchGLU(2048, 512, 16)
        nn.quantize(layer, group_size=64, bits=4)
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        view = ordered(MetalSwitch(layer))
        # Use all four active row counts together. Route 7 fills the
        # remainder without touching the four rare experts.
        rare = [[*range(7), 7 + n] for n in range(1, 5) for _ in range(n)]
        ids = mx.array([rare + [list(range(8))] * 118], mx.uint32)
        x = mx.random.normal((1, 128, 2048)).astype(mx.bfloat16)
        single = mx.concatenate(
            [layer(x[:, i : i + 1], ids[:, i : i + 1]) for i in range(128)], axis=1
        )
        for n in (10, 16, 63, 64, 65, 128):
            with self.subTest(width=n):
                y = view(x[:, :n], ids[:, :n])
                self.assertTrue(mx.array_equal(y, single[:, :n]).item())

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
