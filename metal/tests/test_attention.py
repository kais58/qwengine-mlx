"""Compare every prefix of an attention block with a single-row path.

The width and boundary cases extend upstream e2e0227 to MLX on M4 Max.
Hold queries, keys, values and selected indices fixed for this test.
"""

from contextlib import nullcontext
import unittest

import mlx.core as mx

from qwengine_mlx.attention import attend, indexed_attention


def reference(q, k, v, start, selection):
    out = []
    for t in range(q.shape[2]):
        if start + t < 2048:
            a, b = k[:, :, : start + t + 1], v[:, :, : start + t + 1]
            mask = None
        else:
            tok, valid = selection
            indices = tok[0, t]
            mask = valid[:, None, t : t + 1]
            # Base M4 uses the two-pass vector path starting at 4096.
            # Mask out another 2052 slots to test the same reduction there.
            if mx.device_info()["device_name"] != "Apple M4 Max":
                indices = mx.concatenate([indices, indices])
                mask = mx.concatenate([mask, mx.zeros_like(mask)], axis=-1)
            a = mx.take(k, indices, axis=2)
            b = mx.take(v, indices, axis=2)
        out.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, t : t + 1], a, b, scale=1 / 16, mask=mask
            )
        )
    return mx.concatenate(out, axis=2)


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class AttentionTests(unittest.TestCase):
    def test_width_and_path_parity(self):
        mx.random.seed(789)
        device = mx.device_info()["device_name"]
        supported = device in ("Apple M4 Max", "Apple M4")
        with (
            nullcontext()
            if device == "Apple M4 Max"
            else mx.config.scoped_update(MLX_SDPA_BLOCKS=128)
        ):
            for start in (61, 384, 1017, 1022, 1023, 1024, 2046, 2048, 2600, 32000):
                with self.subTest(offset=start):
                    width = 8
                    q, k, v = [
                        mx.random.normal((1, heads, n, 256)).astype(mx.bfloat16)
                        for heads, n in [
                            (16, width),
                            (2, start + 128),
                            (2, start + 128),
                        ]
                    ]
                    tok = mx.random.randint(0, start + 1, (1, width, 2052))
                    valid = mx.arange(2052) < 2048 + (
                        (mx.arange(width)[:, None] + start + 1) % 4
                    )
                    selection = (tok, valid[None])
                    expected = reference(q, k, v, start, selection)
                    block = attend(q, k, v, start, selection)
                    if supported:
                        self.assertTrue(mx.array_equal(block, expected).item())
                    for i in range(1, width):
                        prefix = attend(
                            q[:, :, :i], k, v, start, tuple(a[:, :i] for a in selection)
                        )
                        self.assertTrue(mx.array_equal(block[:, :, :i], prefix).item())

    def test_independent_sparse_windows(self):
        # Upstream 1a4ba6d synchronizes two mutable cursors. On Metal a
        # row has its own immutable selection. Reorder disjoint, overlapping
        # and identical windows with different tails in the same dispatch.
        mx.random.seed(562)
        q, k, v = [
            mx.random.normal((1, heads, n, 256)).astype(mx.bfloat16)
            for heads, n in ((16, 8), (2, 6144), (2, 6144))
        ]
        offsets = mx.array([0, 3072, 0, 4, 32, 4092, 800, 0])
        tok = mx.arange(2052) + offsets[None, :, None]
        valid = mx.arange(2052) < 2048 + mx.arange(8)[None, :, None] % 4
        individual = mx.concatenate(
            [
                indexed_attention(
                    q[:, :, i : i + 1], k, v, tok[:, i : i + 1], valid[:, i : i + 1]
                )
                for i in range(8)
            ],
            axis=2,
        )
        for order in (mx.arange(8), mx.array([6, 5, 4, 1, 7, 0, 2, 3])):
            actual = indexed_attention(
                q[:, :, order], k, v, tok[:, order], valid[:, order]
            )
            self.assertTrue(mx.array_equal(actual, individual[:, :, order]).item())

    def test_alternating_block_lists_and_odd_final_row(self):
        # Port upstream 8971c01's 19-row cursor-refill fixture. Metal uses
        # BF16 keys and values and a 512-block table with a validity mask.
        mx.random.seed(3101)
        q, k, v = [
            mx.random.normal((1, heads, n, 256)).astype(mx.bfloat16)
            for heads, n in ((16, 19), (2, 4096), (2, 4096))
        ]
        offset = mx.arange(19)[:, None]
        s = mx.arange(2052)
        blocks = 2 * (s // 4) + offset % 2
        position = 3101 + offset
        tok = mx.where(s < 2048, 4 * blocks, 4 * (position // 4)) + s % 4
        valid = (s < 4 * 37) | ((s >= 2048) & (tok <= position))

        def parts(width):
            return mx.concatenate(
                [
                    indexed_attention(
                        q[:, :, i : i + width],
                        k,
                        v,
                        tok[None, i : i + width],
                        valid[None, i : i + width],
                    )
                    for i in range(0, 19, width)
                ],
                axis=2,
            )

        expected = parts(1)
        self.assertTrue(mx.isfinite(expected).all().item())
        self.assertTrue((expected != 0).any().item())
        for width in (2, 8, 19):
            self.assertTrue(mx.array_equal(parts(width), expected).item())

    def test_sparse_mask_and_empty_partitions(self):
        q = mx.ones((1, 16, 1, 256), mx.bfloat16)
        k = mx.zeros((1, 2, 3072, 256), mx.bfloat16)
        v = mx.random.normal(k.shape).astype(mx.bfloat16)
        indices = mx.arange(2052)[None, None, :]
        for live in (0, 1, 127, 129):
            keep = indices < live
            value = indexed_attention(q, k, v, indices, keep)
            if live:
                mean = mx.mean(v[:, :, :live].astype(mx.float32), axis=2, keepdims=True)
                ref = mx.repeat(mean, 8, axis=1)
                self.assertTrue(
                    mx.allclose(
                        value.astype(mx.float32), ref, rtol=0.01, atol=0.001
                    ).item()
                )
            else:
                self.assertTrue(mx.all(value == 0).item())
