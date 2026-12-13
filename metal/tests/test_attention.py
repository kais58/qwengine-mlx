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

    def test_batch_and_width_preserve_isolated_row_bits(self):
        # Upstream 1aa5bbd. Mix short and sparse windows, including the
        # partially overlapping 11th block and a completely padded sequence.
        mx.random.seed(814)
        q, k, v = [
            mx.random.normal((32, heads, n, 256)).astype(mx.bfloat16)
            for heads, n in ((16, 8), (2, 3328), (2, 3328))
        ]
        for width in range(1, 9):
            with self.subTest(width=width):
                batch = 32 if width == 1 else 8
                b = mx.arange(batch)[:, None, None]
                t = mx.arange(width)[None, :, None]
                s = mx.arange(2052)
                pos = mx.where(b >= 3, 2500 + b * 20, 90 + b * 30) + t
                blocks = s // 4
                if width > 1:
                    blocks = 3 * blocks + (t % 2) * (blocks == 10)
                picked = 2048 if width == 1 else 512
                tail = 4 * (pos // 4)
                sparse = mx.where(s < 2048, blocks * 4, tail) + s % 4
                tok = mx.where(b >= 3, sparse, s)
                live = mx.where(b >= 3, (s < picked) | (s >= 2048), True)
                valid = live & (tok <= pos) & (b != batch - 1)
                queries = q[:batch, :, :width]
                result = indexed_attention(queries, k[:batch], v[:batch], tok, valid)
                mx.eval(result)
                self.assertTrue(mx.isfinite(result).all().item())
                self.assertTrue((result[-1] == 0).all().item())
                for i in range(batch):
                    rows = []
                    for j in range(width):
                        a, r = slice(i, i + 1), slice(j, j + 1)
                        rows.append(
                            indexed_attention(
                                queries[a, :, r], k[a], v[a], tok[a, r], valid[a, r]
                            )
                        )
                    expected = mx.concatenate(rows, axis=2)
                    self.assertTrue(
                        mx.array_equal(
                            result[i].view(mx.uint16), expected[0].view(mx.uint16)
                        ).item()
                    )

    def test_masked_key_and_value_changes_cannot_change_a_query(self):
        # Upstream 623163a. The second query consumes values masked for
        # the first. Check empty partitions as well as every partial tail.
        mx.random.seed(623163)
        visible = mx.array([0, 1, 127, 128, 129, 2048, 2049, 2050, 2051])
        batch = visible.size
        k = mx.random.normal((batch, 2, 2052, 256)).astype(mx.bfloat16)
        v = mx.random.normal(k.shape).astype(mx.bfloat16)
        q = mx.random.normal((batch, 16, 2, 256)).astype(mx.bfloat16)
        tok = mx.broadcast_to(mx.arange(2052), (batch, 2, 2052))
        keep = (tok < visible[:, None, None]) | (mx.arange(2)[None, :, None] == 1)
        hidden = ~keep[:, None, 0, :, None]
        ref = indexed_attention(q, k, v, tok, keep)
        self.assertTrue(mx.isfinite(ref).all().item())
        self.assertTrue((ref[0, :, 0] == 0).all().item())
        for keys, values in (
            (mx.where(hidden, 4096, k), v),
            (k, mx.where(hidden, 16384, v)),
        ):
            out = indexed_attention(q, keys, values, tok, keep)
            self.assertTrue(mx.isfinite(out).all().item())
            self.assertTrue(
                mx.array_equal(
                    ref[:, :, 0].view(mx.uint16), out[:, :, 0].view(mx.uint16)
                ).item()
            )
            self.assertTrue(
                (ref[:, :, 1] != out[:, :, 1]).any(axis=(1, 2)).all().item()
            )
        # None of the inaccessible entries should enter a multiplication.
        out = indexed_attention(
            q[:, :, :1],
            mx.where(hidden, mx.nan, k),
            mx.where(hidden, mx.nan, v),
            tok[:, :1],
            keep[:, :1],
        )
        self.assertTrue(
            mx.array_equal(ref[:, :, :1].view(mx.uint16), out.view(mx.uint16)).item()
        )

    def test_masked_queries_cannot_poison_live_partners(self):
        # Upstream 30f78b6. Leave live positions on either side of a hole,
        # skip an entire pair, and end the first sequence with a masked tail.
        mx.random.seed(30786)
        q = mx.random.normal((2, 16, 65, 256)).astype(mx.bfloat16)
        k = mx.random.normal((2, 2, 2052, 256)).astype(mx.bfloat16)
        v = mx.random.normal(k.shape).astype(mx.bfloat16)
        for width in (2, 9, 17, 64, 65):
            with self.subTest(width=width):
                rows = mx.arange(width)[None, :]
                live = mx.where(
                    mx.arange(2)[:, None] == 0,
                    (rows > 0) & ((rows < 3) | (rows > 5)) & (rows != width - 1),
                    rows != 1,
                )
                idx = mx.broadcast_to(mx.arange(2052), (2, width, 2052))
                valid = idx < 2048 + (rows % 4)[..., None]
                queries = q[:, :, :width]
                keep = live[:, None, :, None]
                ref = indexed_attention(queries, k, v, idx, valid)
                actual = indexed_attention(
                    mx.where(keep, queries, mx.nan), k, v, idx, valid & live[..., None]
                )
                expected = mx.where(keep, ref, 0)
                self.assertTrue(mx.isfinite(actual).all().item())
                self.assertTrue((expected != 0).any().item())
                self.assertTrue(
                    mx.array_equal(
                        actual.view(mx.uint16), expected.view(mx.uint16)
                    ).item()
                )

    def test_changed_suffix_and_truncation_keep_sparse_prefix_bits(self):
        from qwengine_mlx.indexer import block_scores, selected_positions

        mx.random.seed(623164)
        pad = mx.array([0])
        # Cross both top-512 selection thresholds, including the transition
        # from one query to a wider block, with different partial tails.
        for start, width, cut in (
            (2048, 8, 1),
            (8188, 8, 3),
            (16382, 8, 1),
            (16401, 128, 65),
        ):
            with self.subTest(start=start, width=width, cut=cut):
                size = start + width
                iq = mx.random.normal((1, 4, width, 128))
                data = mx.random.normal((1, 1, size, 128)).astype(mx.bfloat16)
                q = mx.random.normal((1, 16, width, 256)).astype(mx.bfloat16)
                k = mx.random.normal((1, 2, size, 256)).astype(mx.bfloat16)
                v = mx.random.normal(k.shape).astype(mx.bfloat16)

                def run(d, keys, values, rows):
                    length = start + rows
                    scores = block_scores(iq[:, :, :rows], d, pad, length)
                    pos, valid = selected_positions(scores, pad, length)
                    result = indexed_attention(q[:, :, :rows], keys, values, pos, valid)
                    ids = mx.where(valid[:, :cut], pos[:, :cut], -1)
                    return ids, result[:, :, :cut].view(mx.uint16)

                end = start + cut
                prefix = run(data[:, :, :end], k[:, :, :end], v[:, :, :end], cut)
                hidden = (mx.arange(size) >= end)[None, None, :, None]
                for result in (
                    run(data, k, v, width),
                    run(
                        mx.where(hidden, 16384, data),
                        mx.where(hidden, -1024, k),
                        mx.where(hidden, 4096, v),
                        width,
                    ),
                ):
                    for a, b in zip(prefix, result, strict=True):
                        self.assertTrue(mx.array_equal(a, b).item())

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
