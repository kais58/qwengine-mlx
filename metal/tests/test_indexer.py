from copy import copy, deepcopy
from types import SimpleNamespace
import unittest

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import BatchKVCache, KVCache
from mlx_lm.models.qwen4_exp.layers import QSAIndexer

from qwengine_mlx.ordered import ordered
from qwengine_mlx.indexer import (
    MetalIndexer,
    _large_prefill,
    _prefill_scores,
    _stage_scores,
    _top_blocks,
    block_scores,
    selected_positions,
)


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class IndexerTests(unittest.TestCase):
    def test_prefill_masks_and_pools_without_changing_fp32_scores(self):
        mx.random.seed(325)
        for n, rows in ((16385, 11), (32011, 128), (127869, 53)):
            q = mx.random.normal((1, 4, rows, 128))
            data = mx.random.normal((1, 1, n + 91, 128)).astype(mx.bfloat16)
            pad = mx.array([17])
            ends = pad[:, None] + mx.arange(3, n // 4 * 4, 4)
            keys = mx.take_along_axis(
                data[:, 0], mx.minimum(ends, n - 1)[..., None], axis=1
            )
            heads = q @ keys[:, None].astype(mx.float32).swapaxes(-1, -2)
            ref = mx.maximum(heads, 0).sum(axis=1) / (128**0.5)
            visible = n - rows + mx.arange(rows)[:, None]
            expected = mx.where(ends[:, None, :] <= visible, -ref, mx.inf)
            self.assertTrue(
                mx.array_equal(_prefill_scores(q, data, pad, n), expected).item()
            )

    def test_large_prefill_queues_groups_without_shifting_masks(self):
        self.assertFalse(_stage_scores(1024, 16384))
        self.assertFalse(_stage_scores(1024, 24576))
        self.assertTrue(_stage_scores(1024, 24577))
        self.assertFalse(_stage_scores(1023, 32768))
        self.assertFalse(_stage_scores(768, 32768))
        mx.random.seed(116)
        # Use a smaller number of key blocks to cover a short final tile
        # and a nonzero left pad without requiring the Studio's memory.
        for rows, n, tile in ((768, 16417, 512), (1024, 21103, 256)):
            q = mx.random.normal((1, 4, rows, 128))
            data = mx.random.normal((1, 1, n + 17, 128)).astype(mx.bfloat16)
            pad = mx.array([23])
            ref = selected_positions(_prefill_scores(q, data, pad, n), pad, n)
            pending = []

            def submit(ids):
                pending.append(ids.shape)
                mx.async_eval(ids)

            out = _large_prefill(q, data, pad, n, tile, submit=submit)
            self.assertEqual(pending, [(1, tile, 512)] * ((rows - 1) // tile))
            for a, b in zip(ref, out, strict=True):
                self.assertTrue(mx.array_equal(a, b).item())

    def test_partial_merges_preserve_score_ties_and_masked_entries(self):
        mx.random.seed(932)
        for n in (512, 2047, 2048, 2049, 4096, 4609, 8193, 31967, 32768, 65537):
            with self.subTest(blocks=n):
                raw = -mx.abs(mx.random.normal((3, 8, n)))
                # Include entirely masked rows and ties straddling the cutoff.
                scores = mx.concatenate(
                    [raw[:1], mx.round(raw[1:2]), mx.full_like(raw[2:], mx.inf)]
                )
                scores[1, 0, 517:] = mx.inf
                scores[1, 1, 201:] = mx.inf
                ref = mx.argpartition(scores, 511, axis=-1)[..., :512]
                self.assertTrue(mx.array_equal(_top_blocks(scores), ref).item())

    def test_long_prefill_matches_chunked_indexer(self):
        mx.random.seed(214)
        layer = self.layer()
        fused = MetalIndexer(layer)
        for n, width, cache in (
            (16376, 9, KVCache()),
            (16529, 17, BatchKVCache([13])),
            (31813, 1024, BatchKVCache([0])),
            (127869, 67, KVCache()),
        ):
            with self.subTest(offset=n, rows=width):
                state = mx.random.normal((1, 1, n, 128)).astype(mx.bfloat16)
                cache.update_and_fetch(state, state)
                clone = deepcopy(cache)
                x = mx.random.normal((1, width, 64)).astype(mx.bfloat16)
                ref = layer(x, cache)
                out = fused(x, clone)
                for a, b in zip(ref, out, strict=True):
                    self.assertEqual(a.dtype, b.dtype)
                    self.assertTrue(mx.array_equal(a, b).item())
                for a, b in zip(cache.state, clone.state, strict=True):
                    self.assertTrue(
                        mx.array_equal(a, b).item()
                        if isinstance(a, mx.array)
                        else a == b
                    )

    def test_ordered_indexer_at_a_128_row_lookup_boundary(self):
        mx.random.seed(752)
        indexer = MetalIndexer(self.layer())
        view = ordered(indexer)
        self.assertTrue(view.ordered)
        self.assertFalse(indexer.ordered)
        # At this length ordinary prefill uses the matrix path. Check that
        # every selected key is identical with a single visible query.
        start = 16408
        width = 128
        q = mx.random.normal((1, 4, width, 128))
        pad = mx.array([0])
        data = mx.random.normal((1, 1, start + width, 128)).astype(mx.bfloat16)
        scores = block_scores(q, data, pad, start + width)
        ids, valid = selected_positions(scores, pad, start + width)
        for i in range(width):
            n = start + i + 1
            single = block_scores(q[:, :, i : i + 1], data, pad, n)
            selected, keep = selected_positions(single, pad, n)
            self.assertTrue(mx.array_equal(valid[:, i : i + 1], keep).item())
            self.assertTrue(mx.all((ids[:, i : i + 1] == selected) | ~keep).item())

    def test_scores_through_128k(self):
        mx.random.seed(17)
        for n in (2049, 32011, 127869):
            q = mx.random.normal((1, 4, 1, 128))
            data = mx.random.normal((1, 1, n + 91, 128)).astype(mx.bfloat16)
            pad = mx.array([17])
            ends = pad[:, None] + mx.arange(3, n // 4 * 4, 4)
            keys = mx.take_along_axis(
                data[:, 0], mx.minimum(ends, n - 1)[..., None], axis=1
            )
            scores = q @ keys[:, None].astype(mx.float32).swapaxes(-1, -2)
            ref = mx.maximum(scores, 0).sum(axis=1) / (128**0.5)
            expected = mx.where(ends[:, None, :] < n, -ref, mx.inf)
            self.assertTrue(
                mx.array_equal(expected, block_scores(q, data, pad, n)).item()
            )

    def test_verification_uses_only_keys_visible_at_each_prefix(self):
        mx.random.seed(319)
        for start in (2048, 2051, 16378):
            pad = mx.array([0, 7, 751])
            q = mx.random.normal((3, 4, 8, 128))
            data = mx.random.normal((3, 1, start + 97, 128)).astype(mx.bfloat16)
            individual = []
            for j in range(8):
                n = start + j + 1
                scores = block_scores(q[:, :, j : j + 1], data, pad, n)
                individual.append(selected_positions(scores, pad, n))
            for width in range(2, 9):
                with self.subTest(offset=start, width=width):
                    n = start + width
                    scores = block_scores(q[:, :, :width], data, pad, n)
                    tok, valid = selected_positions(scores, pad, n)
                    ids, mask = (
                        mx.concatenate(list(v), axis=1)
                        for v in zip(*individual[:width], strict=True)
                    )
                    # An invalid tail may clamp to a later buffer position.
                    self.assertTrue(mx.array_equal(valid, mask).item())
                    self.assertTrue(mx.all((tok == ids) | ~mask).item())

    @staticmethod
    def layer():
        layer = QSAIndexer(
            SimpleNamespace(
                indexer_n_heads=4,
                indexer_head_dim=128,
                indexer_budget=2048,
                indexer_compress_ratio=4,
                hidden_size=64,
                indexer_kv_heads=1,
                rms_norm_eps=1e-6,
                head_dim=256,
                partial_rotary_factor=0.25,
                rope_theta=1e7,
                mrope_section=[11, 11, 10],
            )
        )
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        return layer

    def test_dense_projection_keeps_exact_keys_for_the_sparse_transition(self):
        mx.random.seed(1103)
        base = self.layer()
        base.index_qk_proj = nn.QuantizedLinear(
            2048, 640, group_size=64, bits=4, bias=False
        )
        base.set_dtype(mx.bfloat16)
        base.eval()
        index = MetalIndexer(base)
        full = copy(index)
        full.key_proj = None
        self.assertEqual(index.key_proj.weight.shape, (128, 256))
        self.assertEqual(base.index_qk_proj.weight.shape, (640, 256))
        self.assertIsNone(MetalIndexer(self.layer()).key_proj)
        for exact in (False, True):
            left, right = (ordered(full), ordered(index)) if exact else (full, index)
            for cached in (KVCache(), BatchKVCache([3])):
                prefix = mx.random.normal((1, 1, 1830, 128)).astype(mx.bfloat16)
                cached.update_and_fetch(prefix, prefix)
                other = deepcopy(cached)
                for width in (16, 1, 3, 6, 64, 128, 1):
                    x = mx.random.normal((1, width, 2048)).astype(mx.bfloat16)
                    a, b = left(x, cached), right(x, other)
                    if a is None:
                        self.assertIsNone(b)
                    else:
                        for selected, observed in zip(a, b, strict=True):
                            self.assertTrue(mx.array_equal(selected, observed).item())
                    for expected, found in zip(cached.state, other.state, strict=True):
                        self.assertTrue(
                            mx.array_equal(expected, found).item()
                            if isinstance(expected, mx.array)
                            else expected == found
                        )
                self.assertIsNotNone(a)
                self.assertIsNotNone(b)

    def test_indices_mask_and_cache_match_mlx(self):
        mx.random.seed(21)
        layer = self.layer()
        fused = MetalIndexer(layer)
        self.assertTrue(fused.fused)
        for batch, cache in (
            (1, KVCache()),
            (1, BatchKVCache([0])),
            (1, BatchKVCache([17])),
            (8, BatchKVCache([0, 1, 3, 4, 17, 31, 1724, 2044])),
            (32, BatchKVCache([i * 59 for i in range(32)])),
        ):
            state = mx.random.normal((batch, 1, 2046, 128)).astype(mx.bfloat16)
            cache.update_and_fetch(state, state)
            other = deepcopy(cache)
            for n in (1, 1, 1, 1, 1, 1, 16, 1, 1):
                x = mx.random.normal((batch, n, 64)).astype(mx.bfloat16)
                # The batched MLX matmul can change the last FP32 bit and
                # swap adjacent keys. Require the isolated reduction order
                # for each decode row, holding its padded context fixed.
                isolated = []
                if batch > 1 and n == 1 and cache._idx >= 2048:
                    for i in range(batch):
                        single = BatchKVCache([0])
                        single.state = (
                            *(a[i : i + 1] for a in cache.state[:-1]),
                            cache._idx,
                        )
                        isolated.append(layer(x[i : i + 1], single))
                expected, actual = layer(x, cache), fused(x, other)
                if isolated:
                    expected = tuple(
                        mx.concatenate(list(rows))
                        for rows in zip(*isolated, strict=True)
                    )
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    for a, b in zip(actual, expected, strict=True):
                        self.assertEqual(a.dtype, b.dtype)
                        self.assertTrue(mx.array_equal(a, b).item())
            self.assertTrue(mx.array_equal(cache.keys, other.keys).item())
            self.assertTrue(mx.array_equal(cache.values, other.values).item())
