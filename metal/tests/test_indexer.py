from copy import deepcopy
from types import SimpleNamespace
import unittest

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, KVCache
from mlx_lm.models.qwen4_exp.layers import QSAIndexer

from qwengine_mlx.indexer import MetalIndexer, block_scores, selected_positions


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class IndexerTests(unittest.TestCase):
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

    def test_indices_mask_and_cache_match_mlx(self):
        mx.random.seed(21)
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
            )
        )
        layer.set_dtype(mx.bfloat16)
        layer.eval()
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
