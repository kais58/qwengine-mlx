from copy import deepcopy
from types import SimpleNamespace
import unittest

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, KVCache
from mlx_lm.models.qwen4_exp.layers import QSAIndexer

from qwengine_mlx.indexer import MetalIndexer, block_scores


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
        for cache in (KVCache(), BatchKVCache([0]), BatchKVCache([17])):
            state = mx.random.normal((1, 1, 2046, 128)).astype(mx.bfloat16)
            cache.update_and_fetch(state, state)
            other = deepcopy(cache)
            for n in (1, 1, 1, 1, 1, 1, 16, 1, 1):
                x = mx.random.normal((1, n, 64)).astype(mx.bfloat16)
                expected, actual = layer(x, cache), fused(x, other)
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    for a, b in zip(actual, expected, strict=True):
                        self.assertEqual(a.dtype, b.dtype)
                        self.assertTrue(mx.array_equal(a, b).item())
            self.assertTrue(mx.array_equal(cache.keys, other.keys).item())
            self.assertTrue(mx.array_equal(cache.values, other.values).item())
