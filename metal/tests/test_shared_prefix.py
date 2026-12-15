"""Exercise both sides of the shared KV boundary with a small real QSA layer."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import mlx.core as mx
from mlx_lm.generate import _merge_caches
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp.layers import Attention
from qwengine_mlx.attention import MetalAttention
from qwengine_mlx.indexer import MetalIndexer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import check_shared_prefix as bench  # noqa: E402
import shared_prefix as shared  # noqa: E402
from check_submissions import compare  # noqa: E402


def random(shape):
    return mx.random.normal(shape, dtype=mx.bfloat16)


def pair(n):
    caches = []
    for h, w in ((2, 256), (1, 128)):
        c = KVCache()
        c.update_and_fetch(random((1, h, n, w)), random((1, h, n, w)))
        caches.append(c)
    return CacheList(*caches)


def attention():
    config = SimpleNamespace(
        hidden_size=64,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        indexer_kv_heads=1,
        partial_rotary_factor=0.5,
        rope_theta=1e7,
        mrope_section=[11, 11, 10],
        rms_norm_eps=1e-6,
        sparse_attention=True,
        sparse_prefill_min_context=32768,
        sparse_prefill_fused=True,
    )
    a = Attention(config)
    a.indexer = MetalIndexer(a.indexer)
    a.eval()
    a.set_dtype(mx.bfloat16)
    return MetalAttention(a), shared.SegmentedAttention(a)


class SharedTests(unittest.TestCase):
    def test_layers_agree_exactly_across_join_and_new_page(self):
        mx.random.seed(1692)
        a, b = attention()
        for batch, n, extra in ((2, 2048, 0), (3, 2051, 0), (2, 2052, 251)):
            with self.subTest(rows=batch, n=n, append=extra):
                state = [pair(n)]
                local = shared.fork(state, batch)[0]
                merged = _merge_caches([state] * batch)[0]
                for x, y in zip(local.caches, merged.caches, strict=True):
                    if extra:
                        _, h, _, w = x.keys.shape
                        part = [random((batch, h, extra, w)) for _ in range(2)]
                        x.update_and_fetch(*part)
                        y.update_and_fetch(*part)
                for _ in range(6):
                    x = random((batch, 1, 64))
                    compare([a(x, cache=merged)], [b(x, cache=local)])
                for x, y, z in zip(
                    local.caches, merged.caches, state[0].caches, strict=True
                ):
                    self.assertEqual(z.offset, n)
                    self.assertEqual(x._idx, shared.OVERLAP + extra + 6)
                    self.assertEqual(y._idx, n + extra + 6)
                    self.assertEqual(x.offset.tolist(), [y._idx] * batch)
                    self.assertIs(x.shared, z)
                    for u, v, w in zip(
                        x.keys_and_values(),
                        y.keys_and_values(),
                        (z.keys, z.values),
                        strict=True,
                    ):
                        self.assertEqual(
                            compare([u], [v[:, :, n - shared.OVERLAP :]]), 1
                        )
                        ref = mx.broadcast_to(w[:, :, :n], v[:, :, :n].shape)
                        self.assertEqual(compare([ref], [v[:, :, :n]]), 1)

    def test_isolate_private_rows(self):
        a, b = attention()
        state = [pair(2050)]
        x = random((3, 1, 64))
        local = shared.fork(state, 3)[0]
        other = shared.fork(state, 3)[0]
        changed = x[:]
        changed[0] = float("nan")
        b(x, cache=local)
        b(changed, cache=other)
        z = random(x.shape)
        compare([b(z, cache=local)[1:]], [b(z, cache=other)[1:]])

    def test_private_bytes_and_abandoned_controls(self):
        def entry(shape):
            n, rows = shape
            methods = bench.plan(shape)
            paired = len(methods) == 2

            def sample(kind):
                return dict(
                    merge=15,
                    decode=30,
                    peak=40 * 1024**3,
                    bytes=rows * bench.BYTES * (256 + (n if kind == "copy" else 0)),
                )

            return dict(
                shape=shape,
                driver=bench.driver(),
                engine="new",
                limits=bench.limits(shape),
                digest="ab" * 32,
                arrays=142 if paired else 0,
                logits=rows * 248320 * bench.STEPS if paired else 0,
                rounds=[
                    dict(order=list(order), times={k: sample(k) for k in order})
                    for order in (methods, methods[::-1]) * 3
                ],
            )

        data = [entry(s) for s in sorted(bench.SHAPES + bench.LARGE)]
        output = bench.report(data, "new")
        self.assertIn("1.000× (0/6)", output)
        self.assertEqual(output.count("| — | — |"), 2)
        for key in ("arrays", "logits", "rounds"):
            f = data[0]
            old = f[key]
            f[key] = [] if key == "rounds" else 0
            with self.assertRaises(ValueError):
                bench.report(data, "new")
            f[key] = old
        data[0]["rounds"][3]["times"]["shared"]["bytes"] += 1
        with self.assertRaisesRegex(ValueError, "private cache size"):
            bench.report(data, "new")

    def test_reject_unsupported_shapes(self):
        for n, rows in ((2047, 3), (2048, 1), (2049, 33)):
            with self.assertRaises(ValueError):
                shared.fork([pair(n)], rows)
        a, b = attention()
        storage = shared.fork([pair(2050)], 2)[0]
        with self.assertRaises(ValueError):
            b(random((2, 2, 64)), cache=storage)
        storage[1]._idx += 1
        with self.assertRaises(ValueError):
            b(random((2, 1, 64)), cache=storage)
        with self.assertRaises(ValueError):
            shared.replace_once("ababa", "a", "z")
