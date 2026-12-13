from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
from mlx import nn
from mlx_lm.layers.recurrent import normalize_qk
from mlx_lm.models.qwen4_exp.layers import MLP

from qwengine_mlx.backend import (
    MetalExperts,
    activate_mix,
    combine_experts,
    project_mix,
    row_ids,
    select_experts,
    shared_down,
    stream_mix,
    supports_shared_down,
)
from qwengine_mlx.delta import _DeltaStep, delta_conv, delta_gate
from qwengine_mlx.streams import inject_norm


class KernelTests(unittest.TestCase):
    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_residual_injection_and_next_norm(self):
        mx.random.seed(75)
        for batch, n in [(1, i) for i in (*range(1, 9), 127, 1024)] + [
            (3, 1),
            (32, 1),
            (192, 1),
            (7, 5),
        ]:

            def sample(*shape):
                return mx.random.normal(shape).astype(mx.bfloat16)

            h = sample(batch, n, 8192)
            x = sample(batch, n, 2048)
            gate = sample(batch, n, 4)
            w = sample(8192)
            updated, normed = inject_norm(h, x, gate, w)
            ref = h + (x[..., None, :] * gate[..., None]).reshape(h.shape)
            rms = mx.fast.rms_norm(ref.reshape(batch, n, 4, 2048), None, eps=1e-6)
            self.assertTrue(mx.array_equal(updated, ref).item())
            self.assertTrue(mx.array_equal(normed, rms.reshape(h.shape) * w).item())

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_delta_convolution_normalization_and_output_gate(self):
        mx.random.seed(42)

        def sample(*shape):
            return mx.random.normal(shape).astype(mx.bfloat16)

        for batch, n in [(1, i) for i in (*range(1, 9), 127, 1024)] + [
            (3, 1),
            (32, 1),
            (192, 1),
            (7, 5),
        ]:
            with self.subTest(rows=n, batch=batch):
                seq = sample(batch, n + 3, 8192)
                w = sample(8192, 4, 1)
                mixed = nn.silu(mx.conv1d(seq, w, groups=8192))
                q, k, v = mx.split(mixed, [2048, 4096], axis=-1)
                q, k = normalize_qk(
                    q.reshape(batch, n, 16, 128),
                    k.reshape(batch, n, 16, 128),
                    inv_scale=128**-0.5,
                    eps=1e-6,
                )
                expected = (q, k, v.reshape(batch, n, 32, 128))
                for a, b in zip(delta_conv(seq, w), expected, strict=True):
                    self.assertTrue(mx.array_equal(a, b).item())

                x = sample(batch, n, 32, 128)
                z = sample(*x.shape)
                weight = sample(128)
                norm = mx.fast.rms_norm(x, weight, eps=1e-6)
                out = (norm * mx.sigmoid(z.astype(mx.float32))).astype(x.dtype)
                self.assertTrue(mx.array_equal(delta_gate(x, z, weight), out).item())

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_partial_delta_commit_uses_only_the_retained_rows(self):
        from mlx_lm.kernels.gated_delta import gated_delta_kernel

        mx.random.seed(309)
        for width, count in ((2, 1), (8, 2), (8, 7), (128, 33), (768, 767)):
            with self.subTest(width=width, count=count):

                def sample(*shape):
                    return mx.random.normal((1, width, *shape)).astype(mx.bfloat16)

                inputs = mx.random.normal((1, width + 3, 8192)).astype(mx.bfloat16)
                initial = mx.random.normal((1, 32, 128, 128))
                q = sample(16, 128)
                k = mx.fast.rms_norm(sample(16, 128), None, eps=1e-6) * (128**-0.5)
                v = sample(32, 128)
                g = mx.random.uniform(0.5, 1.0, (1, width, 32))
                beta = mx.sigmoid(sample(32))
                rows = (q, k, v, g, beta)
                _, expected = gated_delta_kernel(*(x[:, :count] for x in rows), initial)
                # Even a nonfinite discarded suffix must never enter the state.
                v[:, count:] = float("nan")
                cache = [inputs[:, -3:], None]
                step = _DeltaStep(cache, inputs, initial, None, k, v, g, beta)
                step.truncate(count)
                self.assertTrue(
                    mx.array_equal(cache[0], inputs[:, count : count + 3]).item()
                )
                self.assertTrue(
                    mx.array_equal(
                        cache[1].view(mx.uint32), expected.view(mx.uint32)
                    ).item()
                )

    def test_expert_order_including_ties(self):
        mx.random.seed(917)
        shape = (1, 8, 256)
        for logits in (
            mx.random.normal(shape),
            mx.random.randint(-8, 8, shape).astype(mx.float32),
            mx.zeros(shape),
            mx.random.normal((1, 1024, 256)),
            mx.random.normal((192, 1, 256)),
            mx.where(mx.arange(256) % 32 == 1, 1.0, -1.0)[None, None, :],
        ):
            ids, top = select_experts(logits)
            expected = mx.argpartition(-logits, 7, axis=-1)[..., :8]
            self.assertTrue(mx.array_equal(ids, expected).item())
            self.assertTrue(
                mx.array_equal(
                    top, mx.take_along_axis(logits, expected, axis=-1)
                ).item()
            )

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_fused_projection_and_mix(self):
        mx.random.seed(4)
        up = nn.QuantizedLinear(256, 8192, bias=False, group_size=64, bits=4)
        up.set_dtype(mx.bfloat16)
        for rows in range(1, 9):
            with self.subTest(rows=rows):
                x = mx.random.normal((1, rows, 256)).astype(mx.bfloat16)
                normed = mx.random.normal((1, rows, 8192)).astype(mx.bfloat16)
                expected = stream_mix(up(x), normed, 4)
                actual = project_mix(up, x, normed)
                self.assertTrue(mx.array_equal(expected, actual).item())
                x = x.reshape(rows, 1, 256)
                normed = normed.reshape(rows, 1, 8192)
                expected = stream_mix(up(x), normed, 4)
                actual = project_mix(up, x, normed)
                self.assertTrue(mx.array_equal(expected, actual).item())

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_shared_down_with_partial_last_tile(self):
        mx.random.seed(134)
        shared = MLP(2048, 512)
        self.assertFalse(supports_shared_down(shared))
        nn.quantize(shared, group_size=64, bits=4)
        shared.set_dtype(mx.bfloat16)
        self.assertTrue(supports_shared_down(shared))
        for n in (129, 135, 143, 144, 384, 769, 1024):
            with self.subTest(n=n):

                def sample(*shape):
                    return mx.random.normal((1, n, *shape)).astype(mx.bfloat16)

                src = sample(512)
                routed = sample(8, 2048)
                weights = mx.softmax(mx.random.normal((1, n, 8)), axis=-1)
                gate = sample(1)
                down = shared.down_proj
                expected = combine_experts(routed, weights, down(src), gate)
                result = shared_down(down, src, routed, weights, gate)
                self.assertTrue(
                    mx.array_equal(
                        expected.view(mx.uint16), result.view(mx.uint16)
                    ).item()
                )
        shared.down_proj = nn.QuantizedLinear(512, 2048, bias=True, bits=4)
        self.assertFalse(supports_shared_down(shared))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_fused_shared_projection_dispatch_and_fallbacks(self):
        # Upstream 3d4e1b1. Exercise both ends of the Mac dispatch range,
        # including a real Q4 shared projection. The routed part is fixed.
        mx.random.seed(3401)
        shared = MLP(2048, 512)
        nn.quantize(shared, group_size=64, bits=4)
        shared.set_dtype(mx.bfloat16)
        gate = nn.Linear(2048, 1, bias=False)
        gate.set_dtype(mx.bfloat16)
        block = MetalExperts(
            SimpleNamespace(
                gate=nn.Linear(2048, 256, bias=False),
                top_k=8,
                switch_mlp=lambda x, ids: mx.broadcast_to(
                    x[..., None, :], (*ids.shape, 2048)
                ),
                shared_expert=shared,
                shared_expert_gate=gate,
                training=False,
            )
        )
        self.assertEqual(
            block.fuse_down, mx.device_info()["device_name"] == "Apple M4 Max"
        )
        x = mx.random.normal((1, 1025, 2048)).astype(mx.bfloat16)
        for width, training, fused in (
            (128, False, False),
            (129, False, True),
            (129, True, False),
            (1024, False, True),
            (1025, False, False),
        ):
            with self.subTest(width=width, training=training):
                block.train(training)
                block.fuse_down = False
                expected = block(x[:, :width])
                block.fuse_down = True
                with patch(
                    "qwengine_mlx.backend.shared_down", wraps=shared_down
                ) as down:
                    actual = block(x[:, :width])
                self.assertEqual(down.call_count, int(fused))
                self.assertTrue(
                    mx.array_equal(
                        actual.view(mx.uint16), expected.view(mx.uint16)
                    ).item()
                )

    def test_mixer_activations_and_shared_expert(self):
        mx.random.seed(76)
        for batch, n in [(1, i) for i in (1, 4, 8, 128, 1024)] + [(7, 1), (192, 1)]:

            def sample(*shape):
                return mx.random.normal((batch, n, *shape)).astype(mx.bfloat16)

            down = sample(260)
            low, inject = activate_mix(down)
            self.assertTrue(mx.array_equal(low, nn.silu(down[..., :256] / 4)).item())
            self.assertTrue(
                mx.array_equal(inject, 2 * mx.sigmoid(down[..., 256:] / 4)).item()
            )
            expert, h, g = sample(8, 2048), sample(2048), sample(1)
            w = mx.softmax(mx.random.normal((batch, n, 8)), axis=-1)
            actual = combine_experts(expert, w, h, g)
            result = (expert * w[..., None]).sum(-2).astype(h.dtype)
            expected = result + mx.sigmoid(g) * h
            self.assertTrue(mx.array_equal(actual, expected).item())

    def test_hash_across_eos_and_chunk_boundary(self):
        # Full-width products catch accidental 32-bit Metal arithmetic.
        eos = 248044
        mults = [11373131414351, 10221432514291, 28143721801333]
        sizes = [20000003 + 2 * i for i in range(16)]
        histories = [
            [eos, eos, 237905, 248042, eos, 10, 4],
            [44, 63, eos, eos, 248319, 345, 300],
        ]

        def kernel(history):
            return row_ids(
                mx.array(history),
                mx.array(mults, mx.int64),
                mx.array(sizes, mx.int64),
                eos,
            ).tolist()

        rows = kernel(histories)
        for batch, tokens in enumerate(histories):
            for i in range(2, len(tokens)):
                bigram = (tokens[i] * mults[0]) ^ (tokens[i - 1] * mults[1])
                older = eos if tokens[i - 1] == eos else tokens[i - 2]
                trigram = bigram ^ (older * mults[2])
                self.assertEqual(
                    rows[batch][i - 2],
                    [
                        (bigram if h < 8 else trigram) % size
                        for h, size in enumerate(sizes)
                    ],
                )
        self.assertEqual(
            kernel([seq[-3:] for seq in histories]), [[row[-1]] for row in rows]
        )

    def test_gated_residual_against_mlx(self):
        mx.random.seed(10)
        for dtype in (mx.bfloat16, mx.float32):
            logits = mx.random.normal((2, 3, 4 * 2048)).astype(dtype)
            normed = mx.random.normal(logits.shape).astype(dtype)
            expected = (mx.sigmoid(logits) * normed).reshape(2, 3, 4, 2048).mean(-2)
            actual = stream_mix(logits, normed, 4)
            tol = 0.008 if dtype == mx.bfloat16 else 1e-6
            self.assertTrue(mx.allclose(expected, actual, atol=tol, rtol=tol).item())
