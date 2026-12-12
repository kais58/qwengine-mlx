import unittest

import mlx.core as mx
from mlx import nn
from qwengine_mlx.backend import project_mix, row_ids, stream_mix


class KernelTests(unittest.TestCase):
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
