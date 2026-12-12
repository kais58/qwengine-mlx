"""Exercise the packed DFlash candidate path independently of model weights."""

import unittest

import mlx.core as mx

from qwengine_mlx.draft import _select_chain, _top_keys


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class DraftTests(unittest.TestCase):
    def test_top_keys_are_stable_through_shortlist_and_supplement(self):
        mx.random.seed(87)
        for rows, columns in [(1, 16), (3, 257), (7, 49152), (7, 49664), (2, 65535)]:
            scores = mx.random.normal((rows, columns)).astype(mx.bfloat16)
            scores[0] = scores[0] * 0
            if rows > 1:
                scores[1, :] = mx.random.randint(-12, 0, (columns,)).astype(mx.bfloat16)
            top = 0xFFFF - (_top_keys(scores) & 0xFFFF)
            expected = mx.argpartition(-scores.astype(mx.float32), 15, axis=-1)[:, :16]
            self.assertTrue(mx.array_equal(top, expected).item())

        for n, dtype in [(15, mx.bfloat16), (65536, mx.bfloat16), (256, mx.float32)]:
            with self.assertRaises(ValueError):
                _top_keys(mx.zeros((1, n), dtype))

    def test_conditional_choice_uses_previous_winner_and_supplement_mapping(self):
        mx.random.seed(3271)
        total = 4096

        def data(*dims):
            return mx.random.normal(dims).astype(mx.bfloat16)

        pred, succ = data(total, 256), data(total, 256)
        for n in range(1, 8):
            logits = data(n, 1007)
            mapping = mx.random.randint(0, total, (1007,))
            g = data(n, 256)
            for controls in (g, mx.zeros_like(g)):
                top = mx.argpartition(-logits.astype(mx.float32), 15, axis=-1)[:, :16]
                choices = mapping[top]
                scores = mx.take_along_axis(logits, top, axis=-1).astype(mx.float32)
                previous = 371
                expected = []
                for i in range(n):
                    projected = pred[previous].astype(mx.float32) * controls[i].astype(
                        mx.float32
                    )
                    adjustment = (succ[choices[i]].astype(mx.float32) * projected).sum(
                        axis=-1
                    )
                    previous = choices[i, mx.argmax(scores[i] + adjustment)]
                    expected.append(previous)
                got = _select_chain(
                    _top_keys(logits), mapping, pred, succ, controls, 371
                )
                self.assertEqual(got.tolist(), mx.stack(expected).tolist())
