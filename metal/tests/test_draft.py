"""Exercise the packed DFlash candidate path independently of model weights."""

import unittest

import mlx.core as mx

from qwengine_mlx.draft import _candidates, _proposal_length, _select_chain, _top_keys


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

    def test_adaptive_offers_only_a_prefix_of_the_same_chain(self):
        pred = mx.zeros((32, 256), mx.bfloat16)
        inputs = mx.zeros((7, 256), mx.bfloat16)
        mapping = mx.arange(32)
        for confident in range(8):
            scores = mx.zeros((7, 32), mx.bfloat16)
            if confident:
                scores[:confident, 3] = 50
            args = (_top_keys(scores), mapping, pred, pred, inputs, 0)
            all_ids = _select_chain(*args).tolist()
            prefix = _select_chain(*args, adaptive=True).tolist()
            n = 7 if confident == 6 else max(1, confident)
            self.assertEqual(prefix, all_ids[:n])
        self.assertEqual(_proposal_length([1.0] * 6), 5)
        self.assertEqual(_proposal_length([0.8] * 7), 2)
        self.assertEqual(_proposal_length([0.1] * 7), 1)

    def test_large_shortlists_preserve_original_ties_and_token_map(self):
        mx.random.seed(2027)
        for columns in (65535, 65536, 98304, 98315, 131074, 248320):
            with self.subTest(columns=columns):
                scores = mx.random.normal((7, columns)).astype(mx.bfloat16)
                scores[0] = mx.zeros((columns,), mx.bfloat16)
                scores[1] = mx.random.randint(-12, 0, (columns,)).astype(mx.bfloat16)
                scores[2, -1] = 100
                mapping = mx.arange(columns) + 9281
                keys, compact = _candidates(scores, mapping)
                actual = compact[0xFFFF - (keys & 0xFFFF)]
                top = mx.argpartition(-scores.astype(mx.float32), 15, axis=-1)[:, :16]
                self.assertTrue(mx.array_equal(actual, mapping[top]).item())
                # Row offsets must leave every candidate score unchanged.
                values = mx.take_along_axis(scores, top, axis=1)
                direct = _top_keys(values)
                self.assertTrue(mx.array_equal(keys >> 16, direct >> 16).item())
