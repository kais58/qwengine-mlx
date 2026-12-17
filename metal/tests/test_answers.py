"""Image answer proposals, checked against one-token decoding on a tiny model."""

import unittest
from types import SimpleNamespace

import mlx.core as mx

from qwengine_mlx.answers import AnswerLookup, Answers, answer_key
from qwengine_mlx.chat import GenerationParams
from qwengine_mlx.speculative import VerifiedRow
from qwengine_mlx.verify import Verifier
from qwengine_mlx.vision_chat import ImageRequest
from test_verification import tiny_model

PAD = 254
IDS = [4, 5] + [PAD] * 20 + [6, 7, 8, 9, 10, 11]


class LookupTests(unittest.TestCase):
    def test_key_is_only_the_text_after_the_last_image(self):
        self.assertEqual(answer_key([1, PAD, 2, PAD, 3, 4, 5, 6], PAD), (3, 4, 5, 6))
        self.assertIsNone(answer_key([1, PAD, 3, 4, 5], PAD))
        self.assertIsNone(answer_key([1, 2, 3], PAD))

    def test_longest_context_then_latest_answer(self):
        a = AnswerLookup([[1, 2, 3, 4, 5], [9, 2, 7, 8]], 10, 8)
        prompt = [0] * 10
        self.assertEqual(a.propose(prompt + [1, 2], 20), [3, 4, 5])
        self.assertEqual(a.propose(prompt + [6, 2], 20), [7, 8])
        self.assertEqual(a.propose(prompt + [1, 2], 2), [3])
        self.assertEqual(a.propose(prompt + [44], 20), [])
        # The end of the prompt is not part of the answer.
        self.assertEqual(a.propose([0] * 9 + [1, 2], 20), [7, 8])

    def test_width_follows_acceptance(self):
        a = AnswerLookup([], 0, 32)
        a.observe([1] * 7, [1] * 8)
        self.assertEqual(a.size, 16)
        a.observe([1] * 15, [1, 2])
        self.assertEqual(a.size, 4)

    def test_history_is_bounded_and_separate(self):
        h = Answers(prompts=2, replies=2)
        for k in range(3):
            for j in range(4):
                h.record((k,), [j] * 9)
        h.record((2,), [1])
        self.assertEqual(list(h.recent), [(1,), (2,)])
        self.assertEqual(list(h.recent[(2,)]), [(2,) * 9, (3,) * 9])
        self.assertEqual(h.lookup((0,), 0).answers, [])


class ImageVerificationTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model(vision=True)
        mx.random.seed(5)
        self.pixels = (mx.random.normal((3, 128, 160)),)

    def prefill(self):
        cache = self.model.make_cache()
        ids = mx.array([IDS[:-1]])
        h = self.model.embed_inputs(ids, pixel_values=self.pixels)
        mx.eval(self.model(ids, cache=cache, input_embeddings=h))
        return cache

    def serial(self, n):
        cache, out = self.prefill(), [IDS[-1]]
        for _ in range(n):
            logits = self.model(mx.array([[out[-1]]]), cache=cache)
            out.append(mx.argmax(logits[0, -1]).item())
        return out[1:]

    def test_rejected_suffix_keeps_visual_positions(self):
        block = mx.array([[11, 30, 31, 32, 33, 34, 35, 36]])
        for count in range(1, 9):
            with self.subTest(count=count):
                a, b = self.prefill(), self.prefill()
                verify = Verifier(self.model)
                got = verify(block, a)
                mx.eval(got)
                verify.commit(count)
                for i in range(count):
                    want = self.model(block[:, i : i + 1], cache=b)
                    self.assertTrue(
                        mx.allclose(got[:, i : i + 1], want, atol=2e-4).item()
                    )
                x, y = (self.model.model.position_state(c)[0] for c in (a, b))
                self.assertTrue(mx.array_equal(x, y).item())
                follow = mx.array([[40]])
                self.assertTrue(
                    mx.allclose(
                        self.model(follow, cache=a),
                        self.model(follow, cache=b),
                        atol=2e-4,
                    ).item()
                )

    def test_right_wrong_and_missing_history_give_the_serial_answer(self):
        n = 40
        answer = self.serial(n)
        wrong = [t if i % 5 else (t + 1) % 250 for i, t in enumerate(answer)]
        for history in ([], [answer], [wrong], [[17] * n], [wrong, answer]):
            row = VerifiedRow(
                self.model,
                SimpleNamespace(
                    prompt_cache=self.prefill(),
                    request=ImageRequest(IDS, params=GenerationParams(), pixels=()),
                    max_tokens=n,
                    eos_token_ids=frozenset(),
                ),
                None,
                {},
                None,
                0,
                8,
                lookup=AnswerLookup(history, len(IDS), 32),
            )
            while len(row.tokens) - row.start < n:
                row.advance()
            self.assertEqual(row.tokens[row.start :][:n], answer)


if __name__ == "__main__":
    unittest.main()
