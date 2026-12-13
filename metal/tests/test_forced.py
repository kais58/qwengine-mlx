"""Check shortcuts for known tool prefixes, grammar tokens and unused lookahead."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import mlx.core as mx
from mlx import nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
from schema_server import can_force, mask_processor, only_choice, tool_processor  # noqa: E402


class Grammar:
    def __init__(self):
        self.waiting = self.finished = False
        self.history = []

    def advance(self, token):
        self.history.append(token)
        self.finished = token == 63

    def mask(self):
        return np.array([6 if self.history else 0, 1], dtype=np.uint32)


class Tools:
    @staticmethod
    def encode(text, add_special_tokens):
        return [1, 2, 3 if "first" in text else 4, 7]


class ForcedTests(unittest.TestCase):
    def test_skip_only_unmodified_greedy_rows(self):
        params = SimpleNamespace(temperature=0, logprobs=None, xtc_probability=0)
        request = SimpleNamespace(text_state="content", params=params)
        self.assertTrue(can_force(request, []))
        self.assertFalse(can_force(request, [object()]))
        for key, value in (
            ("logprobs", 0),
            ("xtc_probability", 0.5),
            ("temperature", 1),
        ):
            old = getattr(params, key)
            setattr(params, key, value)
            self.assertFalse(can_force(request, []))
            setattr(params, key, old)
        request.text_state = "reasoning"
        self.assertFalse(can_force(request, []))

    def test_mask_word_boundaries(self):
        for i in (0, 1, 31, 32, 63, 64, 248319):
            words = np.zeros(7760, dtype=np.uint32)
            words[i // 32] = 1 << (i % 32)
            self.assertEqual(only_choice(words), i)
            words[7] |= 8
            self.assertIsNone(only_choice(words))
        for words in ([0], [0, 3], [7, 0], [4, 8]):
            self.assertIsNone(only_choice(np.array(words, dtype=np.uint32)))

    def test_known_token_is_independent_of_model_and_other_rows_still_choose(self):
        x = mx.arange(64, dtype=mx.float32)[None]
        tokens = mx.array([1, 2])

        def select(values):
            process = mask_processor(Grammar(), 2, force=True)
            return process(tokens, values)[0, 32]

        self.assertTrue(mx.all(mx.grad(select)(x) == 0).item())
        grammar = Grammar()
        fast = mask_processor(grammar, 2, force=True, eos={63})
        ordinary = mask_processor(Grammar(), 2)
        for ids in ([1, 2], [1, 2, 32]):
            tokens = mx.array(ids)
            a, b = (process(tokens, x) for process in (ordinary, fast))
            self.assertTrue(mx.array_equal(nn.log_softmax(a), nn.log_softmax(b)).item())
            if len(ids) == 3:
                self.assertTrue(mx.array_equal(a, b).item())
        tail = fast(mx.array([1, 2, 32, 63]), x)
        self.assertEqual(grammar.history, [32, 63])
        self.assertEqual(tail[0, 63].item(), 0)
        self.assertTrue(mx.all(mx.isneginf(tail[0, :63])).item())

    def test_lookahead_requires_actual_stop_token_and_waiting_is_unmasked(self):
        x = mx.arange(64, dtype=mx.float32)[None]
        grammar = Grammar()
        grammar.waiting = True
        process = mask_processor(grammar, 2, force=True, eos={62})
        self.assertIs(process(mx.array([2, 3]), x), x)
        grammar.waiting = False
        self.assertIs(process(mx.array([2, 3, 63]), x), x)
        self.assertIs(process(mx.array([2, 3, 63, 1]), x), x)

    def test_long_prefix_keeps_a_regular_step_after_seven_known_tokens(self):
        tokenizer = SimpleNamespace(encode=lambda *a, **kw: [3] * 18)
        proc = tool_processor(tokenizer, ("long",), 1, force=True)
        x = mx.arange(10, dtype=mx.bfloat16)[None]
        for i in range(18):
            result = proc(mx.full((1 + i,), 3), x)
            self.assertEqual(result[0, 3].item(), 3 if i % 8 == 7 else 0)
            self.assertEqual(mx.argmax(result).item(), 3)

    def test_prefix_with_two_names_preserves_the_branch_scores(self):
        x = mx.arange(10, dtype=mx.bfloat16)[None]
        choice = ("first", "second")
        base, fast = (
            tool_processor(Tools(), choice, 1, force=f) for f in (False, True)
        )
        context = [9]
        for next_token in (1, 2, 4, 7):
            a, b = (p(mx.array(context), x) for p in (base, fast))
            self.assertTrue(mx.array_equal(nn.log_softmax(a), nn.log_softmax(b)).item())
            self.assertEqual(mx.argmax(b).item(), next_token)
            if next_token == 4:
                self.assertEqual(b[0, 3].item(), 3)
                self.assertEqual(b[0, 4].item(), 4)
            else:
                self.assertEqual(b[0, next_token].item(), 0)
            context.append(next_token)
        self.assertIs(fast(mx.array(context), x), x)
