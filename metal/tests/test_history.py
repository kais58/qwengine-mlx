"""Check repeated-output proposals independently of the model."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from qwengine_mlx.history import Repetitions, continuation, digit_base


def encode(text, **kwargs):
    return list(map(ord, text))


def decode(tokens):
    return "".join(map(chr, tokens))


TOKENIZER = SimpleNamespace(encode=encode, decode=decode)
ZERO = ord("0")


class HistoryTests(unittest.TestCase):
    def test_only_a_fully_matched_cycle_can_outrank_a_new_prompt_match(self):
        history = Repetitions(0, 128, TOKENIZER)
        past = encode("".join(f"Item {i:03d} complete\n" for i in range(15)))
        prompt = SimpleNamespace(
            continuation=None, propose=Mock(return_value=encode("Item 000"))
        )
        self.assertEqual(history.choose(prompt, past, 200), (encode("Item 000"), False))
        history.observe(len(past) - 64, 64, 64)
        prompt.propose.reset_mock()
        guessed, periodic = history.choose(prompt, past, 200)
        self.assertTrue(periodic)
        self.assertEqual(len(guessed), 127)
        self.assertEqual(guessed[:18], encode("Item 015 complete\n"))
        prompt.propose.assert_not_called()
        # An existing copy retains priority, as do later anchors,
        # an interrupted cycle and a room too small for the repeat.
        prompt.continuation = 4
        self.assertEqual(history.choose(prompt, past, 200), (encode("Item 000"), False))
        prompt.continuation = None
        self.assertEqual(
            history.choose(prompt, past + [5], 200), (encode("Item 000"), False)
        )
        prompt.propose.return_value = [12]
        self.assertEqual(history.choose(prompt, past, 2), ([12], False))
        history.observe(len(past) - 42, 64, 42)
        self.assertEqual(history.choose(prompt, past, 200), ([12], False))

    def test_unmatched_cycle_falls_back_to_prompt_once_or_lets_draft_run(self):
        history = Repetitions(0, 128, TOKENIZER)
        past = list(range(100))
        prompt = SimpleNamespace(
            continuation=None, propose=Mock(return_value=[1, 2, 3])
        )
        history.observe(36, 64, 64)
        self.assertEqual(history.choose(prompt, past, 200), ([1, 2, 3], False))
        prompt.propose.assert_called_once_with(past, 200)
        self.assertFalse(history.confident)
        prompt.propose.reset_mock()
        prompt.propose.return_value = []
        self.assertEqual(history.choose(prompt, past, 200), ([], False))
        prompt.propose.assert_called_once_with(past, 200)

    def test_digits_need_matching_encodings(self):
        self.assertIsNone(digit_base(None))
        self.assertEqual(digit_base(TOKENIZER), ZERO)
        for values in ([1, 2], list(reversed(range(10))), list(range(10))):
            other = SimpleNamespace(encode=lambda text, **kw: values, decode=decode)
            self.assertIsNone(digit_base(other))

    def test_exact_repetitions_at_every_offset(self):
        for pattern in ("a", "a b ", "ab cde f 3, a B", "ab" * 47 + "Z!"):
            seq = encode(pattern * 500)
            for n in range(320, 480):
                self.assertEqual(continuation(seq[:n], None, 20), seq[n : n + 20])

    def test_multiple_counters_crossing_decimal_boundaries(self):
        seq = encode(
            "".join(f"n={i:03d}, k={i * 2}, p={304 - i}, x=4.0\n" for i in range(200))
        )
        for i in range(120, len(seq) - 128, 7):
            past = seq[max(i - 512, 0) : i]
            self.assertEqual(continuation(past, ZERO, 128), seq[i : i + 128])

    def test_learn_new_zero_padding_across_repeated_short_cycles(self):
        past = encode("".join(f"box {i:03d}, " for i in range(123, 98, -1)))
        expected = encode("box 098, box 097, box 096, ")
        self.assertEqual(continuation(past, ZERO, len(expected)), expected)

    def test_reject_incomplete_evidence_and_inconsistent_values(self):
        for text in (
            "a" * 15,
            "abcdefgh" * 2,
            "row 1, row 2, row 9, ",
            "row 1, row 02, row 3, ",
            "row 1, row 2, row 3, row 1",
            "row 1, row 2, row 3, row " + "0" * 11,
        ):
            with self.subTest(text=text):
                self.assertEqual(continuation(encode(text), ZERO, 128), [])
        past = encode("row 3, row 2, row 1, ")
        self.assertEqual(decode(continuation(past, ZERO, 64)), "row 0, row ")
        for limit in range(10):
            self.assertLessEqual(len(continuation(past, ZERO, limit)), limit)

    def test_extend_a_draft_across_a_counter_up_to_a_variable_field(self):
        past = encode(
            "alpha | row 007 name: red | row 008 name: green | row 009 name: blue"
        )
        draft = encode(" | row ")
        history = Repetitions(0, 128, TOKENIZER)
        self.assertEqual(history.extend(past, draft, 128), encode("010 name: "))
        self.assertFalse(history.extend(past, draft, 11))
        self.assertEqual(history.extend(past, draft, 12), encode("010 "))
        # A partially predicted column must agree up to the last digit.
        self.assertEqual(
            history.extend(past + encode(" |"), encode(" row 01"), 64),
            encode("0 name: "),
        )
        self.assertEqual(history.extend(past + encode(" |"), encode(" row 12"), 64), [])
        small = Repetitions(0, 16, TOKENIZER)
        self.assertEqual(small.extend(past, draft, 100), encode("010 name"))

    def test_no_extension_from_an_unverified_occurrence_or_another_prompt(self):
        prompt = encode("line | row 006 name: x | row 007 name: red")
        past = encode(" | row 008 name: green | row 009 name: blue")
        history = Repetitions(len(prompt), 128, TOKENIZER)
        self.assertFalse(history.extend(prompt + past, encode(" | row "), 128))
        # Three examples disagree on a number. Do not guess the column.
        bad = encode("line | row 002 name: red")
        history = Repetitions(0, 128, TOKENIZER)
        self.assertFalse(history.extend(bad + past, encode(" | row "), 128))
        self.assertFalse(history.extend(past, encode("row row"), 128))

    def test_only_the_current_completion_contributes(self):
        prompt = encode("xx 1, xx 2, xx 3, xx 4, ")
        history = Repetitions(len(prompt), 128, TOKENIZER)
        self.assertFalse(history.propose(prompt + encode("xx 5, "), 512))
        tokens = prompt + encode("a" * 120)
        self.assertEqual(len(history.propose(tokens, 512)), 63)
        history.observe(len(tokens), 64, 64)
        tokens.extend(encode("a" * 64))
        self.assertEqual(len(history.propose(tokens, 512)), 127)
        self.assertEqual(len(history.propose(tokens, 17)), 16)
        self.assertFalse(history.propose(tokens, 1))
        history.observe(len(tokens), 17, 1)
        self.assertFalse(history.propose(tokens + encode("a"), 100))
        self.assertEqual(len(history.propose(tokens + encode("a" * 17), 100)), 63)
