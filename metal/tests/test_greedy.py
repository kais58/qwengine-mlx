"""Negative controls for the multilingual greedy comparison."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
from check_greedy import TOKENS, compare, digest, new_counts, prompts  # noqa: E402


class GreedyChecks(unittest.TestCase):
    def setUp(self):
        self.reference = []
        for prompt in prompts(2):
            work = new_counts()
            work.update(steps=TOKENS - 1, requests=1, computed_prompt=80)
            self.reference.append(
                dict(
                    prompt_sha256=digest(prompt),
                    text="good",
                    answer_sha256=digest("good"),
                    trial=2,
                    cached=0,
                    thinking=0,
                    tokens=TOKENS,
                    prompt=80,
                    finish="length",
                    first_s=0.1,
                    elapsed_s=0.9,
                    work=work,
                )
            )
        self.target = deepcopy(self.reference)
        for row in self.target:
            row["work"].update(
                steps=TOKENS - 5,
                draft_rows=8,
                draft_accepted=3,
                lookup_rows=7,
                lookup_accepted=1,
            )

    def test_admission_and_accounting(self):
        compare(self.reference, self.target, 2)
        for field, value in [
            ("requests", 2),
            ("computed_prompt", 79),
            ("steps", TOKENS - 4),
            ("lookup_rows", 0),
            ("draft_accepted", 2),
            ("lookup_accepted", -1),
            ("draft_rows", True),
        ]:
            with self.subTest(field=field):
                rows = deepcopy(self.target)
                rows[2]["work"][field] = value
                with self.assertRaises(ValueError):
                    compare(self.reference, rows, 2)
        with self.assertRaises(ValueError):
            compare(self.reference, self.reference, 2)
        with self.assertRaises(ValueError):
            compare(self.target, self.target, 2)

    def test_assignment_numbers_and_legacy_trials(self):
        current = prompts(1)
        self.assertTrue(current[9].startswith("Assignment 21. 川沿い"))
        self.assertTrue(current[10].startswith("Assignment 22. বাংলায়"))
        self.assertTrue(current[11].startswith("Assignment 23. اكتب"))
        old = prompts(2, legacy=True)
        self.assertEqual(len(old), 9)
        self.assertTrue(old[0].startswith("Assignment 18. "))
        reference, target = self.reference[:9], self.target[:9]
        with self.assertRaises(ValueError):
            compare(reference, target, 2, legacy=True)
        for a, b, prompt in zip(reference, target, old, strict=True):
            a["prompt_sha256"] = b["prompt_sha256"] = digest(prompt)
        compare(reference, target, 2, legacy=True)
        with self.assertRaises(ValueError):
            compare(reference, target, 2)

    def test_independent_text_and_prompt_digests(self):
        self.assertEqual(len(prompts(1)), 12)
        self.assertTrue(set(prompts(1)).isdisjoint(prompts(2)))
        for changed in [
            {"text": "other"},
            {"text": "other", "answer_sha256": digest("other")},
            {"cached": 1},
            {"thinking": 1},
            {"tokens": TOKENS - 1},
            {"prompt_sha256": self.target[1]["prompt_sha256"]},
            {"trial": 1},
            {"first_s": 0.9},
            {"elapsed_s": float("inf")},
        ]:
            with self.subTest(changed=changed):
                rows = deepcopy(self.target)
                rows[0].update(changed)
                with self.assertRaises(ValueError):
                    compare(self.reference, rows, 2)
        for trial in (0, -1, False):
            with self.assertRaises(ValueError):
                prompts(trial)
        with self.assertRaises(ValueError):
            compare(self.reference, self.target[:-1], 2)
