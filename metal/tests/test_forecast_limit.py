"""Regression tests for the greedy call-count and timing constraints."""

from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from forecast_limit import N, envelopes, fewest, prompt_runs, symbols  # noqa: E402
from qwengine_mlx.history import Repetitions, continuation  # noqa: E402


def single_steps(n):
    return np.ones((n, 2), dtype=np.uint16)


class ForecastLimit(unittest.TestCase):
    def test_digit_and_repetition_equivalence(self):
        prompt = list(range(40, 50))
        answer = [t for _ in range(40) for t in (600, 300, 850, 811, 23, 24)]
        classes = symbols(prompt, answer, 20)
        self.assertEqual(classes["answer"][:6], [20, 21, 22, 23, 3, 4])
        mapping = dict(
            zip(prompt + answer, classes["prompt"] + classes["answer"], strict=True)
        )
        mapping.update({20 + i: i for i in range(10)})
        for i in range(32, 190, 3):
            a, b = Repetitions(0, 128, None), Repetitions(0, 128, None)
            a.zero, b.zero = 20, 0
            ids = classes["answer"]
            for earlier, new in [
                (continuation(answer[:i], 20, 127), continuation(ids[:i], 0, 127)),
                (
                    a.extend(answer[:i], answer[i : i + 7], 128),
                    b.extend(ids[:i], ids[i : i + 7], 128),
                ),
            ]:
                self.assertEqual([mapping[t] for t in earlier], new)

    def test_fifteen_matching_proposals_require_a_longer_anchor(self):
        prompt = list(range(60))
        _, longest = prompt_runs(prompt, prompt[10:30] + [999])
        self.assertEqual(longest, 14)
        # An initial copy of 21 could teach an edit. No certificate.
        with self.assertRaisesRegex(ValueError, "substitution"):
            prompt_runs(prompt, prompt[10:31] + [999])
        # Six matching tokens can include the end of the prompt.
        with self.assertRaisesRegex(ValueError, "substitution"):
            prompt_runs(prompt + prompt[4:10], prompt[10:25] + [999])
        with self.assertRaisesRegex(ValueError, "short prompts"):
            prompt_runs(list(range(128)), [10])

    def test_upper_bound_includes_actual_rounds_and_budget(self):
        classes = symbols(list(range(100, 115)), list(range(200, 200 + N)), 0)
        predicted = np.ones((N, 8), dtype=np.uint16)
        rounds = single_steps(N - 7)
        rounds[0] = 8, 8
        limits, _ = envelopes("code_high", classes, predicted, rounds)
        self.assertEqual(limits["recorded"][:3], [8, 1, 1])
        self.assertEqual(limits["ideal"][94:98], [2, 1, 1, 8])
        rounds[0] = 9, 9
        with self.assertRaisesRegex(ValueError, "escaped"):
            envelopes("code_high", classes, predicted, rounds[:-1])
        predicted[50, 7] = 2
        with self.assertRaisesRegex(ValueError, "prompt agreement"):
            envelopes("code_high", classes, predicted, single_steps(N))

    def test_unit_cost_matches_all_partitions(self):
        def brute(caps):
            return (
                0
                if not caps
                else 1 + min(brute(caps[k:]) for k in range(1, caps[0] + 1))
            )

        for caps in product(*(range(1, min(k, 3) + 1) for k in range(7, 0, -1))):
            path = fewest(caps)
            self.assertEqual(len(path), brute(caps))
            self.assertEqual(sum(path), len(caps))


if __name__ == "__main__":
    unittest.main()
