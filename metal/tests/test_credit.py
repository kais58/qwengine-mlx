"""Exercise exact crossover checks, including ties and zero lower bounds."""

from fractions import Fraction
from pathlib import Path
from random import Random
from statistics import median
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
from check_credit import Trace, median_fits  # noqa: E402
from check_serial_limit import threshold  # noqa: E402


class CreditTests(unittest.TestCase):
    def test_threshold_includes_endpoints_and_rejects_infeasible_upper_bound(self):
        for high in range(25):
            for value in range(high + 1):
                self.assertEqual(threshold(high, lambda x: x >= value), value)
            with self.assertRaises(ValueError):
                threshold(high, lambda x: x > high)

    def test_median_of_rates_uses_exact_rationals(self):
        rng = Random(13)
        for _ in range(100):
            sizes = [rng.randrange(1, 10**12) for _ in range(6)]
            rate = median(Fraction(383 * 546 * 10**9, s) for s in sizes)
            self.assertTrue(median_fits(sizes, rate, 383, 546 * 10**9))
            self.assertFalse(
                median_fits(sizes, rate + Fraction(1, 10**20), 383, 546 * 10**9)
            )
        self.assertTrue(median_fits([9, 0, 0, 8, 7, 0], 10**20, 1, 1))
        self.assertFalse(median_fits([9, 0, 0, 8, 7, 1], 1, 1, 1))
        for bad in ([], [1] * 7, [1, 1, 1, -1, 1, 1]):
            with self.assertRaises(ValueError):
                median_fits(bad, 1, 1, 1)

    def test_paid_credits_and_free_tokens_are_monotone_across_plan_changes(self):
        sample = Trace([1, 2, 2, 1], [{0}, {1}, {1}, {0}], [2, 3, 2, 1], [1, 1, 2, 1])
        for draft in (0, 8, 20):
            sizes = [
                [sample.cost(10, 3, draft, c, f, verify=True) for c in range(14)]
                for f in range(4)
            ]
            for row in sizes:
                self.assertEqual(row, sorted(row, reverse=True))
                self.assertEqual(row[-1], 0)
            for col in zip(*sizes, strict=True):
                self.assertEqual(list(col), sorted(col, reverse=True))
            # With the last two tokens left the free lookup covers the pair.
            self.assertEqual(sizes[2][0], 16)
            self.assertEqual(sizes[3][0], 13)
            self.assertEqual(sizes[1][0], min(16 + draft, 13 + 16))
