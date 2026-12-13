"""Exhaust small forecast and budget problems without dynamic programming."""

from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_forecast_bytes import (  # noqa: E402
    median_budget,
    pooled_budget,
    upgrade_curve,
    verify_potential,
)


class ForecastBytesTests(unittest.TestCase):
    def test_every_partition_and_free_start(self):
        rng = Random(160)
        for n in range(1, 10):
            base = 2**36
            prices = [
                [base + rng.randrange(1, 30) for _ in range(rng.randint(1, n - i))]
                for i in range(n)
            ]
            recorded = [rng.randint(1, len(row)) for row in prices]

            def walk(i, k, c):
                if i == n:
                    yield k, c
                    return
                for w, value in enumerate(prices[i], 1):
                    yield from walk(i + w, k + int(w > recorded[i]), c + value)

            for free in range(n):
                paths = [
                    pair for start in range(free + 1) for pair in walk(start, 0, 0)
                ]
                expected = [
                    min(cost for k, cost in paths if k <= budget)
                    for budget in range(1 + n // 2)
                ]
                self.assertEqual(upgrade_curve(prices, recorded, free), expected)

    def test_inequality_and_attainment(self):
        prices = [[10, 11], [10]]
        base = [1, 1]
        verify_potential(prices, base, [[20, 11], [10, 10], [0, 0]])
        for bad in (10, 12):
            with self.assertRaises(ValueError):
                verify_potential(prices, base, [[20, bad], [10, 10], [0, 0]])
        for cost in (0, 2**63):
            with self.assertRaises(ValueError):
                upgrade_curve([[cost]], [1], 0)

    def test_budget_against_exhaustive_six_way_split(self):
        rng = Random(161)
        for _ in range(8):
            costs = [
                sorted(rng.choices(range(1, 10), k=3), reverse=True) for _ in range(6)
            ]
            rates = [[Fraction(12, t) for t in row] for row in costs]
            assignments = list(product(range(3), repeat=6))
            combos = []
            for counts in assignments:
                clock = sum(row[n] for row, n in zip(costs, counts, strict=True))
                rate = median(row[n] for row, n in zip(rates, counts, strict=True))
                combos.append((sum(counts), clock, rate))
            for allowance in (1, 12, 23, 31, 54):
                expected = min(
                    (n for n, c, _ in combos if c <= allowance), default=None
                )
                self.assertEqual(pooled_budget(costs, allowance), expected)
            for target in map(Fraction, ("1", "12/7", "5/2", "3", "6", "13")):
                expected = min((n for n, _, r in combos if r >= target), default=None)
                result = median_budget(rates, target)
                self.assertEqual(result[0] if result else None, expected)

    def test_three_upgrades_can_suffice_for_a_median(self):
        rates = [[Fraction(1), Fraction(3)]] * 6
        self.assertEqual(median_budget(rates, Fraction(2))[0], 3)
        self.assertEqual(median_budget(rates, Fraction(201, 100))[0], 4)
