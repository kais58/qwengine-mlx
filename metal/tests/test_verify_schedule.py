"""Check the controlled verifier sweep independently of model hardware."""

import copy
from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
from verify_schedule import CASES, MAX_WIDTH, N, capacities, certify, plan, sweep  # noqa: E402


class ScheduleTests(unittest.TestCase):
    def test_each_feasible_edge_once(self):
        for case in CASES:
            caps = capacities(case)
            expected = {(i, w) for i, cap in enumerate(caps) for w in range(1, cap + 1)}
            covered = []
            for width in range(1, MAX_WIDTH + 1):
                for phase in range(width):
                    i = 0
                    for take in sweep(caps, width, phase):
                        self.assertLessEqual(take, caps[i])
                        if take == width:
                            covered.append((i, width))
                        i += take
                    self.assertEqual(i, N)
            self.assertEqual(len(covered), len(expected))
            self.assertEqual(set(covered), expected)
            if case.endswith("_high"):
                self.assertEqual(caps[95:98], [1, 1, 8])

    def test_all_short_partitions_and_bad_certificates(self):
        costs = [[4, 9, 6], [3, 5, 10], [3, 7, 9], [8, 1, 9], [6, 4, 0], [2, 0, 0]]
        n = len(costs)
        for caps in ([3, 3, 3, 3, 2, 1], [2, 3, 3, 1, 2, 1], [1] * 6):
            got = plan(costs, caps)
            certify(costs, caps, got)
            times = []
            for cuts in range(n):
                for split in combinations(range(1, n), cuts):
                    pairs = list(zip((0, *split), (*split, n), strict=True))
                    if all(j - i <= caps[i] for i, j in pairs):
                        times.append(sum(costs[i][j - i - 1] for i, j in pairs))
            self.assertEqual(got["cost_ns"], min(times))
            for field in ("potential", "widths"):
                broken = copy.deepcopy(got)
                broken[field][1] = 1000
                with self.assertRaises(ValueError):
                    certify(costs, caps, broken)
