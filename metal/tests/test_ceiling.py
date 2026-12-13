"""Check the standard-library verifier against exhaustive small schedules."""

from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_ceiling import mix, reference, verify_path  # noqa: E402


def paths(prices, count):
    if count <= 0:
        yield 0
    else:
        for w, elapsed in enumerate(prices, 1):
            for more in paths(prices, count - w):
                yield elapsed + more


class CeilingTests(unittest.TestCase):
    def test_may_overrun_and_drop_any_extra(self):
        for prices in product([1, 4, 11], repeat=3):
            costs, take = mix(prices, 8)
            for n, ns in enumerate(costs):
                self.assertEqual(ns, min(paths(prices, n)))
                observed = 0
                while n > 0:
                    w = take[n]
                    self.assertIn(w, [1, 2, 3])
                    observed += prices[w - 1]
                    n -= w
                self.assertEqual(ns, observed)

    def test_reject_changed_price_path_or_skipped_potential(self):
        rows = [[4, 5, 8], [4, 3], [4]]
        entry = dict(cost_ns=7, potential=[7, 3, 4, 0], widths=[1, 2])
        self.assertEqual(verify_path(rows, entry), 7)
        for change in ("price", "width", "suffix", "endpoint"):
            r, e = deepcopy(rows), deepcopy(entry)
            if change == "price":
                r[0][2] = 6
            if change == "width":
                e["widths"] = [3]
            if change == "suffix":
                e["potential"][2] += 1
            if change == "endpoint":
                e["potential"][-1] += 1
            with self.assertRaises(ValueError):
                verify_path(r, e)

    def test_reference_from_original_client_timestamps(self):
        self.assertIsInstance(reference(), Fraction)
        self.assertEqual(round(float(10 * reference()), 6), 1023.333645)


if __name__ == "__main__":
    unittest.main()
