"""Check the standard-library verifier against exhaustive small schedules."""

from copy import deepcopy
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from tempfile import TemporaryDirectory
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_ceiling import mix, reference, verify_path  # noqa: E402
from replay_wide import POLICIES, read_replays, sequence  # noqa: E402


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

    def test_replay_keeps_each_clock_attached_to_its_measured_width(self):
        record = dict(ns=[[100] * min(128, 384 - i) for i in range(384)])
        for policy, width in zip(POLICIES, (128, 8, 2), strict=True):
            n = 384 // width
            record[policy] = dict(widths=[width] * n, cost_ns=100 * n)
        steps = []
        for i, key, mode in sequence():
            times = [77 if mode == "clone" else 81] * len(record[key]["widths"])
            steps.append(
                dict(pair=i, policy=key, mode=mode, ns=times, wall_ns=sum(times) + 2)
            )
        self.assertEqual(len(steps), 36)
        with TemporaryDirectory() as td, redirect_stdout(StringIO()):
            table, path = Path(td) / "table", Path(td) / "replays"
            table.write_bytes(
                gzip.compress(json.dumps(dict(cases={"x": record})).encode())
            )

            def check(data):
                run = dict(
                    sweep_sha256=sha256(table.read_bytes()).hexdigest(),
                    cases={"x": data},
                )
                path.write_bytes(gzip.compress(json.dumps(run).encode()))
                prices = [90] * 128
                self.assertEqual(read_replays(table, path, prices), 12 * (3 + 48 + 192))
                self.assertEqual(
                    [n + 1 for n, x in enumerate(prices) if x == 77], [2, 8, 128]
                )

            check(steps)
            for invalid in (
                dict(wall_ns=2),
                dict(ns=[3, 4]),
                dict(pair=2),
                dict(mode="clone"),
            ):
                wrong = deepcopy(steps)
                wrong[0].update(invalid)
                with self.assertRaises(ValueError):
                    check(wrong)

    def test_reference_from_original_client_timestamps(self):
        self.assertIsInstance(reference(), Fraction)
        self.assertEqual(round(float(10 * reference()), 6), 1023.333645)


if __name__ == "__main__":
    unittest.main()
