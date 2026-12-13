"""Compare the timing bounds with enumerations of all small partitions."""

from fractions import Fraction
import hashlib
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import check_serial_limit as serial  # noqa: E402


def partitions(rows, caps, start):
    if start == len(rows):
        yield 0
        return
    for w, cost in enumerate(rows[start][: caps[start]], 1):
        for rest in partitions(rows, caps, start + w):
            yield cost + rest


class BoundTests(unittest.TestCase):
    def test_faster_aggregate_blocks_can_win(self):
        # A set of shorter widths need not be cheapest for a shorter reply.
        self.assertEqual(serial.lengths([9, 14, 4], 4), [0, 9, 14, 4, 13])
        # Allow the first event to contain up to three tokens for free.
        # Only one free token is needed, the remaining three take 4 ns.
        self.assertEqual(
            serial.first_feasible([0, 9, 14, 4, 13], Fraction(750000000)), 1
        )
        self.assertEqual(
            serial.first_feasible([0, 9, 14, 4, 13], Fraction(750000001)), 4
        )

    def test_block_truncation_relaxes_strict_widths_including_final_block(self):
        self.assertEqual(serial.free_truncation([7, 8, 3, 5]), [3, 3, 3, 5])
        rng = Random(617)
        for _ in range(100):
            costs = [rng.randint(1, 100) for _ in range(4)]
            # Enumerate only full blocks, but allow the last one to
            # overshoot the required length by at most three.
            full = serial.lengths(costs, 14)
            partial = serial.lengths(serial.free_truncation(costs), 11)
            for n in range(1, 12):
                self.assertEqual(partial[n], min(full[n : n + 4]))
                self.assertLessEqual(partial[n], full[n])

    def test_timing_relaxation_against_every_partition(self):
        random = Random(813)
        for n in range(1, 10):
            for _ in range(50):
                rows = [
                    [random.randint(1, 100) for _ in range(min(5, n - i))]
                    for i in range(n)
                ]
                caps = [random.randint(1, len(row)) for row in rows]
                original = [min(partitions(rows, caps, i)) for i in range(n + 1)]
                library = serial.fastest(rows)
                relaxed = serial.lengths(library, n)
                full = [len(row) for row in rows]
                for free in range(n):
                    with self.subTest(n=n, free=free):
                        best = serial.cheapest(rows, caps, free)
                        self.assertEqual(best, min(original[: free + 1]))
                        value = serial.cheapest([library] * n, full, free)
                        self.assertEqual(value, min(relaxed[n - free :]))
                        self.assertLessEqual(value, best)
                if n > 1:
                    budget = random.randint(1, 150)
                    speed = serial.rate(n - 1, budget)
                    burst = serial.first_feasible(relaxed, speed)
                    possible = [
                        k
                        for k in range(1, n + 1)
                        if any(t <= budget for t in partitions([library] * n, full, k))
                    ]
                    self.assertEqual(burst, min(possible))

    def test_minimum_discount_matches_every_integer_price_change(self):
        rng = Random(827)
        for _ in range(100):
            n = rng.randint(1, 8)
            costs = [rng.randint(1, 20) for _ in range(4)]
            caps = [min(4, n - i) for i in range(n)]
            budget = Fraction(rng.randint(0, 200), 3)
            for amount in range(min(costs) + 1):
                prices = [min(costs[i:]) - amount for i in range(len(costs))]
                if min(partitions([prices] * n, caps, 0)) <= budget:
                    break
            self.assertEqual(serial.discount_threshold(costs, n, budget), amount)
        for bad in (([], 1, 0), ([1], 0, 0), ([2], 1, -1), ([0], 1, 1)):
            with self.assertRaises(ValueError):
                serial.discount_threshold(*bad)

    def test_which_files_were_measured(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = root / "metal/qwengine_mlx"
            driver = root / "benchmarks/metal"
            for part in (engine, driver):
                part.mkdir(parents=True)
            (engine / "z.metal").write_bytes(b"A")
            (engine / "b.py").write_bytes(b"B")
            (engine / "a.txt").write_bytes(b"C")
            (driver / "verify_wide.py").write_bytes(b"D")
            (driver / "verify_schedule.py").write_bytes(b"E")
            (driver / "traffic.py").write_bytes(b"F")
            manifest = {
                "engine_sha256": hashlib.sha256(b"b.pyBz.metalA").hexdigest(),
                "driver_sha256": hashlib.sha256(b"DEF").hexdigest(),
            }
            serial.check_source(manifest, root)
            (engine / "z.metal").write_bytes(b"a")
            with self.assertRaisesRegex(ValueError, "inference"):
                serial.check_source(manifest, root)
            (engine / "z.metal").write_bytes(b"A")
            (driver / "traffic.py").write_bytes(b"f")
            with self.assertRaisesRegex(ValueError, "measurement"):
                serial.check_source(manifest, root)

    def test_corrupt_edges_and_prefix(self):
        for bad in (0, -1, False, 0.6):
            with self.assertRaises(ValueError):
                serial.fastest([[1, bad]])
            with self.assertRaises(ValueError):
                serial.lengths([bad], 1)
        for free in (-1, 2):
            with self.assertRaises(ValueError):
                serial.cheapest([[2], [1]], [1, 1], free)
        with self.assertRaises(ValueError):
            serial.cheapest([[1, 2]], [2])
