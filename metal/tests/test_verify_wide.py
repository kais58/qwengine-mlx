"""Offline coverage and corruption tests for the wide verifier timing study."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import verify_wide as wide  # noqa: E402


class SweepTests(unittest.TestCase):
    def test_every_eligible_width(self):
        blocks = positions = 0
        for index, case in enumerate(wide.CASES):
            limits = wide.capacities(case, wide.WIDTH)
            for offset, cap in enumerate(limits):
                order = wide.widths(index, offset, cap)
                self.assertEqual(sorted(order), list(range(1, cap + 1)))
                self.assertEqual(order[-1], 1)
                blocks += len(order)
                positions += sum(order)
                self.assertLessEqual(offset + cap, 384)
                if case.endswith("_high"):
                    if offset < 96:
                        self.assertLessEqual(offset + cap, 96)
                    elif offset == 96:
                        self.assertEqual(cap, 1)
        self.assertEqual((blocks, positions), (222867, 12881571))

    def test_proof_checks_even_unused_prefixes(self):
        costs = [[6, 3, 7], [6, 3], [6]]
        caps = [3, 2, 1]
        certificate = wide.plan(costs, caps)
        certificate["replay_ns"] = [7, 8, 9]
        wide.check_plan(costs, caps, certificate)
        self.assertEqual(certificate["widths"], [3])
        for field, index, value in (
            ("potential", 1, 2),
            ("widths", 0, 4),
            ("replay_ns", -1, 0),
        ):
            broken = deepcopy(certificate)
            broken[field][index] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                wide.check_plan(costs, caps, broken)
        for bad in ([1, 2], [1, True, 2], [1, 0, 2], [1, -1, 2], [1, 1.5, 2]):
            with self.assertRaises(ValueError):
                wide.check_row(bad, 3)

    def test_clones_keep_the_anchor_intact_and_resume_skips_measured_blocks(self):
        calls = []

        def new_row():
            return SimpleNamespace(cache=[SimpleNamespace(state=0)], tokens=[])

        def fake(row, tokens, i, w):
            calls.append((i, w))
            self.assertEqual(row.tokens, tokens[:i])
            self.assertEqual(row.cache[0].state, i)
            row.cache[0].state += w
            return 10 * i + w

        with TemporaryDirectory() as directory, patch.object(wide, "timed", fake):
            path = Path(directory)
            args = (wide.CASES[0], new_row, [8, 9, 10], [3, 2, 1], path)
            with patch("mlx.core.eval"), patch("builtins.print"):
                self.assertIsNone(wide.collect(*args, 0))
                self.assertEqual(calls, [])
                expected = [[1, 2, 3], [11, 12], [21]]
                self.assertEqual(wide.collect(*args, float("inf")), expected)
                self.assertEqual(len(calls), 6)
                calls.clear()
                last = path / "code_off-002.json"
                last.unlink()
                self.assertEqual(wide.collect(*args, float("inf")), expected)
                self.assertEqual(calls, [(0, 1), (1, 1), (2, 1)])
                last.write_text(json.dumps(dict(case="code_off", offset=1, ns=[21])))
                with self.assertRaises(ValueError):
                    wide.collect(*args, float("inf"))
