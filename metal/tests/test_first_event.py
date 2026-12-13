"""Exercise the client marker, work accounting and lower-bound witness."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_first_event import (
    CASES,
    N,
    augment,
    compare_clocks,
    divisible,
    segments,
    solve,
)  # noqa: E402
from first_event import Marker, Monitor  # noqa: E402


class PrefixTests(unittest.TestCase):
    def test_marker_delivered_during_call_counts_entire_block(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = SimpleNamespace(
                tokens=[],
                start=0,
                pending=None,
                generation=SimpleNamespace(max_tokens=6),
            )
            monitor = Monitor(root)
            marker = Marker(root, 0)

            def block(row, i, room, lookup):
                marker.set()
                row.verify = SimpleNamespace(width=5)
                return [2, 3, 4]

            def advance(row):
                if len(row.tokens) == 1:
                    out = monitor.observe_block(block)(row, 1, 5, False)
                else:
                    out = [0]
                row.tokens.extend(out)
                return out

            run = monitor.observe_advance(advance)
            for _ in range(4):
                run(row)
            steps = json.loads((root / "0.steps").read_bytes())
            self.assertEqual(
                [r[:5] for r in steps],
                [
                    [0, 1, 1, False, False],
                    [1, 5, 3, False, False],
                    [4, 1, 1, False, True],
                    [5, 1, 1, False, True],
                ],
            )
            with self.assertRaises(FileExistsError):
                marker.set()
            self.assertFalse(Marker(root, 1).path.exists())

    def setUp(self):
        self.row = dict(
            us=[0, 100, 300],
            steps=[
                [0, 1, 1, False, False, 60000],
                [1, 1, 1, True, False, 15000],
                [2, 1, 1, True, True, 5000],
                [3, 1, 1, False, True, 10000],
                [4, 128, 128, False, True, 45000],
                [132, 128, 124, False, True, 68000],
                [256, 128, 128, False, True, 54000],
            ],
        )

    def test_signal_during_lookahead(self):
        possible, aligned, parts = segments(self.row)
        self.assertEqual((possible, aligned), (3, 4))
        self.assertEqual(
            parts,
            [
                (0, 1, 60000),
                (1, 3, 30000),
                (4, 128, 45000),
                (132, 124, 68000),
                (256, 128, 54000),
            ],
        )

    def test_missing_work_marker_reversals_and_unfinished_pipelines(self):
        for i, j, bad in (
            (0, 4, True),
            (1, 1, 2),
            (2, 0, 1),
            (3, 4, False),
            (3, 3, True),
            (4, 2, 129),
            (4, 5, 0),
            (5, 5, 200000),
            (6, 3, True),
            (6, 2, 127),
        ):
            with self.subTest(i=i, j=j, bad=bad):
                row = deepcopy(self.row)
                row["steps"][i][j] = bad
                with self.assertRaises(ValueError):
                    segments(row)

    def test_fractional_limit_charges_a_fraction_of_the_final_operation(self):
        prices = {1: 7, 50: 200, 129: 387, 248: 992}
        costs, _ = solve(prices)
        for free in range(1, 384):
            left = 384 - free
            width, bound, rate, savings = divisible(prices, free, 10**9)
            self.assertEqual(width, 129)
            self.assertEqual(bound, left * 3)
            self.assertLessEqual(bound, costs[left])
            self.assertEqual(rate, Fraction(383 * 10**9, left * 3))
            self.assertEqual(savings, max(0, 1 - Fraction(383, left * 3)))
        # Exact divisibility, a tie at the target and a fractional nanosecond.
        self.assertEqual(costs[258], 774)
        self.assertEqual(divisible(prices, 126, Fraction(383 * 10**9, 774))[-1], 0)
        self.assertEqual(divisible({3: 10}, 383, 1)[1], Fraction(10, 3))
        for free in (0, True, 384):
            with self.assertRaises(ValueError):
                divisible(prices, free, 1)

    def test_forecast_steps_and_whole_replays_can_both_improve_the_bound(self):
        def case(t, replay):
            plan = dict(
                widths=[1] * N,
                cost_ns=N * t,
                potential=[t * i for i in range(N, -1, -1)],
                replay_ns=[replay + 1, replay, replay + 2],
            )
            return dict(
                reference=dict(answer="reference"),
                ns=[[t]] * N,
                perfect128=plan,
                perfect8=plan,
                recorded=plan,
                ideal=plan,
            )

        def table(t, replay):
            return dict(
                manifest=dict(device="M4"), cases={k: case(t, replay) for k in CASES}
            )

        first, second, forecast = table(5, 800), table(4, 900), table(3, 850)
        prices = {1: 4}
        self.assertEqual(augment(prices, [first, second], forecast), (6 * N, 144))
        self.assertEqual(prices, {1: 3, N: 800})
        costs, _ = solve(prices)
        self.assertEqual(costs[250], 750)
        self.assertEqual(costs[300], 800)
        self.assertEqual(divisible(prices, 8, 10**9)[0], N)
        for bad in (
            dict(cost_ns=N),
            dict(widths=[1] * (N - 1)),
            dict(replay_ns=[1, 0, 3]),
            dict(replay_ns=[1, 2]),
        ):
            wrong = deepcopy(forecast)
            wrong["cases"]["code_off"]["ideal"].update(bad)
            with self.subTest(bad=list(bad)), self.assertRaises(ValueError):
                augment({}, [first, second], wrong)
        forecast["manifest"]["device"] = "other"
        with self.assertRaisesRegex(ValueError, "different forecast"):
            augment({}, [first, second], forecast)

    def test_all_original_clocks_get_the_rounding_allowance(self):
        # 1000 ns per generated token. Give away four tokens for decode.
        clocks = [[0, 100, 3899]] * 107 + [[0, 100, 3999]]
        wall, decode = compare_clocks({128: 128000}, 4, clocks)
        self.assertEqual(wall["charged"], 384)
        self.assertEqual(wall["below_10"], 0)
        self.assertEqual(decode["median_ns"], 3800000)
        self.assertEqual(decode["fractional_gain"], 10)
        self.assertEqual(decode["slowest_gain"], Fraction(390, 38))
        self.assertEqual(decode["below_10"], 0)
        one_short = [[0, 100, 3898]] * 107 + clocks[-1:]
        _, decode = compare_clocks({128: 128000}, 4, one_short)
        self.assertEqual(decode["below_10"], 107)
        self.assertLess(decode["gain"], decode["fractional_gain"])

    def test_long_pipeline_can_be_reused_and_can_overrun(self):
        cost, paths = solve({1: 10, 5: 12, 131: 17}, n=384)
        self.assertEqual(cost[262], 34)
        self.assertEqual(cost[264], 46)
        self.assertEqual(cost[384], 51)
        self.assertEqual(paths[384], (131, 131, 131))
        for bad in ({}, {0: 2}, {384: 0}, {4: True}, {385: 2}):
            with self.assertRaises(ValueError):
                solve(bad)
