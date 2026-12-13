"""Check the clocks and the evidence for the fresh worker comparison."""

from copy import deepcopy
from fractions import Fraction
from random import Random
from statistics import median
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
import compare_restarts as check  # noqa: E402
from restart_suite import digest, record  # noqa: E402


class RestartTests(unittest.TestCase):
    def setUp(self):
        self.cases = []
        rows = []
        for i in range(36):
            edit = i < 18
            start = i * 200
            answer = "whole file" if edit else "first answer"
            prompt = (51014 if edit else 921) if i % 18 == 0 else 0
            prompt = prompt - 17 * 40 if prompt else 40
            limit = 640 if edit else 384
            tokens = 500 if edit else 384
            row = record(
                dict(
                    case=str(i),
                    limit=limit,
                    effort="off",
                    start=start,
                    events=[start + 1, start + 2],
                    end=start + 101,
                    status=200,
                    stream_checked=True,
                    text=answer,
                    reasoning_chars=0,
                    finish="stop" if edit else "length",
                    usage=dict(
                        prompt_tokens=prompt,
                        completion_tokens=tokens,
                        total_tokens=prompt + tokens,
                        prompt_tokens_details=dict(cached_tokens=0),
                    ),
                ),
                [],
            )
            self.cases.append(
                (
                    str(i),
                    limit,
                    "off",
                    digest("[]"),
                    digest(answer) if edit else None,
                    prompt,
                    tokens if edit else None,
                )
            )
            rows.append(row)
        self.data = []
        for trial, order in enumerate(check.ORDERS, 1):
            runs = []
            for profile in order:
                records = deepcopy(rows)
                if profile != "original":
                    for r in records:
                        r["us"][-1] = r["us"][1] + 10000000
                runs.append(
                    dict(
                        profile=profile,
                        worker=check.ORIGINAL
                        if profile == "original"
                        else digest("candidate"),
                        override={"match_greedy": False} if profile == "fast" else {},
                        rows=records,
                    )
                )
            self.data.append(dict(trial=trial, runs=runs))

    def test_speed_and_output_are_separate(self):
        rows = self.data[0]["runs"][2]["rows"]
        rows[0]["answer_sha256"] = digest("wrong")
        rows[18].update(reasoning_chars=2, reasoning_sha256=digest("xx"))
        result = check.compare(self.data, self.cases)
        files = result["file"]["fast"]
        self.assertEqual(
            (files["above_10"], files["matching_above_10"], files["exact"]),
            (108, 107, 107),
        )
        self.assertAlmostEqual(files["gain"], 10)
        self.assertLess(files["wall_gain"], 10)
        self.assertEqual(result["new_text"]["fast"]["same_answer"], 108)
        self.assertEqual(result["new_text"]["fast"]["same_reasoning"], 107)

    def test_rounding_and_fastest_original_against_slowest_candidate(self):
        # The saved medians gain exactly 10x, but not after allowing for rounding.
        stats = check.compare(self.data, self.cases)["file"]["fast"]["across_orders"]
        self.assertEqual(stats["comparisons"], 648)
        self.assertEqual(stats["tasks_above_10"], 0)
        self.assertLess(stats["minimum_gain"], 10)
        # Leave ample margin on every paired run. The fastest control and
        # slowest candidate for one task occur in different launches.
        for trial in self.data:
            for run in trial["runs"]:
                if run["profile"] == "fast":
                    for r in run["rows"]:
                        r["us"][-1] = r["us"][1] + 7000000

        def adjust(trial, profile, i, us):
            run = next(
                r for r in self.data[trial - 1]["runs"] if r["profile"] == profile
            )
            r = run["rows"][i]
            r["us"][-1] = r["us"][1] + us
            return r

        adjust(1, "original", 8, 80000001)
        adjust(4, "fast", 8, 9999999)
        bad = adjust(5, "fast", 6, 7000000)
        bad["answer_sha256"] = digest("changed")
        result = check.compare(self.data, self.cases)["file"]["fast"]
        self.assertEqual(result["above_10"], 108)
        cross = result["across_orders"]
        self.assertEqual(cross["minimum_fraction"], "8")
        self.assertEqual(
            (cross["case"], cross["original_trial"], cross["candidate_trial"]),
            ("8", 1, 4),
        )
        self.assertEqual(cross["tasks_above_10"], 17)
        self.assertEqual(cross["identical_tasks_above_10"], 16)
        self.assertEqual(cross["correct_tasks_above_10"], 16)

    def test_table_separates_accuracy_and_rounds_the_strict_lower_bound_down(self):
        self.data[0]["runs"][2]["rows"][3]["answer_sha256"] = digest("bad")
        lines = check.table(check.compare(self.data, self.cases)).splitlines()
        self.assertEqual(len(lines), 8)
        self.assertTrue(
            lines[4].startswith("| Cold edits | Fast | 107/108 | 107/108 |")
        )
        self.assertIn("| 10.00× |", lines[4])
        self.assertTrue(lines[4].endswith("| 9.99× |"))
        self.assertTrue(lines[7].startswith("| New text | Fast | 108/108 | — |"))

    def test_restart_signs_use_six_orders_and_distinguish_the_two_clocks(self):
        stats = check.compare(self.data, self.cases)["file"]["fast"]
        self.assertEqual(
            stats["decode_vs_10"], dict(wins=0, losses=0, ties=6, sign_test_p=1)
        )
        self.assertEqual(
            stats["wall_vs_10"], dict(wins=0, losses=6, ties=0, sign_test_p=2 / 64)
        )
        for trial in self.data:
            for run in trial["runs"]:
                if run["profile"] == "fast":
                    for r in run["rows"]:
                        r["us"][-1] -= 1
        stats = check.compare(self.data, self.cases)["file"]["fast"]
        self.assertEqual(
            stats["decode_vs_10"], dict(wins=6, losses=0, ties=0, sign_test_p=2 / 64)
        )
        self.assertEqual(stats["wall_vs_10"]["losses"], 6)

    def test_pooled_wall_budget_charges_both_phases(self):
        original = [dict(us=[0, 1, 1000])]

        def budget(first, end):
            return check.wall_budget([dict(us=[0, first, end])], original)

        limited = budget(60, 140)
        self.assertEqual(limited["required_first_phase_gain"], 3)
        self.assertEqual(limited["required_after_first_gain"], 2)
        self.assertIsNone(budget(60, 160)["required_first_phase_gain"])
        self.assertIsNone(budget(101, 102)["required_after_first_gain"])
        self.assertEqual(budget(50, 100)["required_after_first_gain"], 1)
        self.assertEqual(budget(50, 90)["required_first_phase_gain"], 1)

    def test_median_phase_cut_can_change_middle_requests(self):
        # A different pair sets the median as the first phase gets cheaper.
        rows = [
            dict(us=[0, a, a + b]) for a, b in [(100, 1), (80, 20), (20, 82), (1, 103)]
        ]
        original = [dict(us=[0, 2, 710])] * 4
        self.assertEqual(check.median_budget(rows, original)["first_only"], "5/2")
        self.assertEqual(check.minimum_phase_gain([100], [0], 2000), 1)
        self.assertIsNone(check.minimum_phase_gain([100], [1], 2000))
        self.assertIsNone(check.minimum_phase_gain([110], [1], 2000))

    def test_median_bound_against_a_grid_including_ties_and_zero_wait(self):
        rng = Random(4452)
        for n in range(1, 9):
            for _ in range(20):
                a, b = [[rng.randrange(20) for _ in range(n)] for _ in range(2)]
                budget = rng.randrange(1, 600)
                answer = check.minimum_phase_gain(a, b, budget)
                probes = [Fraction(x, 3) for x in range(3, 36)]
                if answer and answer > 1:
                    probes.extend([answer, (answer * 999 + 1) / 1000])
                for gain in probes:
                    elapsed = median(
                        fixed + variable / gain
                        for fixed, variable in zip(a, b, strict=True)
                    )
                    self.assertEqual(
                        20 * elapsed <= budget, answer is not None and answer <= gain
                    )

    def test_rejects_missing_or_mismatched_runs(self):
        with self.assertRaises(ValueError):
            check.compare(self.data[1:], self.cases)
        for bad in (
            dict(cached=1),
            dict(us=[1, 3, 2, 5]),
            dict(case="another"),
            dict(prompt=0),
            dict(text="unexpected"),
        ):
            data = deepcopy(self.data)
            data[3]["runs"][1]["rows"][2].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check.compare(data, self.cases)
        self.data[-1]["runs"].reverse()
        with self.assertRaises(ValueError):
            check.compare(self.data, self.cases)

    def test_rejects_different_or_mislabeled_build(self):
        run = self.data[0]["runs"][2]
        run["worker"] = check.ORIGINAL
        with self.assertRaisesRegex(ValueError, "wrong engine"):
            check.compare(self.data, self.cases)
        run.update(worker=digest("candidate"), override={})
        with self.assertRaisesRegex(ValueError, "wrong override"):
            check.compare(self.data, self.cases)
