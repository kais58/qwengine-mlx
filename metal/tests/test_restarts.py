"""Check the clocks and the evidence for the fresh worker comparison."""

from copy import deepcopy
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
