"""Audit the two worker builds and both request modes."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import check_submission_streams as s  # noqa: E402
from restart_suite import digest  # noqa: E402


class Pairs(unittest.TestCase):
    def setUp(self):
        self.new = digest("candidate")
        self.data = []
        for trial in range(1, 7):
            builds, modes = s.order(trial)
            jobs = list(s.expected_jobs(s.jobs(trial)))
            runs = []
            for name in builds:
                elapsed = 100 if name == "after" else 200
                groups = []
                for j, mode in enumerate(modes):
                    rows = []
                    for i, (key, limit, effort, prompt, answer, _, _) in enumerate(
                        jobs
                    ):
                        begin = (8 * j + i) * 300
                        rows.append(
                            dict(
                                case=key,
                                limit=limit,
                                effort=effort,
                                prompt_sha256=prompt,
                                answer_sha256=answer or digest(mode),
                                reasoning_sha256=digest(""),
                                reasoning_chars=0,
                                finish="stop" if answer else "length",
                                prompt=52,
                                cached=0,
                                tokens=1000 if answer else limit,
                                us=[
                                    begin,
                                    begin + 20,
                                    begin + 34,
                                    begin + 20 + elapsed,
                                ],
                            )
                        )
                    groups.append(
                        dict(mode=mode, options=dict(s.MODES[mode]), rows=rows)
                    )
                runs.append(
                    dict(
                        build=name,
                        worker=self.new if name == "after" else s.BEFORE,
                        groups=groups,
                    )
                )
            self.data.append(dict(trial=trial, driver=s.driver(), runs=runs))

    def test_clocks(self):
        result = s.compare(self.data, self.new)
        self.assertEqual(len(result), 4)
        for stats in result.values():
            self.assertEqual(stats["decode"]["median"], 2.0)
            self.assertAlmostEqual(stats["wall"]["median"], 220 / 120)
            self.assertEqual(stats["decode"]["wins"], 6)

    def test_changed_worker_or_reply(self):
        with self.assertRaises(ValueError):
            s.compare(self.data, self.new[:-1])
        with self.assertRaises(ValueError):
            s.compare(self.data[:-1], self.new)
        for k, v in (("answer_sha256", digest("wrong")), ("cached", 1), ("prompt", 49)):
            data = deepcopy(self.data)
            data[3]["runs"][0]["groups"][0]["rows"][2][k] = v
            with self.assertRaises(ValueError):
                s.compare(data, self.new)
        self.data[2]["runs"][1]["groups"][0]["options"] = {"match_greedy": True}
        with self.assertRaises(ValueError):
            s.compare(self.data, self.new)

    def test_order_and_overlap(self):
        data = deepcopy(self.data)
        data[-1]["runs"].reverse()
        with self.assertRaises(ValueError):
            s.compare(data, self.new)
        self.data[-1]["runs"][0]["groups"][1]["rows"][0]["us"][0] = 0
        with self.assertRaises(ValueError):
            s.compare(self.data, self.new)
