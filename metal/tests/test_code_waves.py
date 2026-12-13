"""The concurrent code check charges every client from one common release."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import code_waves as driver  # noqa: E402
import compare_code_waves as cc  # noqa: E402
from suite import Run, msg  # noqa: E402


def wave(width, scale=1):
    rows = []
    for i, prompt in enumerate(driver.prompts(width), 1):
        size = 58 + len(str(i))
        rows.append(
            dict(
                input_sha256=cc.digest(prompt),
                text_sha256=cc.digest(str(i)),
                reasoning_sha256=cc.digest(""),
                answer_chars=900,
                reasoning_chars=0,
                prompt=size,
                cached=0,
                tokens=384,
                total=size + 384,
                finish="length",
                start_us=i,
                events_us=[50 * scale, (150 + i) * scale],
                elapsed_us=(200 + i) * scale,
                answer_us=50 * scale,
            )
        )
    return rows


def trials():
    return [
        dict(
            trial=i,
            driver=driver.driver(),
            runs=[
                dict(
                    profile=name,
                    worker=cc.ORIGINAL if name == "original" else "3" * 64,
                    groups=[
                        wave(n, 2 if name == "original" else 1) for n in cc.CLIENTS
                    ],
                )
                for name in order
            ],
        )
        for i, order in enumerate(cc.ORDERS, 1)
    ]


class WaveTests(unittest.TestCase):
    def test_prompts_temperature_and_effort(self):
        client = object.__new__(driver.Code)
        client.args = None
        self.assertEqual(driver.prompts(32)[31], "Project 32. " + driver.TASKS["code"])
        with patch.object(Run, "chat", return_value={"text": "print(10)"}) as chat:
            client.chat(
                "case", msg("example"), 384, effort="low", temperature=0, barrier="sync"
            )
            self.assertEqual(
                chat.call_args.kwargs, dict(effort="off", temperature=0, barrier="sync")
            )

    def test_interval_from_barrier_through_last_end(self):
        groups = [wave(3), wave(8)]
        result = cc.stats(groups)
        self.assertAlmostEqual(result["pooled"], 11 * 384 * 1e6 / (203 + 208))
        self.assertEqual(result["longest_ms"], 0.108)
        self.assertEqual(result["first_p95_ms"], 0.05)
        self.assertGreater(result["through_last_event"], result["decode"])

    def test_checks_coverage_and_reports_cache_and_answer_differences(self):
        data = trials()
        row = data[0]["runs"][1]["groups"][1][0]
        row.update(cached=58, text_sha256=cc.digest("other"))
        sections = cc.compare(data, "3" * 64)
        item = sections["all"]["batch"]
        self.assertEqual(item["replies"], 540)
        self.assertEqual(item["hits"], 1)
        self.assertEqual(item["same"], 539)
        self.assertEqual(item["matched_cache"], 539)
        self.assertEqual(item["paired_gain"], 2)
        self.assertEqual(item["repeated"]["pairs"], 15 * 90)
        self.assertEqual(item["repeated"]["same"], 15 * 90 - 5)
        self.assertEqual(item["repeated"]["both_cold"], 15 * 90 - 5)
        self.assertEqual(item["repeated"]["same_cold"], 15 * 90 - 5)
        self.assertEqual(item["p"], 2 / 64)
        self.assertIn("539/540", cc.table(sections))
        data[-1]["runs"].reverse()
        with self.assertRaises(ValueError):
            cc.compare(data, "3" * 64)

    def test_paired_code_and_cache_are_independent(self):
        left, right = wave(4), wave(4)
        left[1]["cached"] = right[1]["cached"] = 58
        right[2]["cached"] = 58
        for row in right[1:]:
            row["text_sha256"] = cc.digest("changed")
        self.assertEqual(
            cc.agreements([(left, right)]),
            dict(
                pairs=4,
                same=1,
                matched_cache=3,
                same_with_matched_cache=1,
                both_cold=2,
                same_cold=1,
            ),
        )
        with self.assertRaises(ValueError):
            cc.agreements([(right, list(reversed(left)))])

    def test_bad_overlap_receipt_or_cache(self):
        base = wave(2)
        for values in (
            dict(reasoning_chars=1),
            dict(answer_chars=0),
            dict(events_us=[100, 80]),
            dict(finish="stop"),
            dict(tokens=383, total=442),
            dict(cached=59),
            dict(input_sha256=cc.digest("wrong")),
            dict(start_us=202, events_us=[212, 230], answer_us=212, elapsed_us=300),
        ):
            with self.subTest(values=values):
                data = deepcopy(base)
                data[1].update(values)
                with self.assertRaises(ValueError):
                    cc.check(data)
        first = trials()[0]["runs"][0]
        first["groups"][0][0]["cached"] = 1
        with self.assertRaises(ValueError):
            cc.run(first, "original", "3" * 64)
