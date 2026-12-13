"""Exercise the MLX warehouse receipts, adapting the fixture in upstream 14e97a1."""

from copy import deepcopy
from hashlib import sha256
from io import StringIO
from types import SimpleNamespace
from functools import cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import sys
import unittest
from zlib import crc32

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
import compare_dispatch as check  # noqa: E402
import dispatch_work as work  # noqa: E402
from dispatch_suite import driver_hash  # noqa: E402
from dispatch_worker import monitor  # noqa: E402


class Fixture:
    lexer = re.compile(r"[A-Za-z]+|[0-9]{1,3}|[^A-Za-z0-9\s]|\n")

    @staticmethod
    @cache
    def symbol(value):
        return crc32(value.encode())

    def raw(self, text):
        return list(map(self.symbol, self.lexer.findall(text)))

    def count(self, text):
        return len(self.lexer.findall(text)) + 23


def record(item, ordinal):
    spec = item["case"]
    text = work.render(1, spec, item["pads"])
    # Recover the fields independently from the calibrated prompt.
    answer = dict(
        depot=int(re.match(r"Depot (\d+)\.", text)[1]),
        route=int(re.search(r"Current dispatch\. Route (\d+)\.", text)[1]),
        loads=[
            [int(a), int(b)]
            for a, b in re.findall(r"Package (\d+), quantity (\d+)\.", text)
        ],
    )
    sent = round(spec["offset"] * 1e9)
    prompt = item["prompt"]
    cached = work.D if spec["rev"] else 0
    start = sent + 10_000_000
    stop = start + (200_000_000 if cached else 3_000_000_000)
    steps = list(range(cached + 1024, prompt - 1, 1024)) + [prompt - 1]
    chunks = [
        [
            p,
            start + (stop - start) * i // len(steps),
            start + (stop - start) * (i + 1) // len(steps),
        ]
        for i, p in enumerate(steps)
    ]
    return dict(
        input_ids=work.sha(text),
        response_id=work.sha(str(ordinal) + text),
        answer=work.encode(answer),
        prompt=prompt,
        tokens=32,
        cached=cached,
        hidden_events=0,
        thinking=0,
        finish="stop",
        calls=False,
        sent=sent,
        headers=sent + 1000,
        prefill=start,
        chunks=chunks,
        events=[stop + 1000, stop + 2000],
        end=stop + 100_000_000,
    )


class DispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inputs = work.calibrate(Fixture(), 1)
        cls.meta = dict(model="qwen4", trial=1, inputs=inputs, driver=driver_hash())
        cls.arms = [
            [
                cls.meta,
                *[
                    dict(wave=i, rows=[record(item, arm) for item in wave])
                    for i, wave in enumerate(inputs)
                ],
            ]
            for arm in (0, 1)
        ]

    def test_archive_preserves_the_raw_and_rendered_input_hashes(self):
        records = self.arms[0]
        archived = check.archive(records)
        first = archived[0]["inputs"][0][0]
        original = records[0]["inputs"][0][0]["tokens_sha256"]
        self.assertEqual(first["raw_ids_sha256"], original)
        with TemporaryDirectory() as d:
            path = Path(d) / "trial.jsonl"
            path.write_text("".join(work.encode(row) + "\n" for row in archived))
            self.assertEqual(check.load(path), records)
            first["tokens_sha256"] = original
            path.write_text("".join(work.encode(row) + "\n" for row in archived))
            with self.assertRaisesRegex(ValueError, "ambiguous raw input digest"):
                check.load(path)

    def test_same_requests_as_upstream_fixture(self):
        # Canonical bodies from bench_dispatch.py at 14e97a1 using its
        # regex tokenizer, including the progress and stream settings.
        digest = sha256()
        for wave in self.meta["inputs"]:
            for item in wave:
                prompt = work.render(1, item["case"], item["pads"])
                digest.update(work.encode(work.chat("qwen4", prompt)).encode())
        self.assertEqual(
            digest.hexdigest(),
            "f44892f66b219335e8797b03f6fa4022bed064964d1284296e281a2d2918f544",
        )

    def test_separate_receipts_when_prefill_is_interrupted(self):
        def chunk(gen, n):
            gen.num_prefilled += n
            return n

        fake = SimpleNamespace(
            _start_prefill=lambda g: None,
            _prefill_chunk=chunk,
            _finish=lambda g, event: event,
        )
        output = StringIO()
        monitor(fake, output)

        def generation(n):
            return SimpleNamespace(
                num_prefilled=0,
                num_cached=0,
                request=SimpleNamespace(tokens=list(range(n + 1))),
            )

        a, b = generation(2100), generation(3)
        fake._start_prefill(a)
        self.assertEqual(fake._prefill_chunk(a, 1024), 1024)
        fake._start_prefill(b)
        fake._prefill_chunk(b, 3)
        self.assertEqual(fake._finish(b, event="first"), "first")
        fake._prefill_chunk(a, 1024)
        fake._prefill_chunk(a, 52)
        fake._finish(a, event="last")
        short, long = map(work.parse, output.getvalue().splitlines())
        self.assertEqual(short["input_ids"], work.sha(work.encode([0, 1, 2, 3])))
        self.assertEqual([n for n, _, _ in long["chunks"]], [1024, 2048, 2100])
        self.assertLessEqual(long["chunks"][0][2], short["chunks"][0][1])
        self.assertLessEqual(short["chunks"][0][2], long["chunks"][1][1])

    def test_shared_edits_and_mixed_scans(self):
        report = check.compare(*self.arms)
        self.assertEqual(report["quality"], dict(both_correct=38, identical_text=38))
        stats = report["candidate"]
        self.assertEqual((stats["prompt"], stats["cached"]), (820863, 33 * 20480))
        self.assertEqual(stats["edits"]["early_correct"], 6)
        self.assertEqual(stats["correct"], 38)
        self.assertEqual(stats["seconds"], round(3.11 + 9 * 0.31 + 2 * 3.11, 6))
        self.assertEqual(stats["correct_per_min"], round(38 * 60 / stats["seconds"], 3))

    def test_retain_wrong_answers_and_budget_stops(self):
        left, right = deepcopy(self.arms)
        for arm in (left, right):
            arm[2]["rows"][0]["answer"] = arm[1]["rows"][0]["answer"]
            arm[3]["rows"][0]["answer"] = '{"route":1,"route":2}'
        right[4]["rows"][0]["finish"] = "length"
        result = check.compare(left, right)
        self.assertEqual(result["quality"]["identical_wrong"], 2)
        self.assertEqual(result["quality"]["baseline_only"], 1)
        self.assertEqual(
            result["candidate"]["errors"],
            dict(prior_route=1, prior_quantity=1, malformed=1, length=1),
        )
        self.assertEqual(result["candidate"]["seconds"], result["baseline"]["seconds"])

    def test_reject_mixed_receipts(self):
        for key, value in (
            ("sent", 999_000_000),
            ("prefill", 0),
            ("cached", 0),
            ("events", [9, 8]),
            ("chunks", []),
        ):
            with self.subTest(key=key):
                left, right = deepcopy(self.arms)
                right[-1]["rows"][1][key] = value
                with self.assertRaises(ValueError):
                    check.compare(left, right)
        with self.assertRaisesRegex(ValueError, "reused stream"):
            check.compare(self.arms[0], self.arms[0])

    def test_aggregate_counts_the_pair_once(self):
        summary = check.aggregate([self.arms])
        self.assertEqual(summary["candidate"]["early"], 6)
        self.assertEqual(summary["baseline"]["correct"], 38)
        self.assertEqual(summary["median_ratio"], 1.0)
        self.assertEqual(summary["wins"], 0)
        with self.assertRaisesRegex(ValueError, "restart order"):
            check.aggregate([self.arms, self.arms])

    def test_grade_strict_types_and_stale_quantities(self):
        truth = work.expected(1, work.plan(1)[0][0])
        row = record(self.meta["inputs"][0][0], 0)
        for supplied in (
            dict(truth, route=True),
            dict(truth, extra=3),
            dict(truth, loads=[[1, 3.0], [4, 5]]),
        ):
            row["answer"] = json.dumps(supplied)
            self.assertEqual(work.mistakes(row, truth, None), ["schema"])


if __name__ == "__main__":
    unittest.main()
