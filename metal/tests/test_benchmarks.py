"""The speed report must not silently include unequal or failed work."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
from compare_speed import read, report  # noqa: E402
from suite import Run  # noqa: E402
from edit_variants import OverrideCheck  # noqa: E402


def sample():
    text = "```python\nvalue = 1\n```"
    digest = hashlib.sha256(text.encode()).hexdigest()
    return dict(
        case="source/example",
        status=200,
        limit=128,
        effort="off",
        usage=dict(
            prompt_tokens=43,
            completion_tokens=9,
            total_tokens=52,
            prompt_tokens_details={"cached_tokens": 0},
        ),
        start=0,
        events=[1, 1.2, 1.3],
        end=1.4,
        finish="stop",
        text=text,
        correct=True,
        expected_sha256=digest,
        actual_sha256=digest,
    )


class BenchmarkTests(unittest.TestCase):
    def load(self, *rows):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return read([path])

    def test_distinct_batches_do_not_reuse_prompts(self):
        class Recorder(Run):
            def wave(self, prefix, count, fn):
                for index in range(count):
                    fn(f"{prefix}/{index}", index, marker)

            def chat(self, case, messages, limit, *, barrier=None):
                if case != "distinct/warmup":
                    calls.append((case, messages[0]["content"], limit, barrier))

        marker, calls = object(), []
        Recorder.__new__(Recorder).distinct()
        self.assertEqual(len(calls), 201)
        self.assertEqual(len({c[0] for c in calls}), len(calls))
        self.assertEqual(len({c[1] for c in calls}), len(calls))
        self.assertTrue(all(c[2:] == (128, marker) for c in calls))

    def test_edit_override_never_spills_into_the_next_workload(self):
        # No git history required for the unit suite.
        source = [("example", [], "expected")]
        run = OverrideCheck.__new__(OverrideCheck)
        with (
            patch("edit_suite.source_cases", return_value=source),
            patch.object(Run, "chat", autospec=True) as chat,
        ):
            run.exercise(Path("."))
        calls = [(call.args[1], call.kwargs) for call in chat.call_args_list]
        self.assertEqual(len(calls), 2 + 12 + 18 + 4)
        for case, options in calls:
            if case.startswith("decode/"):
                self.assertNotIn("match_greedy", options)
            else:
                self.assertIs(options["match_greedy"], False)

    def test_includes_stream_termination(self):
        a = self.load(sample())
        b = self.load({**sample(), "events": [1, 1.1], "end": 1.2})
        r = report(a, b)["groups"]["cold_edits"]
        self.assertAlmostEqual(r["before"]["median_decode_tps"], 20)
        self.assertAlmostEqual(r["decode_speedup"], 2)
        self.assertAlmostEqual(r["request_speedup"], 1.4 / 1.2)

    def test_rejects_unmatched_or_invalid_data(self):
        r = sample()
        a = self.load(r)
        with self.assertRaises(ValueError):
            self.load(r, r)
        with self.assertRaises(ValueError):
            report(a, {})
        with self.assertRaises(ValueError):
            report(a, self.load({**r, "limit": 64}))
        for bad in (
            dict(text="incorrect"),
            dict(finish="length"),
            dict(events=[1.2, 1.1]),
            dict(end=float("nan")),
            dict(usage={**r["usage"], "total_tokens": 45}),
            dict(usage={**r["usage"], "prompt_tokens_details": {"cached_tokens": 12}}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load({**r, **bad})
