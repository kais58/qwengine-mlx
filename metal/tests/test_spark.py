"""Regression tests for the public client's actual reply checks."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
import compare_spark as check  # noqa: E402
import spark_suite as spark  # noqa: E402


def row(case, text="", calls=()):
    def stream(lines, model, limit, on_text):
        on_text(text, "")
        return (
            "tool_calls" if calls else "stop",
            dict(
                prompt_tokens=43135,
                completion_tokens=32,
                prompt_tokens_details={"cached_tokens": 0},
            ),
            calls,
        )

    with patch.object(spark, "read_chat_stream", stream):
        return spark.record(case, b'{"max_tokens":384}', [])


class SparkTests(unittest.TestCase):
    def test_only_the_pinned_client_runs(self):
        with self.assertRaisesRegex(ValueError, "unexpected public client"):
            spark.invoke(Path(__file__), 1)
        self.assertEqual(spark.order(1), spark.order(2)[::-1])

    def test_substrings_are_not_a_retrieval(self):
        self.assertFalse(row("followup", "module_077 has capacity 2333")["numbers"])
        self.assertFalse(row("cold", "3438 and 182")["numbers"])
        self.assertTrue(row("cold", "capacity **3438**, ttl_s = 82.")["numbers"])
        self.assertTrue(row("followup", "2333 and 77")["numbers"])
        self.assertTrue(row("wrapper", "Checked turn 1: ...")["placeholder"])

    def test_tool_ids_are_not_part_of_agreement(self):
        def city(name, id_):
            return row(
                "weather",
                calls=[
                    dict(
                        id=id_,
                        function=dict(
                            name="get_weather", arguments=json.dumps({"city": name})
                        ),
                    )
                ],
            )

        a, b = city("Seattle", "first"), city("Seattle", "second")
        self.assertEqual(a, b)
        self.assertTrue(a["seattle"])
        self.assertFalse(city("Portland", "third")["seattle"])
        self.assertNotIn("Seattle", json.dumps(a))

    def test_concurrency_uses_total_wall_time(self):
        s = {
            "long_cold": dict(prompt_tokens=43135, ttft_s=17.8),
            "long_warm": [dict(ttft_s=0.2), dict(ttft_s=0.3)],
        }
        for mode in ("c1_nothink", "c1_think"):
            s[mode] = dict(runs=[120.0, 130.0], median_tps=125.0)
        for n in (2, 4):
            s[f"c{n}_nothink"] = dict(
                n=n,
                total_tokens=512 * n,
                wall_s=5.12 * n,
                agg_tps=100.0,
                per_stream=[222.0] * n,
            )
        run = dict(summary=s)
        self.assertEqual(check.metrics(run)[:4], [125, 125, 100, 100])
        s["c4_nothink"]["agg_tps"] = 222.0
        with self.assertRaisesRegex(ValueError, "aggregate throughput"):
            check.metrics(run)
