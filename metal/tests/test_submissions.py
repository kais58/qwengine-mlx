"""Scheduling controls for the isolated layer and buffer comparison."""

from collections import Counter
from itertools import permutations
from pathlib import Path
import sys
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import check_submissions as c  # noqa: E402


class Block:
    def __call__(self, value):
        return value + 1


class SubmissionTests(unittest.TestCase):
    def test_layer_scope(self):
        submitted = []
        base = Block.__call__
        with c.submit(Block, 8, 2, submitted.append):
            for i in range(80):
                self.assertEqual(Block()(i), i + 1)
        self.assertEqual(submitted, list(range(8, 81, 8)))
        self.assertIs(Block.__call__, base)
        with self.assertRaises(RuntimeError):
            with c.submit(Block, 4, 1, submitted.append):
                Block()(1)
        self.assertIs(Block.__call__, base)
        with self.assertRaises(ValueError):
            with c.submit(Block, 4, 1, submitted.append):
                raise ValueError()
        self.assertIs(Block.__call__, base)

    def test_schedule(self):
        for variants in (c.SUBMIT, c.BUFFERS):
            warm, *rows = c.order(variants, 1234)
            self.assertEqual(warm[0], "base")
            for col in zip(*rows, strict=True):
                self.assertCountEqual(col, variants.keys())
            self.assertEqual(
                Counter(pair for row in rows for pair in zip(row, row[1:])),
                Counter(permutations(variants, 2)),
            )
        self.assertEqual(c.limits("match", 4, 0, 0), {c.OPS: 220, c.MB: 320})
        self.assertEqual(c.limits("single", 4, 0, 0), {c.OPS: 600, c.MB: 1024})
        self.assertEqual(c.limits("batch", 0, 0, 512), {c.MB: 512})
        self.assertEqual(c.limits("prefill", 2, 0, 0), {})

    def test_bit_checks(self):
        a = mx.array([0.0, 1.0], dtype=mx.bfloat16)
        b = mx.array([-0.0, 1.0], dtype=mx.bfloat16)
        self.assertEqual(
            c.compare([mx.array(7), None, 3, a], [mx.array(7), None, 3, a]), 2
        )
        for bad in (b, a[None], a.astype(mx.float16), None):
            with self.assertRaises(ValueError):
                c.compare([a], [bad])
        with self.assertRaises(ValueError):
            c.compare([a], [a, a])

    def test_summary(self):
        config = c.SERIAL[0]
        labels = list(c.SUBMIT)
        record = dict(
            driver=c.identity(),
            engine="worker",
            config=config,
            defaults={c.OPS: 50, c.MB: 50},
            arrays=140,
            settings={k: [v[0], c.limits("single", *v)] for k, v in c.SUBMIT.items()},
            output=config[3] * 248320,
            records=[
                dict(
                    order=row,
                    ns=dict.fromkeys(labels, 200),
                    peak=dict.fromkeys(labels, 40 * 1024**3),
                )
                for row in list(c.order(c.SUBMIT, 24383))[1:]
            ],
        )
        for r in record["records"]:
            r["ns"]["base"] = 300
        result = c.describe(record, config, 0, "worker")
        self.assertEqual(result["rates"]["every4"], 1.5)
        self.assertEqual(result["wins"]["every4"], 6)
        record["records"][0]["order"].reverse()
        with self.assertRaises(ValueError):
            c.describe(record, config, 0, "worker")
        record["records"][0]["order"].reverse()
        record["records"][0]["peak"]["base"] = 48 * 1024**3
        with self.assertRaises(ValueError):
            c.describe(record, config, 0, "worker")
        record["records"].clear()
        with self.assertRaises(ValueError):
            c.describe(record, config, 0, "worker")
