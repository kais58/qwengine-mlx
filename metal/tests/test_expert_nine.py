"""Compare the ninth expert with independent Q4 projections."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import expert_nine as joint  # noqa: E402
from check_submissions import compare  # noqa: E402


def projections(count):
    def layer(rows, cols):
        shape = (rows, cols) if count == 0 else (count, rows, cols)
        x = mx.random.normal(shape, dtype=mx.bfloat16) * 0.025
        w, s, b = mx.quantize(x, bits=4, group_size=64)
        return SimpleNamespace(weight=w, scales=s, biases=b)

    return SimpleNamespace(
        up_proj=layer(512, 2048),
        gate_proj=layer(512, 2048),
        down_proj=layer(2048, 512),
    )


def check(width, routed, dense):
    p = joint.qmv
    x = mx.random.normal((1, width, 2048), dtype=mx.bfloat16)
    # Both repeated and changing routes, including long runs of one expert.
    offsets = mx.arange(width, dtype=mx.uint32)[:, None] % 4
    ids = (
        mx.where(mx.arange(8)[None, :] < 4, mx.array(0, mx.uint32), offsets)
        + mx.arange(8, dtype=mx.uint32)[None, :]
    )
    ids = ids[None]
    group = p.compact_groups(ids) if width >= 64 else p.peer_groups(ids)
    hidden = p.project(routed.gate_proj, x, group, up=routed.up_proj)
    switched = p.project(routed.down_proj, hidden, group)
    shared = p.project(dense.down_proj, p.project(dense.gate_proj, x, up=dense.up_proj))
    return compare([switched, shared], joint.both(x, ids, routed, dense))


class Experts(unittest.TestCase):
    def test_report_and_schedule(self):
        import check_expert_nine as c

        def row(width):
            n = c.blocks(width)
            records = []
            for order in c.schedule(width, True):
                values = {}
                for key in order:
                    count = n * 500 if key in ("both", "reuse") else 0
                    values[key] = dict(
                        ns=n * 100, peak=400, calls=count, hits=count // 5
                    )
                records.append(values)
            return dict(
                engine="test",
                driver=c.driver(),
                width=width,
                blocks=n,
                logits=n * width * 248320,
                arrays=102,
                layers=[0] * 40,
                records=records,
            )

        items = [row(w) for w in c.WIDTHS]
        self.assertEqual(c.report(items, "test").count("1.000× (0/8)"), 16)
        items[-1]["records"][0]["both"]["hits"] = 0
        with self.assertRaises(ValueError):
            c.report(items, "test")
        items = [row(w) for w in c.WIDTHS]
        items[0]["records"][1] = {}
        with self.assertRaises(ValueError):
            c.report(items, "test")
        items = [row(w) for w in c.WIDTHS]
        items[0]["layers"][1] = 1
        with self.assertRaises(ValueError):
            c.report(items, "test")
        for rec in items[0]["records"]:
            del rec["nine"]
        self.assertIn("| 1 | 1 |", c.report(items, "test"))

    def test_identical_math(self):
        mx.random.seed(1697)
        routed = projections(11)
        dense = projections(0)
        for width in (1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 65, 127, 128):
            with self.subTest(width=width):
                self.assertEqual(check(width, routed, dense), 2)

    def test_shape(self):
        with self.assertRaises(ValueError):
            joint.project(mx.zeros((1, 4, 2048)), mx.zeros((3, 6)), 4, None, None)

    def test_reuse_by_object(self):
        calls = []
        memo = joint.Prepared(lambda x: calls.append(x) or [len(calls)])
        a, b = [3], [3]
        self.assertIs(memo(a), memo(a))
        self.assertNotEqual(memo(a), memo(b))
        self.assertEqual(memo(a), [3])
        memo.clear()
        self.assertEqual(memo(a), [4])
        self.assertEqual((memo.calls, memo.hits), (6, 2))
