"""Check the offline shared-document reader, scalar comparison and grading."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import branch_decode as b  # noqa: E402
import check_inventory as v  # noqa: E402


class Next:
    """A toy model that uses the sum of the first private token and last ID."""

    def make_cache(self):
        return [SimpleNamespace(state=mx.zeros((1, 1), mx.int32))]

    def model(self, x, cache):
        cache[0].state = cache[0].state + mx.sum(x, axis=1, keepdims=True)

    def __call__(self, x, cache):
        y = cache[0].state + x
        return (mx.arange(12) == y[..., None]).astype(mx.bfloat16)


def sample(n):
    pairs = list(v.inventory(n))
    results = [
        dict(tokens=6, ids="ab" * 32, finish="stop", text=v.text_hash(label))
        for _, label in pairs
    ]
    return dict(
        trial=n,
        driver=v.driver(),
        engine="now",
        prompts=v.digest([p for p, _ in pairs]),
        ids="ef" * 32,
        length=v.LENGTH,
        max_new=v.MAX_NEW,
        readings={
            key: dict(
                answers=deepcopy(results),
                shared=v.EXPECTED[key],
                prefill_ns=100 if v.EXPECTED[key] else 0,
                elapsed_ns=150,
                peak=32 * 2**30,
            )
            for key in v.order(n)
        },
    )


class InventoryTests(unittest.TestCase):
    def test_prefix_size(self):
        for q in (2048, 2051, 65536):
            x = [1] * q
            self.assertEqual(b.split([x + [2], x + [3]], 1), q)
            self.assertEqual(b.split([x + [2]] * 32, 128), q)
            self.assertEqual(b.split([x + [i] * 128 for i in range(3)], 4), q)
        for c in (
            [[1] * 2048] * 2,
            [[1] * 65538] * 2,
            [[1] * 2049],
            [[1] * 2049] * 33,
            [[1] * 2050, [1] * 2049],
            [[1] * 2048 + [i] * 129 for i in range(2)],
        ):
            with self.assertRaises(ValueError):
                b.split(c, 2)
        for n in (True, 0, 129):
            with self.assertRaises(ValueError):
                b.split([[1] * 2049] * 2, n)

    def test_termination_and_inputs(self):
        model = Next()
        for max_new, expected in ((1, [[2], [3], []]), (4, [[2, 3], [3], []])):
            inputs = [[0] * 2048 + [1, last] for last in (1, 2, 3)]
            saved = deepcopy(inputs)
            with (
                patch(
                    "shared_prefix.fork", side_effect=lambda prefix, n: deepcopy(prefix)
                ),
                patch(
                    "mlx_lm.generate._merge_caches",
                    side_effect=lambda cc: deepcopy(cc[0]),
                ),
            ):
                for k in v.MODES:
                    rows, stats = b.decode(model, model, inputs, {4}, max_new, k)
                    self.assertEqual(rows, expected)
                    self.assertEqual(
                        stats["shared"], {"independent": 0, "cached": 2048}.get(k, 2049)
                    )
                    self.assertEqual(inputs, saved)
        with self.assertRaises(ValueError):
            b.decode(model, model, [[1] * 9000] * 32, {}, 3, "copy")

    def test_inventory_membership_and_orders(self):
        edges = Counter()
        for n in range(1, 5):
            order = v.order(n)
            self.assertEqual(sorted(order), sorted(v.MODES))
            edges.update(zip(order, order[1:]))
            tasks = list(v.inventory(n))
            self.assertEqual(len({p for p, _ in tasks}), 32)
            self.assertEqual(len({r for _, r in tasks}), 32)
            for p, target in tasks:
                self.assertEqual(p.splitlines().count(p[-4:] + "," + target), 1)
        self.assertEqual(len(edges), 12)
        self.assertEqual(set(edges.values()), {1})

    def test_grade_and_check(self):
        data = json.loads(json.dumps([sample(i) for i in range(1, 5)]))
        parsed = v.compare(data, "now")
        self.assertIn("128/128", v.table(parsed))
        rows = data[1]["readings"]
        rows["copy"]["answers"][3]["text"] = "ab" * 32
        with self.assertRaisesRegex(ValueError, "segmented"):
            v.compare(data, "now")
        rows["shared"]["answers"][3]["text"] = "ab" * 32
        result = v.compare(data, "now")["shared"]
        self.assertEqual((result["same"], result["correct"]), (127, 127))
        for key, val in (
            ("shared", 8200),
            ("elapsed_ns", 100),
            ("peak", 48 * 2**30),
            ("answers", []),
        ):
            with self.subTest(key=key), patch.dict(rows["shared"], {key: val}):
                with self.assertRaises(ValueError):
                    v.compare(data, "now")
        with self.assertRaises(ValueError):
            v.compare(data[:-1], "now")
        with self.assertRaises(ValueError):
            v.compare(data, "wrong")
