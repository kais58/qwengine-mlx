"""Check alternate scoring on frozen prefixes and the two-policy bound."""

from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_modes import frontier, minimum, unroll  # noqa: E402
from first_event import Monitor  # noqa: E402
from forecast_limit import symbols  # noqa: E402
from mode_sweep import N, allowances, mask, probes, score, validate  # noqa: E402
from qwengine_mlx.speculative import VerifiedRow  # noqa: E402


class ModeChecks(unittest.TestCase):
    def test_optimistic_neural_limits_and_budget(self):
        ids = symbols(list(range(50, 70)), list(range(100, 100 + N)), 0)
        off = allowances("code_off", ids)
        self.assertEqual(off[0], (384, 8, 8))
        self.assertEqual(off[-1], (1, 1, 1))
        self.assertEqual(probes(*off[0]), [*range(1, 9), 16, 32, 64, 128, 256, N])
        high = allowances("json_high", ids)
        self.assertEqual(high[94:98], [(2, 2, 2), (1, 1, 1), (1, 1, 1), (287, 8, 8)])
        self.assertEqual(probes(*high[96]), [1])
        ids["answer"][0] = 9911
        with self.assertRaisesRegex(ValueError, "classes"):
            allowances("json_high", ids)

    def test_history_may_go_further_in_fast_mode(self):
        ids = symbols(list(range(50, 70)), [100, 101, 102] * 128, 0)
        off = allowances("code_off", ids)
        self.assertEqual(off[18], (366, 128, 366))
        self.assertEqual(off[15], (369, 8, 8))
        self.assertEqual(max(probes(*off[18])), 366)

    def test_marker_persists_classes_without_ids(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            worker = Monitor(root, True)
            tokenizer = SimpleNamespace(
                encode=lambda *a, **k: list(range(50, 60)),
                decode=lambda value: str(value[0] - 50),
            )
            row = SimpleNamespace(
                tokens=[640, 700, 51, 51, 700],
                start=2,
                verify=SimpleNamespace(match_greedy=False),
                tokenizer=tokenizer,
            )
            worker.write_classes(row)
            self.assertEqual(
                json.loads((root / "0.classes").read_text()),
                dict(prompt=[10, 11], answer=[1, 1, 11]),
            )
            row.verify.match_greedy = True
            with self.assertRaisesRegex(ValueError, "fast"):
                worker.write_classes(row)

    def test_actual_normalization_can_set_only_the_raw_mismatch_bit(self):
        logits = mx.array([[[0.1, 0.101, 0], [0, 0, 1]]], dtype=mx.bfloat16)

        class Fake:
            match_greedy = False

            def __call__(self, ids, cache):
                self.inputs = ids.tolist()
                return logits

            def commit(self, n):
                self.committed = n

        row = VerifiedRow.__new__(VerifiedRow)
        row.verify = Fake()
        row.sampler = row.limits = row.budget = row.cache = None
        row.tokens = [912]
        normal = VerifiedRow.__new__(VerifiedRow)
        normal.verify = SimpleNamespace(match_greedy=True)
        normal.sampler = normal.budget = None
        record = score(row, normal, [0, 2], 0, 2)
        self.assertEqual(record[2:], [1, 0, 1])
        self.assertEqual(row.verify.inputs, [[912, 0]])
        self.assertEqual(row.verify.committed, 2)
        self.assertGreater(record[1], 0)
        row.model = lambda *a, **k: logits[:, :1]
        single = score(row, normal, [0, 2], 0, 1)
        self.assertEqual(single[2:], [1, 0, 1])
        validate([single, record], (2, 2, 2))

    def test_invalid_comparison_bits(self):
        self.assertEqual(mask([1, 1, 3], [3, 1, 2]), 5)
        with self.assertRaises(ValueError):
            mask([1], [1, 2])
        for v in [[1, 8, 1, 0, 0], [1, 8, 1, 1, 0], [1, 8, 2, 0, 0], [1, 8, 0, 0, 1]]:
            with self.assertRaises(ValueError):
                validate([v], (1, 1, 1))
        validate([[1, 10, 0, 0, 0], [2, 20, 2, 2, 2]], (2, 2, 2))

    def test_pipeline_is_split_only_after_draining(self):
        steps = [
            [0, 1, 1, True, False, 10],
            [1, 1, 1, False, True, 13],
            [2, 8, 2, False, True, 40],
        ]
        for i in range(4, N):
            steps.append([i, 1, 1, False, True, 16])
        prices = {}
        limits = [(N - i, min(8, N - i), 1) for i in range(N)]
        row = dict(steps=steps, us=[0, 1, 10])
        self.assertEqual(unroll(row, limits, prices, fast=False), 2)
        self.assertEqual(prices, {1: 11, 8: 40})
        with self.assertRaisesRegex(ValueError, "outside proposal"):
            unroll(row, limits, {}, fast=True)

    def test_all_small_bounded_schedules_and_free_overhang(self):
        prices = {1: 9, 2: 13, 3: 12, 5: 22}

        def brute(caps):
            if not caps:
                return 0
            return min(
                t + brute(caps[k:])
                for k in range(1, caps[0] + 1)
                for w, t in prices.items()
                if w >= k
            )

        for caps in product(*(range(1, min(4, n + 1)) for n in reversed(range(1, 7)))):
            result = minimum(caps, prices)
            self.assertEqual(result["potential"], [brute(caps[i:]) for i in range(7)])
        with self.assertRaisesRegex(ValueError, "missing price"):
            minimum([2, 1], {1: 12})

    def test_best_mode_can_change_at_every_block(self):
        limits = [(4, 1, 2), (3, 1, 1), (2, 2, 1), (1, 1, 1)]
        result = frontier({"toy": (limits, [1])}, {1: 11, 2: 19}, 1)["toy"]
        self.assertEqual((result["calls"], result["full_ns"]), (2, 38))
        self.assertEqual(
            (result["charged_calls"], result["free"], result["ns"]), (2, 1, 30)
        )


if __name__ == "__main__":
    unittest.main()
