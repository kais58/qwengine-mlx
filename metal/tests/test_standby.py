"""A failed standby head may not retire the primary drafter."""

from collections import deque
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import mlx.core as mx
from qwengine_mlx.speculative import VerifiedRow

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import check_standby as s  # noqa: E402


class StandbyCases(unittest.TestCase):
    def test_weak_head_yields_to_primary_without_restarting_head(self):
        gate = s.Gate("spare2")
        self.assertEqual(gate.start(12, 384), "mtp")
        for t in range(13, 20):
            self.assertIsNone(gate.update(t, 0))
        self.assertEqual(gate.update(20, 0), "plain")
        self.assertTrue(gate.retired)
        self.assertEqual(gate.start(110, 384), "plain")
        self.assertEqual(gate.windows, [[12, 76, True, 20], [110, 174, False, None]])
        self.assertIsNone(gate.start(200, 384))
        v = dict(
            windows=gate.windows,
            source=["dflash"] + ["mtp"] * 8 + ["dflash"] * 2,
            trace=[[11, 1, 2]]
            + [[i, 1, 3] for i in range(12, 20)]
            + [[109, 1, 2], [174, 2, 2]],
            select_calls=19,
        )
        s.check_events(v, "spare2")
        for field, value in (("source", "mtp"), ("trace", [46, 1, 2])):
            bad = deepcopy(v)
            bad[field][-1] = value
            with self.assertRaises(ValueError):
                s.check_events(bad, "spare2")
        del v["trace"][-2:]
        del v["source"][-2:]
        v["windows"] = v["windows"][:1]
        v["select_calls"] = 17
        with self.assertRaisesRegex(ValueError, "suppressed"):
            s.check_events(v, "spare2")

    def test_success_and_short_break(self):
        gate = s.Gate("spare3")
        self.assertIsNone(gate.start(330, 384))
        self.assertEqual(gate.start(100, 384), "mtp")
        for t in range(104, 164, 4):
            self.assertIsNone(gate.update(t, 3))
        self.assertEqual(gate.update(164, 3), "dflash")
        self.assertFalse(gate.retired)
        self.assertEqual(gate.start(190, 384), "mtp")
        self.assertIsNone(s.Gate("dflash").start(4, 384))
        self.assertEqual(s.Gate("retry").start(4, 384), "plain")

    def test_retirement_during_real_pause_and_resume(self):
        def src(n):
            return SimpleNamespace(features=lambda count: mx.zeros((count, n)))

        proxy = s.Standby(src(10), src(8))
        row = VerifiedRow.__new__(VerifiedRow)
        row.generation = SimpleNamespace(max_tokens=384)
        row.adaptive = True
        row.budget = row.retry_at = row.watch_at = None
        row.recent = deque(maxlen=16)
        row.tail = deque(maxlen=128)
        row.features = None
        row.draft_helped = False
        row.drafter = proxy
        row.kv = [None] * 5
        with proxy.policy("spare2"):
            for i in range(1, 9):
                row._capture(i, 1)
                row._observe_draft(i, 1, 2)
            self.assertTrue(proxy.gate.active)
            self.assertEqual(row.features.shape, (8, 8))
            for i in range(9, 17):
                row._capture(i, 1)
                row._observe_draft(i, 1, 3)
            self.assertTrue(proxy.gate.retired)
            self.assertEqual(row.retry_at, 73)
            self.assertIs(row.drafter, proxy)
            for i in range(17, 73):
                row._capture(i, 1)
            row._resume(73)
            self.assertEqual(row.features.shape, (56, 10))
            self.assertIsNone(row.retry_at)
            self.assertEqual(row.kv, [None] * 5)
            for i in range(73, 81):
                row._capture(i, 1)
                row._observe_draft(i, 1, 2)
            self.assertFalse(proxy.gate.active)
            self.assertEqual(row.retry_at, 145)
        with proxy.policy("spare2"):
            self.assertFalse(proxy.gate.retired)
            self.assertFalse(proxy.gate.windows)
