"""Calibration experiments never get to change reference tokens."""

from collections import deque
from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from qwengine_mlx import draft
from qwengine_mlx.speculative import VerifiedRow

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import check_draft_cost as dc  # noqa: E402


class Proposals(unittest.TestCase):
    def test_length_decisions(self):
        rng = Random(231)
        for n in range(1, 8):
            for _ in range(100):
                probs = [rng.random() for k in range(n)]
                self.assertEqual(
                    dc.choose(probs, "dflash"), draft._proposal_length(probs)
                )
                for name in dc.POLICIES:
                    k = dc.choose(probs, name)
                    self.assertTrue(1 <= k <= n)
                    self.assertNotEqual(k, 6)
        self.assertEqual(dc.choose([1.0] * 7, "rate"), 7)
        self.assertEqual(dc.choose([1.0] * 6, "rate"), 5)
        self.assertEqual(dc.choose([0.06] * 7, "rate"), 1)
        with self.assertRaises(ValueError):
            dc.choose([], "rate")

    def test_cost_and_grace(self):
        row = SimpleNamespace(
            recent=deque(maxlen=16), budget=32, draft_helped=False, _pause=Mock()
        )
        for i in range(16):
            dc.observe(row, i, 1, 3)
        row._pause.assert_not_called()
        dc.observe(row, 33, 1, 3)
        row._pause.assert_called_once_with(33)
        row.recent.clear()
        for i in range(16):
            dc.observe(row, 34 + i * 2, 2, 2)
        self.assertTrue(row.draft_helped)

    def test_restore_after_request_error(self):
        d = SimpleNamespace(blocks=[])
        original = (draft._conv, draft._proposal_length, VerifiedRow._observe_draft)
        with self.assertRaises(RuntimeError):
            with dc.policy(d, "wider") as events:
                self.assertEqual(draft._proposal_length([0.8] * 7), 4)
                self.assertEqual(events["positions"][0][1], 4)
                self.assertIs(VerifiedRow._observe_draft, dc.observe)
                raise RuntimeError("cancel")
        self.assertEqual(
            original, (draft._conv, draft._proposal_length, VerifiedRow._observe_draft)
        )

    def test_compare_and_reject_missing_submissions(self):
        def record(task, name):
            return dict(
                task=task,
                prompt=46,
                ns=100 if name == "dflash" else 80,
                tokens=dc.r.LIMIT,
                finish="length",
                cached=0,
                trace=[[1, 2, 2]],
                positions=[[[0.1], 1]],
                queued=5 if name == "early" else 0,
                input_sha256="ab" * 32,
                ids="bc" * 32,
                answer_sha256="cd" * 32,
                reasoning_sha256="de" * 32,
                select_calls=1,
            )

        data = [
            dict(
                engine="new",
                driver=dc.driver(),
                trial=i,
                groups=[
                    dict(
                        task=t, order=labels, readings={k: record(t, k) for k in labels}
                    )
                    for t, labels in dc.groups(i)
                ],
                peak=10,
            )
            for i in range(1, 7)
        ]
        result = dc.compare(data, "new")
        self.assertEqual(result["rate"]["median"], 1.25)
        self.assertEqual(result["rate"]["accepted"], 36)
        bad = data[-1]["groups"][0]["readings"]["early"]
        bad["queued"] = 4
        with self.assertRaises(ValueError):
            dc.compare(data, "new")
        bad["queued"] = 5
        bad["positions"][0][0] = [0.3]
        with self.assertRaises(ValueError):
            dc.compare(data, "new")
