"""Check the prediction head experiment without an extra model download."""

from pathlib import Path
from copy import deepcopy
import sys
import unittest
from types import SimpleNamespace

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import check_mtp as m  # noqa: E402
from mtp_head import MultiToken  # noqa: E402


class StubHead:
    def at(self, start):
        view = StubHead()
        view.first = start + 1
        return view

    def __call__(self, features, embeddings, cache):
        n = len(features[0])
        x = embeddings.astype(mx.float32) + features.reshape(1, n, 2)
        for c in cache.caches:
            c.update_and_fetch(x[:, None], x[:, None] * 2)
        return x

    def final(self, h):
        return h[:, -1:]


class Cases(unittest.TestCase):
    def test_discard_every_tentative_row(self):
        body = SimpleNamespace(
            hyper_connection_mixer=lambda x: x,
            embed_tokens=lambda ids: mx.stack([ids, ids + 1], axis=-1),
        )
        model = SimpleNamespace(model=body, lm_head=lambda x: x)
        drafter = MultiToken(model, StubHead(), 2)
        history = [None] * 5
        features = mx.arange(60).reshape(30, 2)
        prompt = list(range(31))
        first = drafter.propose(
            history, 12, features[:12], 12, 3, prompt[:13], adaptive=True
        )
        self.assertEqual(first.tolist(), [1, 1])
        # Two guesses were discarded. Only states through the anchor survive.
        tokens = drafter.propose(
            history, 13, features[12:13], 13, 2, prompt[:14], adaptive=True
        )
        self.assertEqual(tokens.tolist(), [1])
        self.assertEqual(history[0][0].offset, 13)
        for c in history[0].caches:
            self.assertEqual(c.keys[0, 0, 12].tolist(), [37, 39])
        with self.assertRaises(ValueError):
            drafter.propose(history, 30, features[25:], 30, 8, prompt, adaptive=True)
        with self.assertRaises(ValueError):
            drafter.propose(history, 29, features[13:], 30, 8, prompt, adaptive=True)
        with self.assertRaises(ValueError):
            MultiToken(model, StubHead(), 8)
        suffix = [None] * 5
        resumed = drafter.propose(
            suffix, 30, features[-4:], 30, 8, prompt, adaptive=True
        )
        self.assertEqual(resumed.tolist(), [1, 1])
        self.assertEqual(suffix[0][0].offset, 5)
        self.assertEqual(suffix[1], 26)
        self.assertEqual(suffix[2].first, 27)
        self.assertEqual(suffix[0][0].keys[0, 0, 0].tolist(), [79, 81])
        with self.assertRaises(ValueError):
            drafter.propose(suffix, 30, features[25:], 30, 8, prompt, adaptive=True)

    def samples(self):
        def sample(name, task):
            depth = m.DEPTHS[name]
            return dict(
                task=task,
                tokens=m.r.LIMIT,
                cached=0,
                prompt=46,
                ns=100 if depth else 120,
                trace=[[1, 2, 1 + (depth or 7)]],
                input_sha256="ab" * 32,
                answer_sha256="bc" * 32,
                reasoning_sha256="cd" * 32,
                ids="dd" * 32,
                select_calls=depth or 1,
                finish="length",
            )

        return [
            dict(
                trial=i,
                engine="worker",
                driver=m.driver(),
                head=m.HEAD,
                peak=30 * 1024**3,
                checks={
                    k: dict(anchors=2 * len(m.SPANS), arrays=8)
                    for k, v in m.DEPTHS.items()
                    if v > 1
                },
                groups=[
                    dict(
                        task=t, order=labels, readings={k: sample(k, t) for k in labels}
                    )
                    for t, labels in m.groups(i)
                ],
            )
            for i in range(1, 7)
        ]

    def test_reject_wrong_count_state_and_unmatched_output(self):
        data = self.samples()
        result = m.compare(data, "worker")
        self.assertEqual(result["mtp3"]["median"], 1.2)
        self.assertEqual(result["mtp3"]["selected"], 108)
        self.assertEqual(result["mtp3"]["accepted"], 36)
        for field, value in (("select_calls", 1), ("ids", "df" * 32), ("tokens", 512)):
            bad = deepcopy(data)
            bad[4]["groups"][3]["readings"]["mtp3"][field] = value
            with self.assertRaises(ValueError):
                m.compare(bad, "worker")
        data[0]["checks"]["mtp7"]["arrays"] = 3
        with self.assertRaises(ValueError):
            m.compare(data, "worker")
