"""The low-bit projection can propose candidates only. Check the Q4 rescore."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import check_rerank as r  # noqa: E402


class RerankTests(unittest.TestCase):
    def test_groups_and_ties(self):
        for shards in (4, 16, 64):
            scores = mx.ones((3, 4096), mx.bfloat16)
            ids = r.shortlist(scores, shards)
            self.assertEqual(
                ids.tolist(),
                [[i * 4096 // shards + j for i in range(shards) for j in range(16)]]
                * 3,
            )
        with self.assertRaises(ValueError):
            r.shortlist(scores, 3)
        with self.assertRaises(ValueError):
            r.shortlist(scores, 512)

    def test_rows_scores_and_offsets(self):
        n = 4096
        mx.random.seed(1587)
        x = mx.random.normal((7, 2048)).astype(mx.bfloat16)
        w = mx.random.normal((n, 2048)).astype(mx.bfloat16)
        q4 = tuple(mx.quantize(w, bits=4, group_size=64))
        full = mx.quantized_matmul(x, *q4, bits=4, group_size=64, transpose=True)
        for bits, shards in list(r.TESTS.values())[1:]:
            head = (tuple(mx.quantize(w, bits=bits, group_size=64)), bits)
            keys, slots, scores = r.rerank(x, head, q4, shards)
            expected = mx.take_along_axis(full, slots.reshape(scores.shape), axis=1)
            # Compare the same operation on individual rows as well. Some
            # targets can use a different reduction on seven inputs.
            exact = mx.concatenate(
                [mx.quantized_matmul(v[None], *q4, bits=4, group_size=64) for v in x]
            )
            dense = mx.take_along_axis(exact, slots.reshape(scores.shape), axis=1)
            self.assertTrue(
                mx.array_equal(scores, expected).item()
                or mx.array_equal(scores, dense).item()
            )
            selected = slots[0xFFFF - (keys & 0xFFFF)].tolist()
            for ids, z, choice in zip(
                slots.reshape(scores.shape).tolist(),
                scores.tolist(),
                selected,
                strict=True,
            ):
                self.assertEqual(len(ids), 16 * shards or 32)
                self.assertEqual(ids, sorted(set(ids)))
                self.assertEqual(
                    choice,
                    [
                        i
                        for _, i in sorted(zip(z, ids), key=lambda p: (-p[0], p[1]))[
                            :16
                        ]
                    ],
                )

    def test_results(self):
        def row(task):
            return dict(
                task=task,
                tokens=r.LIMIT,
                cached=0,
                prompt=39,
                trace=[[1, 5, 8], [22, 1, 2], [77, 1, 2], [190, 1, 2]],
                finish="length",
                ns=100,
                input_sha256="aa" * 32,
                ids="bb" * 32,
                answer_sha256="cc" * 32,
                reasoning_sha256="dd" * 32,
            )

        def info(i):
            return dict(
                driver=r.driver(),
                engine="test",
                step=i,
                peak=100,
                cost={
                    str(b): dict(ns=1, bytes=248320 * 2048 * (2 * b + 1) // 16)
                    for b in (2, 3)
                },
            )

        audit = dict(
            results={
                k: dict(
                    positions=24,
                    offered=60,
                    accepted=30,
                    first=24,
                    same=24,
                    scores=(16 * s or 32) * 168,
                    different=0,
                )
                for k, (_, s) in r.TESTS.items()
            },
            count=24,
            widths={"7": 24},
            samples=[
                dict(order=labels, ns=dict.fromkeys(labels, 30))
                for labels in list(r.order(r.TESTS, r.SEED))[1:]
            ],
        )
        data = [dict(**info(0), baseline=[row(t) for t in r.TASKS], audit=audit)]
        data.extend(dict(**info(i), trials=[]) for i in range(1, 7))
        for i, t, labels in r.schedule():
            group = dict(task=t, order=labels, readings={k: row(t) for k in labels})
            group["readings"]["full"]["ns"] = 200
            data[i]["trials"].append(group)
        for i in range(1, 7):
            self.assertEqual(len(data[i]["trials"]), 6)
            # Exercise validation independently of the GPU timer.
            summary = r.compare(data, "test")
        self.assertEqual(summary["2s64"]["calls"], 144)
        self.assertEqual(summary["2s64"]["accepted"], 144)
        self.assertEqual(summary["2s64"]["wins"], 6)
        self.assertEqual(summary["2s64"]["median"], 2.0)
        for key, value in (
            ("trace", [[1, 4, 3]]),
            ("ids", "ee" * 32),
            ("cached", 1),
            ("ns", 0),
        ):
            bad = deepcopy(data)
            bad[3]["trials"][1]["readings"]["3s64"][key] = value
            with self.assertRaises(ValueError):
                r.compare(bad, "test")
        with self.assertRaises(ValueError):
            r.compare(data[:-1], "test")
