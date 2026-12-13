"""Keep the workloads at d99bbd2 reproducible without a running model."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
import turn_suite as suite  # noqa: E402
from compare_turns import HISTORY, LENGTHS, ORIGINAL, check_state, compare, validate  # noqa: E402


class HistoryClientTests(unittest.TestCase):
    def test_canonical_requests_and_targets(self):
        h = sha256()
        count = 0
        places = Counter()
        for trial in range(1, 9):
            for i, profile in enumerate(suite.order(trial)):
                places[profile, i] += 1
            for _, _, _, pairs in suite.tasks(trial):
                for pair in pairs:
                    h.update(json.dumps(pair, sort_keys=True).encode())
                    count += 1
        self.assertEqual(count, 2464)
        # Independently generated from the upstream prompt function.
        self.assertEqual(
            h.hexdigest(),
            "183eb57436290aba247f4fc6546725af1bc2dc99df7707e9ead307a94dfac590",
        )
        self.assertEqual(len(places), 16)
        self.assertEqual(set(places.values()), {2})

    def generate(self, profile, *, exact=False):
        inputs = iter(suite.tasks(1))

        def mock(url, kind, bodies):
            name, action, index, expected = next(inputs)
            self.assertEqual((kind, bodies), (action, expected))
            n = LENGTHS[name]
            ns = 999000 if index == 0 else 100000
            if kind != "reply":
                return ns, [dict(tokens=[], count=n) for _ in bodies]
            hit = HISTORY.get(name, 0) if index and profile == "history" else 0
            answer = bodies[0][1] if exact or name != "five" or index else " "
            msg = dict(role="assistant", content=answer)
            usage = dict(
                prompt_tokens=n,
                completion_tokens=1,
                total_tokens=n + 1,
                prompt_tokens_details=dict(cached_tokens=hit),
            )
            return ns, [
                dict(
                    model="qwen4",
                    choices=[dict(message=msg, index=0, finish_reason="length")],
                    usage=usage,
                )
            ]

        with patch.object(suite, "wave", mock):
            trial = suite.run("", 1)
        engine = (
            ORIGINAL if profile == "original" else sha256(profile.encode()).hexdigest()
        )
        return dict(
            trial, profile=profile, worker=engine, driver=suite.driver(), trial=1
        )

    def test_cold_work_and_errors_stay_in_totals(self):
        data = [self.generate(p) for p in suite.order(1)]
        result = compare(data, check_driver=True, trials=1)
        r = result["history"]
        self.assertEqual(r["work"]["correct"], 49)
        self.assertEqual(r["work"]["requests"], 50)
        self.assertEqual(r["work"]["same_original"], 50)
        self.assertEqual(r["work"]["cached"], 9 * (89 + 729 + 3610))
        self.assertEqual(r["cases"]["five"]["reply"]["ms"], 0.1)
        self.assertNotIn("reply", r["cases"]["calls"])
        reply = r["cases"]["five"]["reply"]
        self.assertEqual(reply["cold_ms"], 0.999)
        self.assertEqual(reply["next_ms"], 0.1)
        self.assertEqual(reply["ten_ms"], 1.899)
        self.assertEqual(r["work"]["median_50_replies_ms"], 9.495)

    def test_cache_measurements_include_full_and_rewound_arrays(self):
        rows = [
            dict(
                case=k,
                cut=n,
                prompt=LENGTHS[k],
                offset=offset,
                cold_arrays=102,
                shared_arrays=102,
                cold_logits=(LENGTHS[k] - 1 - offset) * 248320,
                separate_read_changed_arrays=0,
                separate_read_changed_values=0,
            )
            for (k, n), offset in zip(HISTORY.items(), (0, 0, 3072), strict=True)
        ]
        check_state(rows)
        for key in (
            "cold_logits",
            "cut",
            "shared_arrays",
            "separate_read_changed_values",
        ):
            with self.subTest(key=key):
                bad = deepcopy(rows)
                bad[-1][key] += 1
                with self.assertRaises(ValueError):
                    check_state(bad)

    def test_one_worker_cache_switch(self):
        import check_turn_mode as switch

        trial = [self.generate(p) for p in suite.order(1)]
        candidate = [self.generate(p) for p in switch.order(1)]
        engine = sha256(b"release").hexdigest()
        for r in candidate:
            r["worker"] = engine
        report = switch.compare(trial, candidate, engine, trials=1)
        self.assertEqual(report["default"]["same_original"], 50)
        self.assertEqual(report["history"]["correct"], 49)
        self.assertEqual(report["default"]["median_50_replies_ms"], 9.495)
        self.assertEqual(switch.order(2), ("history", "default"))
        candidate[0]["rows"] = candidate[1]["rows"]
        with self.assertRaisesRegex(ValueError, "checkpoint positions changed"):
            switch.compare(trial, candidate, engine, trials=1)

    def test_reject_inconsistent_overall_answer_digest(self):
        row = self.generate("original", exact=True)
        validate(row, 1, "original", ORIGINAL)
        row["answers_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "whole answer digest"):
            validate(row, 1, "original", ORIGINAL)

        data = [self.generate(p) for p in suite.order(1)]
        data[0]["answers_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "inconsistent answer digests"):
            compare(data, trials=1)

    def test_reject_wrong_cache_count_grade_or_body(self):
        initial = self.generate("history")
        for name, value in (
            ("correct", False),
            ("cached", 0),
            ("case", "other"),
            ("prompt", [1]),
        ):
            row = deepcopy(initial)
            hit = next(
                r
                for r in row["rows"]
                if r["case"] == "chat" and r["kind"] == "reply" and r["index"] == 1
            )
            hit[name] = value
            with self.assertRaises(ValueError):
                validate(row, 1, "history", row["worker"])
