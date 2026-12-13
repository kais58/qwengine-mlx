"""Check the archive workloads and the paired restart comparison offline."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from compare_sessions import compare, check, sign_test  # noqa: E402
from session_suite import digest, prompts  # noqa: E402


def trial(index, scale):
    waves = []
    for wave, (kind, temp, texts) in enumerate(prompts(index)):
        rows = [
            dict(
                input_sha256=digest(text),
                text_sha256=digest("answer"),
                reasoning_sha256=digest("thought"),
                prompt=21000,
                cached=20480 if wave else 0,
                tokens=672,
                total=21672,
                finish="length",
                answer_chars=6,
                reasoning_chars=7,
                start_us=0,
                events_us=[50, 75, 90],
                answer_us=75,
                elapsed_us=100 * scale,
            )
            for text in texts
        ]
        waves.append(
            dict(
                trial=index,
                wave=wave,
                task=kind,
                temperature=temp,
                filters=dict(top_p=0.95, top_k=20, min_p=0.0) if temp else {},
                model="qwen4",
                effort="low",
                limit=672,
                driver_sha256=digest("client"),
                requests=rows,
            )
        )
    return waves


class SessionTests(unittest.TestCase):
    def test_all_upstream_prompts_in_order(self):
        # Independently generated with scripts/bench_tp2.py at c680a08.
        hashes = [
            digest(s) for i in range(1, 9) for _, _, batch in prompts(i) for s in batch
        ]
        self.assertEqual(len(set(hashes)), 432)
        self.assertEqual(
            digest("".join(hashes)),
            "19ee5bbbbd28ee32fb068e8f646288c6f48da1f3c23775fc4ee5217a7efe441d",
        )

    def test_paired_wave_clock_and_answer_coverage(self):
        before = trial(1, 2) + trial(2, 1)
        after = trial(1, 1) + trial(2, 1)
        for wave in before:
            for r in wave["requests"]:
                r.update(
                    answer_us=None, answer_chars=0, text_sha256=digest(""), cached=0
                )
        with self.assertRaisesRegex(ValueError, "cache reuse"):
            compare(before, after, 2, 672, aligned=True)
        result = compare(before, after, 2, 672, aligned=True, allow_cache_change=True)
        self.assertEqual(result["all"]["cache_changes"], 102)
        self.assertEqual(result["all"]["matched_waves"], 2)
        self.assertEqual(result["cold"]["cache_changes"], 0)
        self.assertEqual(result["followup"]["matched_waves"], 0)
        self.assertEqual(result["all"]["ties"], 1)
        self.assertEqual(result["all"]["sign_test_p"], 1.0)
        self.assertEqual(result["all"]["ratios"], [2, 1])
        self.assertEqual(result["all"]["wins"], 1)
        self.assertEqual(result["all"]["median_ratio"], 1.5)
        self.assertEqual((result["greedy"], result["identical"]), (30, 0))
        self.assertIsNone(result["all"]["baseline"]["answer_p95_s"])
        self.assertEqual(result["all"]["candidate"]["answer_starts"], 108)
        self.assertEqual(result["cold"]["candidate"]["hits"], 0)
        self.assertEqual(result["followup"]["candidate"]["hits"], 102)
        self.assertEqual(result["followup"]["baseline"]["hits"], 0)

    def test_match_each_prompt_even_when_both_are_cache_hits(self):
        good = trial(1, 1)
        shifted = deepcopy(good)
        shifted[1]["requests"][0]["cached"] += 64
        with self.assertRaisesRegex(ValueError, "cache reuse"):
            compare(good, shifted, 1, 672)
        pair = compare(good, shifted, 1, 672, allow_cache_change=True)["all"]
        self.assertEqual(pair["cache_changes"], 1)
        self.assertEqual(pair["matched_waves"], len(good) - 1)
        self.assertEqual(pair["ties"], 1)

    def test_same_wave_prefix_needs_an_earlier_completed_stream(self):
        # A six-client wave includes each document twice. The synthetic
        # tokenizer assigns each wave a different token after the document.
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                text = messages[0]["content"]
                task = int(text.split("Task ")[1].split("-")[0])
                return [0] * 20480 + [task] * 520

        data = trial(1, 1)
        rows = data[4]["requests"]
        rows[0].update(
            cached=20911, events_us=[120, 140, 160], answer_us=140, elapsed_us=180
        )
        tokenizer = Tokenizer()
        check(data, 1, 672, tokenizer=tokenizer)
        # A different archive or a later request cannot supply these tokens.
        for elapsed in (119, 120, 121, 200):
            with (
                self.subTest(elapsed=elapsed),
                self.assertRaisesRegex(ValueError, "unseen prefix"),
            ):
                rows[3]["elapsed_us"] = elapsed
                check(data, 1, 672, tokenizer=tokenizer)
        rows[0], rows[3] = rows[3], rows[0]
        with self.assertRaisesRegex(ValueError, "changed or duplicate"):
            check(data, 1, 672, tokenizer=tokenizer)

    def test_exact_sign_test_counts_restarts_and_drops_ties(self):
        self.assertEqual(sign_test(0, 0), 1)
        self.assertEqual(sign_test(2, 2), 1)
        self.assertEqual(sign_test(8, 0), 2 / 256)
        self.assertEqual(sign_test(1, 7), 18 / 256)
        before = sum((trial(i, 2) for i in range(1, 9)), [])
        after = sum((trial(i, 1) for i in range(1, 9)), [])
        result = compare(before, after, 8, 672)
        for subset in ("all", "cold", "followup"):
            pair = result[subset]
            self.assertEqual((pair["wins"], pair["losses"], pair["ties"]), (8, 0, 0))
            self.assertEqual(pair["sign_test_p"], 2 / 256)
            self.assertEqual(pair["matched_waves"], pair["waves"])

    def test_release_replay_checks_only_identical_greedy_inputs(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import replay_sessions

        driver = replay_sessions.driver_hash()
        engine = digest("worker")
        original, replays = [], []
        for i in range(1, 9):
            data = trial(i, 1)
            groups = []
            for group in data:
                group["driver_sha256"] = driver
                if group["temperature"] == 0:
                    groups.append(
                        dict(wave=group["wave"], requests=deepcopy(group["requests"]))
                    )
                for r in group["requests"]:
                    r["cached"] = 0
            original.extend(data)
            replays.append(dict(trial=i, driver=driver, worker=engine, groups=groups))
        row = replays[-1]["groups"][-1]["requests"][0]
        row["reasoning_sha256"] = digest("changed")
        with redirect_stdout(StringIO()):
            results = replay_sessions.compare(original, replays, engine)
        self.assertEqual(
            results, dict(both=119, answer=120, reasoning=119, started=120)
        )
        row["input_sha256"] = digest("changed")
        with self.assertRaisesRegex(ValueError, "unpaired"):
            replay_sessions.compare(original, replays, engine)

    def test_secondary_analysis_charges_actual_tokens_for_a_natural_stop(self):
        data = trial(1, 1)
        short = deepcopy(data)
        short[2]["requests"][1].update(tokens=468, total=21468, finish="stop")
        with self.assertRaises(ValueError):
            check(short, 1, 672)
        result = compare(data, short, 1, 672, allow_sampled_stops=True)
        self.assertEqual(result["all"]["candidate"]["tokens"], 54 * 672 - 204)
        self.assertEqual(result["all"]["candidate"]["natural_stops"], 1)
        self.assertLess(result["all"]["median_ratio"], 1)
        for wave, finish in ((2, "length"), (2, "tool_calls"), (0, "stop")):
            bad = deepcopy(data)
            bad[wave]["requests"][0].update(tokens=468, total=21468, finish=finish)
            with self.subTest(wave=wave, finish=finish), self.assertRaises(ValueError):
                check(bad, 1, 672, allow_sampled_stops=True)

    def test_rejects_changed_work_and_inconsistent_clocks(self):
        good = trial(1, 1)
        for key, value in (
            ("events_us", [75, 50]),
            ("elapsed_us", 80),
            ("answer_us", 74),
            ("answer_chars", 0),
            ("cached", 21000),
            ("tokens", 671),
            ("prompt", 21001),
            ("input_sha256", digest("other")),
            ("reasoning_sha256", ""),
        ):
            bad = deepcopy(good)
            bad[1]["requests"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(bad, 1, 672)
        for field, value in (
            ("trial", 2),
            ("filters", {"top_p": 0.95}),
            ("task", "prose"),
            ("driver_sha256", digest("other")),
        ):
            bad = deepcopy(good)
            bad[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(bad, 1, 672)
        bad = deepcopy(good)
        bad[1]["filters"] = {}
        with self.assertRaises(ValueError):
            check(bad, 1, 672)
        bad = deepcopy(good)
        bad[2]["requests"][0]["cached"] = 0
        check(bad, 1, 672)
        with self.assertRaises(ValueError):
            check(bad, 1, 672, aligned=True)
        with self.assertRaises(ValueError):
            check(bad[:-1], 1, 672)
        for wave in bad:
            wave["driver_sha256"] = digest("new")
        with self.assertRaises(ValueError):
            compare(good, bad, 1, 672)
