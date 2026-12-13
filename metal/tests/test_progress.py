"""Cover progress tracking without launching any server or reading weights."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import progress as p  # noqa: E402


class ProgressTests(unittest.TestCase):
    def folder(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cfg = SimpleNamespace(
            directory=root / "run",
            original=root / "old",
            candidate=root / "new",
            checkpoint=root / "a",
            draft=root / "b",
        )
        for folder in (cfg.checkpoint, cfg.draft):
            folder.mkdir()
            (folder / "model.safetensors").touch()
        return cfg

    def test_archive_and_resume(self):
        cfg = self.folder()
        engine = "4" * 64

        def post(command, **kw):
            trial = int(command[command.index("--trial") + 1])
            runs = [
                dict(profile=s, worker=p.cold.ORIGINAL if s == "original" else engine)
                for s in ("original", "matching", "fast")
            ]
            Path(command[-1]).write_text(json.dumps(dict(trial=trial, runs=runs)))

        with (
            patch.object(p.subprocess, "run", side_effect=post) as launch,
            patch.object(p, "fingerprint", return_value=p.cold.ORIGINAL),
            patch.object(p, "evaluate", return_value={}),
            patch.object(p.sys, "stderr"),
        ):
            p.run(cfg, engine, None)
            self.assertEqual(launch.call_count, 24)
            p.run(cfg, engine, None)
            self.assertEqual(launch.call_count, 24)
            for name in p.SUITES:
                file = p.path(cfg.directory, name)
                self.assertEqual(
                    [x["trial"] for x in p.cold.load([file])], list(range(1, 7))
                )
            self.assertEqual(p.collect(cfg.directory)["engine"], engine)
            p.path(cfg.directory, "answers").unlink()
            (cfg.directory / "answers" / "trial-3.json").unlink()
            p.run(cfg, engine, None)
            self.assertEqual(launch.call_count, 25)
            with self.assertRaisesRegex(ValueError, "different configuration"):
                p.run(cfg, "5" * 64, None)
            (cfg.draft / "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "different configuration"):
                p.run(cfg, engine, None)

    def test_report_direction_and_previous(self):
        def rows(factor):
            yield "Rate", "matching", True, 20, 10 * factor
            yield "Time", "matching", False, 3, 6 / factor
            yield "Pass", "batch", True, 0, 0

        with patch.object(p, "metrics", side_effect=rows):
            first = p.render(4)
            self.assertEqual(first.count("2.000×"), 2)
            self.assertIn("| Pass | batch | 0 | 0 | — |", first)
            self.assertEqual(p.render(4, 1).count("4.000×"), 2)

    def test_control_can_slow_down_while_candidate_improves(self):
        def rows(factor):
            yield "Rate", "fast", True, 8 / factor, 20 * factor
            yield "Latency", "batch", False, 8 * factor, 20 / factor
            yield "Correct", "matching", True, 0, 10

        with patch.object(p, "metrics", side_effect=rows):
            self.assertNotIn("Control gain", p.render(2))
            table = p.render(2, 1)
            self.assertIn("Control gain", table)
            self.assertEqual(table.count("2.000× | 0.500× |"), 2)
            self.assertIn("1.000× | — |", table)

    def test_agreement_distinguishes_cache_usage_reasoning_and_length(self):
        item = dict(
            input_sha256="a",
            prompt=16,
            text_sha256="b",
            reasoning_sha256="c",
            tokens=6,
            finish="length",
            cached=0,
        )

        def trial(rows):
            return dict(
                trial=1, runs=[dict(profile="batch", groups=[rows[:2], rows[2:]])]
            )

        fresh = trial([item] * 6)
        prior = trial(
            [
                item,
                dict(item, cached=15),
                dict(item, tokens=7),
                dict(item, finish="stop"),
                dict(item, reasoning_sha256="x"),
                dict(item, text_sha256="d"),
            ]
        )
        rows = {}
        p.match(rows, "code-waves", fresh, prior)
        self.assertEqual(
            rows["Code waves", "batch"],
            dict(n=6, same_text=5, same=2, same_cache=5, same_with_equal_cache=1),
        )
        with self.assertRaisesRegex(ValueError, "different input"):
            p.match(
                {},
                "code-waves",
                fresh,
                trial([item] * 5 + [dict(item, input_sha256="changed")]),
            )
        with self.assertRaisesRegex(ValueError, "different trial"):
            p.match({}, "code-waves", fresh, dict(prior, trial=2))
        with self.assertRaisesRegex(ValueError, "different launch"):
            p.match(
                {}, "code-waves", fresh, dict(prior, runs=[dict(profile="matching")])
            )

    def test_pair_all_workloads_and_reject_a_missing_order(self):
        row = dict(
            input_sha256="a",
            prompt_sha256="a",
            prompt=25,
            text_sha256="b",
            answer_sha256="b",
            reasoning_sha256="c",
            tokens=12,
            finish="length",
            cached=0,
        )

        def trial(i, profiles, **groups):
            return dict(trial=i, runs=[dict(profile=k, **groups) for k in profiles])

        serial = ("original", "matching", "fast")
        batch = ("original", "batch", "matching")
        archives = {
            "restarts": [trial(i, serial, rows=[row] * 36) for i in range(1, 7)],
            "code-waves": [
                trial(i, batch, groups=[[row] * n for n in p.waves.CLIENTS])
                for i in range(1, 7)
            ],
            "answers": [trial(i, serial, rows=[row] * 24) for i in range(1, 7)],
            "overlap-text": [
                trial(i, batch, pairs=[dict(code=row, read=row)] * 4)
                for i in range(1, 7)
            ],
        }
        data = p.agreement(archives, archives)
        self.assertEqual(len(data), 18)
        self.assertEqual(sum(r["same_with_equal_cache"] for r in data), 2844)
        self.assertIn("540/540", p.agreement_table(data))
        self.assertEqual(sum(r["n"] for r in data if r["task"] == "New text"), 324)
        archives["overlap-text"].pop()
        with self.assertRaisesRegex(ValueError, "unexpected number"):
            p.agreement(archives, archives)

    def test_reject_wrong_engine_in_individual_file(self):
        path = self.folder().draft / "trial.json"
        path.write_text(
            json.dumps(
                {"trial": 1, "runs": [{"profile": "matching", "worker": "wrong"}] * 3}
            )
        )
        with self.assertRaisesRegex(ValueError, "mixed worker"):
            p.check_trial(path, 1, "correct")
