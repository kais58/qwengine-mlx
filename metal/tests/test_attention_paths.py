"""Validate the attention path observer independently of the worker."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_attention_paths import check, check_calls, check_frame, compress  # noqa: E402
from edit_suite import digest  # noqa: E402


class PathTests(unittest.TestCase):
    def test_groups_must_include_all_ten_matching_layers(self):
        line = '[0, 128, 128, "keys", "dense"]'
        self.assertEqual(compress([line] * 10), [[0, 128, 128, "keys", "dense"]])
        for lines in ([], [line] * 9, [line] * 9 + ["[1]"]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                compress(lines)

    def test_both_halves_of_crossing_block_and_cache_update_order(self):
        check_calls(1947, 128, 128, ["keys", "rank", "dense", "indexed"])
        for labels in (
            ["keys", "rank", "indexed"],
            ["keys", "rank", "dense"],
            ["keys", "rank", "indexed", "dense"],
            ["keys", "rank", "dense", "indexed", "indexed"],
        ):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                check_calls(1947, 128, 128, labels)
        with self.assertRaisesRegex(ValueError, "width"):
            check_calls(2048, 128, 8, ["keys", "rank", "indexed"])
        with self.assertRaisesRegex(ValueError, "sequence"):
            check_calls(2048, 1024, 1, ["native", "full", "keys"])

    def test_stream_cannot_end_early_or_change_input(self):
        row = dict(
            prompt=123948,
            tokens=3046,
            passes=[[126993, 1, 1, "keys", "rank", "indexed"]],
            limit=4352,
            effort="off",
            reasoning_chars=0,
            prompt_sha256="0b2aa6fdb730f2fa50bf8bb7f08e394e608a61f04203a6719e835904fe27e2b9",
        )
        check_frame(row, 4352, None)
        with self.assertRaisesRegex(ValueError, "input"):
            check_frame(row, 4352, [])
        with self.assertRaisesRegex(ValueError, "final"):
            check_frame(dict(row, tokens=3047), 4352, None)

    def test_rejects_skipped_cache_updates_and_invalid_shortcuts(self):
        row = dict(
            case="code",
            cached=0,
            prompt=49,
            tokens=384,
            finish="length",
            reasoning_sha256=digest(""),
            answer_sha256="e78539f5616108ec0b6f9cbb549c7002dff26e83b35969e679878d9b30961f82",
        )
        for step, reason in (
            ([0, 1, 1, "native"], "index or cache"),
            ([0, 8, 8, "keys", "dense"], "key-only"),
            ([0, 1024, 1, "native", "keys", "tiled"], "staging"),
            ([7, 1, 1, "native", "keys"], "dimensions"),
        ):
            with (
                self.subTest(step=step),
                self.assertRaisesRegex(ValueError, reason),
                redirect_stdout(StringIO()),
            ):
                check(dict(rows=[dict(row, passes=[step])]))
