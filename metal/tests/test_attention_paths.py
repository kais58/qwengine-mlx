"""Validate the attention path observer independently of the worker."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_attention_paths import compress, check  # noqa: E402
from edit_suite import digest  # noqa: E402


class PathTests(unittest.TestCase):
    def test_groups_must_include_all_ten_matching_layers(self):
        line = '[0, 128, 128, "keys", "dense"]'
        self.assertEqual(compress([line] * 10), [[0, 128, 128, "keys", "dense"]])
        for lines in ([], [line] * 9, [line] * 9 + ["[1]"]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                compress(lines)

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
