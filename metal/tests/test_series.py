"""Check the fresh short-prompt tasks independently of any worker."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from series_suite import fresh_problems, problems  # noqa: E402


class SeriesTests(unittest.TestCase):
    def test_first_example_and_range_on_new_layouts(self):
        self.assertEqual(len(list(problems())), 10)
        distinct = set()
        sizes = {
            "bins": 416,
            "issues": 280,
            "parts": 220,
            "labels": 272,
            "closed": 280,
            "disabled": 220,
        }
        for trial, start in [(1, 101), (2, 901)]:
            cases = list(fresh_problems(trial))
            self.assertEqual(len(cases), 6)
            for key, prompt, target in cases:
                group, kind, number = key.split("/")
                self.assertEqual(int(number), start)
                self.assertEqual(
                    group, "exceptions" if kind in ("closed", "disabled") else "series"
                )
                fence, *rows, end = target.splitlines()
                self.assertTrue(fence.startswith("```"))
                self.assertEqual(end, "```")
                self.assertEqual(len(rows), sizes[kind])
                self.assertIn(
                    f"from {start} to {start + sizes[kind] - 1} inclusive", prompt
                )
                self.assertEqual([line for line in rows if line in prompt], [rows[0]])
                self.assertNotIn(prompt, distinct)
                distinct.add(prompt)
                for i, line in enumerate(rows, start):
                    if kind == "bins":
                        self.assertEqual(
                            line.split(), ["#define", "BIN_" + str(i).zfill(4), str(i)]
                        )
                    elif kind == "labels":
                        self.assertEqual(
                            line, '.label-%d::after { content: "%d"; }' % (i, i)
                        )
                    elif kind in ("parts", "disabled"):
                        enabled = not (kind == "disabled" and i - start in (76, 146))
                        self.assertEqual(
                            json.loads(line),
                            dict(id=i, slug="part-" + str(i), enabled=enabled),
                        )
                    else:
                        value = (
                            "closed"
                            if kind == "closed" and i - start in (76, 146)
                            else "open"
                        )
                        self.assertEqual(
                            line.split("|"),
                            ["", f" [#{i}](issues/{i}) ", f" {value} ", ""],
                        )

    def test_exceptions_are_only_two_changes(self):
        for trial in (1, 2):
            data = {
                k.split("/")[1]: text.splitlines()[1:-1]
                for k, _, text in fresh_problems(trial)
            }
            for a, b in (("issues", "closed"), ("parts", "disabled")):
                self.assertEqual(
                    [
                        i
                        for i, (x, y) in enumerate(zip(data[a], data[b], strict=True))
                        if x != y
                    ],
                    [76, 146],
                )
        with self.assertRaises(ValueError):
            list(fresh_problems(3))
