"""Check the four-way greedy file experiment without using MLX."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
import order_files as order  # noqa: E402


class OrderTests(unittest.TestCase):
    def test_every_case_uses_both_prompts_and_both_modes_in_each_slot(self):
        slots = Counter()
        requests = list(order.requests())
        self.assertEqual(len(requests), 128)
        for i, (trial, kind, profile, first, body, target) in enumerate(requests):
            cases = list(order.cases(trial))
            _, temperature, prompt, answer = next(x for x in cases if x[0] == kind)
            self.assertEqual((temperature, target), (0, answer))
            instruction, source = prompt.split("\n", 1)
            text = body["messages"][0]["content"]
            self.assertEqual(text, source + "\n" + instruction if first else prompt)
            if profile == "matching":
                self.assertNotIn("match_greedy", body)
            else:
                self.assertIs(body["match_greedy"], False)
            slots[(kind, i % 4, profile, first)] += 1
        self.assertEqual(len(slots), 64)
        self.assertEqual(set(slots.values()), {2})

    def test_grades_full_file_and_rejects_unpaired_inputs_and_hits(self):
        rows = []
        for item in order.requests():
            row = order.label(*item)
            row.update(
                worker="b" * 64,
                ns=12,
                prompt=10,
                cached=0,
                finish="stop",
                tokens=12,
                expected=12,
                answer=order.digest(item[-1]),
            )
            rows.append(row)
        rows[0].update(miss="one extra byte", answer=order.digest("one extra byte"))
        with redirect_stdout(StringIO()):
            grades = order.check(rows)
        self.assertFalse(grades["matching", False][1, "sql"][0])
        self.assertTrue(grades["matching", True][1, "sql"][0])
        for changes in (
            dict(cached=1),
            dict(miss="other"),
            dict(profile="fast"),
            dict(worker="a" * 64),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                order.check([rows[0] | changes, *rows[1:]])
