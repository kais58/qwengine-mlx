"""Check answer keys, exact integer types and complete paired streams."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import io
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
import answer_suite as suite  # noqa: E402


def independent(task, instruction, data):
    if task == "ledger":
        result = [0] * 4
        for name, amount, status in data:
            if status != "no":
                result[ord(name) - ord("A")] += amount
        return result
    if task == "ranking":
        # Stable sorts starting with the lowest priority field.
        numeric = sorted(data)
        penalties = sorted(numeric, key=lambda v: v[2])
        return [row[0] for row in sorted(penalties, key=lambda v: v[1], reverse=True)]
    if task == "cart":
        return [
            next(price for sku, price in data["catalog"] if sku == item) * units
            for item, units in data["cart"]
        ]
    if task == "status":
        return sorted(
            {
                k
                for k, _ in data
                if next(v for t, v in reversed(data) if k == t) == "open"
            }
        )
    if task == "loop":
        start = int(re.search(r"state = (\d+)", instruction)[1])
        return [
            (start * (2**i) + sum(x * 2**k for k, x in enumerate(reversed(data[:i]))))
            % 17
            for i in range(1, len(data) + 1)
        ]
    if task == "queue":
        return [
            max(
                data[j][0] + sum(run for _, run in data[j : i + 1])
                for j in range(i + 1)
            )
            for i in range(len(data))
        ]
    raise ValueError(task)


def fake_result():
    stream = io.BytesIO()
    stream.status = 200
    stream.headers = SimpleNamespace(get_content_type=lambda: "text/event-stream")

    def send(choices, usage=None):
        data = dict(
            model="qwen4",
            object="chat.completion.chunk",
            id="reply",
            choices=choices,
            usage=usage,
        )
        stream.write(b"data: " + json.dumps(data).encode() + b"\n\n")

    def choice(delta, finish_reason=None):
        send([dict(delta=delta, finish_reason=finish_reason, index=0)])

    choice(dict(role="assistant", content=""))
    choice(dict(content="[]"))
    choice({}, "stop")
    send(
        [],
        dict(
            prompt_tokens=22,
            completion_tokens=2,
            total_tokens=24,
            prompt_tokens_details=dict(cached_tokens=0),
        ),
    )
    stream.write(b"data: [DONE]\n")
    stream.seek(0)
    return stream


class AnswerTests(unittest.TestCase):
    def test_all_seventy_two_unique_inputs(self):
        seen = set()
        for i in range(12):
            for task, instruction, data, answer in suite.problems(i):
                self.assertEqual(answer, independent(task, instruction, data))
                seen.add((instruction, json.dumps(data)))
        self.assertEqual(len(seen), 72)
        keys = Counter()
        for i in range(1, 7):
            for _, messages, effort, _ in suite.cases(i):
                keys[messages[0]["content"], effort] += 1
        self.assertEqual((len(keys), set(keys.values())), (144, {1}))

    def test_exact_types_and_no_extra_text(self):
        self.assertEqual(suite.answer(" \n [1, 0] ", [1, 0]), (True, True))
        self.assertEqual(suite.answer("[0,1]", [1, 0]), (True, False))
        self.assertEqual(suite.answer("[]", []), (True, True))
        for text in [
            "[true,false]",
            '[1,"0"]',
            "[1.0,0]",
            '{"a":[1,0]}',
            "Answer [1,0]",
            "[1,0] trailing",
            "[1,0",
        ]:
            self.assertEqual(suite.answer(text, [1, 0]), (False, False))

    def test_actual_request_body_and_one_content_event(self):
        with TemporaryDirectory() as root:
            args = SimpleNamespace(output=Path(root) / "unused", trial=1)
            with (
                patch.object(
                    suite,
                    "worker",
                    return_value=nullcontext(("http://127.0.0.1/unused", "f" * 64)),
                ),
                patch.object(
                    suite.request, "urlopen", side_effect=lambda *a, **k: fake_result()
                ),
            ):
                trial = suite.measure(args, "fast")
            self.assertEqual(len(trial["rows"]), 24)
            for row, case in zip(trial["rows"], suite.cases(1), strict=True):
                self.assertEqual(len(row["us"]), 3)
                self.assertEqual(
                    suite.check_row(row, case, True)["correct"], case[3] == []
                )
                with self.assertRaises(ValueError):
                    suite.check_row(row, case, False)
            changed = deepcopy(row)
            changed["text"] = "[1]"
            with self.assertRaises(ValueError):
                suite.check_row(changed, case, True)
            changed = {**row, "cached": 10}
            with self.assertRaises(ValueError):
                suite.check_row(changed, case, True)

    def test_unchanged_text_can_be_wrong_and_reformatted_text_correct(self):
        def example(name, text):
            ok, correct = suite.answer(text, [1])
            return dict(
                text=text,
                case=name,
                answer_sha256=suite.digest(text),
                tokens=12,
                reasoning_sha256=suite.digest(""),
                finish="stop",
                valid=ok,
                correct=correct,
                us=[0, 500_000, 1_000_000],
            )

        older = [example("A", "[2]"), example("B", "[1]"), example("C", "[1]")]
        faster = [example("A", "[2]"), example("B", " [1]"), example("C", "[]")]
        result = suite.summarize(faster, older)
        self.assertEqual(
            (result["same_answer"], result["correct"], result["hurt"]), (1, 1, 1)
        )
        self.assertEqual(result["correct_per_minute"], 20)


if __name__ == "__main__":
    unittest.main()
