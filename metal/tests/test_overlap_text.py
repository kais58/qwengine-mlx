"""Test relative launch windows and the distinction between queueing and stalls."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import overlap_text as check  # noqa: E402


def example(index):
    size, first = check.CASES[index]
    shape = [630, 10] if size == 8192 else [2410, 36]
    messages, tags = check.inputs(1, index, *shape)
    lookup = json.dumps(tags)

    def response(name):
        code = name == "code"
        return dict(
            case="decode/" + name,
            limit=768 if code else 64,
            effort="off",
            prompt_sha256=check.digest(json.dumps(messages[name], sort_keys=True)),
            answer_sha256=check.digest("sample" if code else lookup),
            reasoning_sha256=check.digest(""),
            reasoning_chars=0,
            finish="length" if code else "stop",
            prompt=61 if code else size,
            cached=0,
            tokens=768 if code else 24,
        )

    c, b = response("code"), response("read")
    if first == "code":
        c["us"] = [100, 1200, 301200, 901200, 901500]
        b["us"] = [182200, 850000, 860000, 860100]
    else:
        c["us"] = [check.delay(size, first) + 1000, 950000, 980000, 980100]
        b["us"] = [0, 850000, 860000, 860100]
    return dict(code=c, read=b, shape=shape, lookup=lookup)


class OverlapTests(unittest.TestCase):
    def test_code_pause_across_read(self):
        for i in (0, 2):
            result = check.validate_pair(1, i, example(i))
            self.assertEqual(result["gaps_during_read"], 2)
            self.assertEqual(result["code_gap_ms"], 600)
            self.assertEqual(result["both_s"], 0.9014)
            self.assertTrue(result["correct"])

    def test_queued_code_no_gap(self):
        for i in (1, 3):
            result = check.validate_pair(1, i, example(i))
            self.assertEqual(result["gaps_during_read"], 0)
            self.assertEqual(result["code_gap_ms"], 30)
            self.assertEqual(result["longest_during_read_ms"], 0)

    def test_incomplete_wrong_or_changed(self):
        data = example(0)
        for key, changes in (
            ("read", dict(us=[999000, 1000000, 1010000, 1015000])),
            ("read", dict(us=[241200, 850000, 860000, 860100])),
            ("code", dict(tokens=767)),
            ("code", dict(reasoning_chars=1)),
            ("read", dict(answer_sha256=check.digest("[]"))),
            ("read", dict(cached=1)),
            ("code", dict(finish="stop")),
        ):
            item = deepcopy(data)
            item[key].update(changes)
            with self.subTest(key=key, changes=changes), self.assertRaises(ValueError):
                check.validate_pair(1, 0, item)
        for reply in (
            "[]",
            "bad JSON",
            json.dumps(list(map(float, json.loads(data["lookup"])))),
        ):
            data["lookup"] = reply
            data["read"]["answer_sha256"] = check.digest(reply)
            self.assertFalse(check.validate_pair(1, 0, data)["correct"])
