"""Exercise the MLX-LM variations of upstream's single-reply SSE checks."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
from stream_checks import read_chat_stream  # noqa: E402


def event(**fields):
    return dict(model="qwen4", object="chat.completion.chunk", id="reply", **fields)


def choice(*, finish=None, index=0, **delta):
    return event(
        choices=[dict(index=index, finish_reason=finish, delta=delta)], usage=None
    )


OPEN = choice(role="assistant", content="")
TEXT = choice(content="Hello")
STOP = choice(finish="stop")
SUMMARY = event(
    choices=[], usage=dict(prompt_tokens=3, completion_tokens=5, total_tokens=8)
)


def parse(*chunks, done=True):
    texts = []
    data = [b": keepalive\n", b"\n"] + [
        b"data: " + json.dumps(v).encode() for v in chunks
    ]
    if done:
        data.append(b"data: [DONE]\n")
    outcome = read_chat_stream(
        data, "qwen4", 5, lambda text, thought: texts.append((text, thought))
    )
    return outcome, texts


class StreamTests(unittest.TestCase):
    def test_mlx_may_bundle_the_reasoning_boundary_and_name_it_twice(self):
        chunk = choice(content="A", reasoning="B", reasoning_content="B")
        result, texts = parse(OPEN, chunk, TEXT, STOP, SUMMARY)
        self.assertEqual(texts, [("A", "B"), ("Hello", "")])
        self.assertEqual(result, ("stop", SUMMARY["usage"], []))

    def test_requires_a_single_well_formed_reply(self):
        for wrong in (
            {"id": ""},
            {"id": 1},
            {"object": "chat.completion"},
            {"model": "other"},
            {"id": "wrong"},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                parse(OPEN, TEXT, {**TEXT, **wrong}, STOP, SUMMARY)
        for items in (
            [TEXT, STOP, SUMMARY],
            [OPEN, choice(index=False, content="x"), STOP, SUMMARY],
            [OPEN, TEXT, {"error": {"code": "failed"}}, STOP, SUMMARY],
            [OPEN, choice(), STOP, SUMMARY],
            [OPEN, TEXT, choice(reasoning_content="bad"), STOP, SUMMARY],
            [OPEN, choice(reasoning="a", reasoning_content="b"), STOP, SUMMARY],
            [OPEN, OPEN, STOP, SUMMARY],
            [OPEN, TEXT, STOP, STOP, SUMMARY],
            [OPEN, TEXT, STOP, TEXT, SUMMARY],
            [OPEN, TEXT, STOP, SUMMARY, SUMMARY],
            [OPEN, TEXT, SUMMARY, STOP],
            [OPEN, TEXT, STOP],
            [OPEN, TEXT, choice(finish="tool_calls"), SUMMARY],
            [OPEN, TEXT, choice(finish="length", content="trailing"), SUMMARY],
        ):
            with self.subTest(items=items), self.assertRaises(ValueError):
                parse(*items)
        with self.assertRaisesRegex(ValueError, "DONE"):
            parse(OPEN, TEXT, STOP, SUMMARY, done=False)

    def test_rejects_mismatched_counts(self):
        for bad in (
            dict(total_tokens=10),
            dict(completion_tokens=6, total_tokens=9),
            dict(prompt_tokens=True, total_tokens=6),
            dict(prompt_tokens_details=dict(cached_tokens=4)),
        ):
            summary = event(choices=[], usage={**SUMMARY["usage"], **bad})
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(OPEN, TEXT, STOP, summary)

    def test_streamed_tools_and_unique_indices(self):
        fn = dict(name="get_weather", arguments=json.dumps(dict(city="York")))
        a, b = [
            dict(type="function", index=i, id=f"call-{i}", function=fn) for i in (0, 1)
        ]
        end = choice(finish="tool_calls")
        first = choice(tool_calls=[a])
        result, _ = parse(OPEN, TEXT, first, choice(tool_calls=[b]), end, SUMMARY)
        self.assertEqual(result[2], [a, b])
        result, _ = parse(OPEN, choice(tool_calls=[a, b]), end, SUMMARY)
        self.assertEqual(result[2], [a, b])
        for calls in (
            [],
            [b, a],
            [dict(a, index=False)],
            [dict(a, id=2)],
            [a, dict(b, id=a["id"])],
            [dict(a, function=dict(fn, arguments="[]"))],
        ):
            with self.subTest(calls=calls), self.assertRaises(ValueError):
                parse(OPEN, choice(tool_calls=calls), end, SUMMARY)
        with self.assertRaises(ValueError):
            parse(OPEN, first, STOP, SUMMARY)
