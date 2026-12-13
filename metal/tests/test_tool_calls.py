"""Qwen4 tool regressions adapted from upstream 1f02173."""

from types import SimpleNamespace
import unittest

from mlx_lm.generate import TextStateMachine
from mlx_lm.server_v2.chat.tool_call import ToolCallParser
from mlx_lm.server_v2.engine.protocol import (
    FinishReason,
    FinishedEvent,
    TokensEvent,
    Update,
    Usage,
)

from qwengine_mlx.tool_calls import ToolReply, parse_group, tool_tokenizer


def frame(key, value):
    return f"<function=store>\n<parameter={key}>\n{value}\n</parameter>\n</function>"


def schema(key, field):
    return [
        {
            "type": "function",
            "function": {
                "name": "store",
                "parameters": {
                    "$ref": "#/$defs/Args",
                    "$defs": {
                        "Args": {
                            "type": "object",
                            "properties": {key: {"$ref": "#/$defs/Item~1T~0/anyOf/0"}},
                        },
                        "Item/T~": {"anyOf": [field]},
                    },
                },
            },
        }
    ]


class SchemaTests(unittest.TestCase):
    def test_local_array_and_pointer_references(self):
        for kind, value, expected in (
            ("integer", "9007199254740993", 9007199254740993),
            ("string", "000014", "000014"),
            ("string", "null", "null"),
            ("boolean", "false", False),
            ("array", "['a', 'b']", ["a", "b"]),
            ("object", "{'left': 2, 'right': -4}", {"left": 2, "right": -4}),
            ("object", '{"label":"it\'s OK"}', {"label": "it's OK"}),
        ):
            with self.subTest(kind=kind, value=value):
                tools = schema("id", {"type": kind})
                result = parse_group(frame("id", value), tools)
                self.assertEqual(result[0]["arguments"], {"id": expected})

    def test_unresolvable_reference_does_not_recurse_or_fetch(self):
        for value in (
            "#/$defs/Item~1T~0/anyOf/0",
            "#/missing",
            "https://example.invalid",
        ):
            tools = schema("x", {"$ref": value})
            parsed = parse_group(frame("x", "123"), tools)
            self.assertEqual(parsed[0]["arguments"]["x"], "123")

    def test_quoted_closer_and_damaged_siblings(self):
        value = 'end = "</parameter>"'
        parsed = parse_group(frame("code", value), schema("code", {"type": "string"}))
        self.assertEqual(parsed[0]["arguments"]["code"], value)
        for bad in (
            frame("code", "x\n<parameter=code>\n"),
            frame("code", "x</parameter> trailing"),
            frame("code", "x\"</parameter>'"),
            frame("code", "x").replace("</function>", ""),
        ):
            with self.assertRaises(ValueError):
                parse_group(bad, [])


class Tokenizer:
    tool_call_start = "<tool_call>"
    tool_call_end = "</tool_call>"
    tool_call_start_tokens = (7,)
    tool_call_end_tokens = (8,)
    _tool_parser = None

    @property
    def tool_parser(self):
        return self._tool_parser


class ReplyTests(unittest.IsolatedAsyncioTestCase):
    async def collect(
        self,
        reason,
        *,
        last_closed=False,
        prose="",
        parallel=True,
        second="2",
        between="",
    ):
        tokenizer = Tokenizer()
        tools = schema("id", {"type": "integer"})
        parser = ToolCallParser(
            tool_tokenizer(tokenizer), tools=tools, parallel_tool_calls=parallel
        )
        self.assertIsNone(tokenizer.tool_parser)
        usage = Usage(prompt_tokens=10, cached_tokens=0, completion_tokens=32)

        def event(token, **parts):
            return TokensEvent(
                token_ids=(token,), delta=TextStateMachine.Delta(**parts)
            )

        async def updates(handle):
            yield Update(events=[event(1, content=prose), event(7)])
            yield Update(events=[event(8, tool_calls=(frame("id", "1"),))])
            if between:
                yield Update(events=[event(4, content=between)])
            yield Update(events=[event(7)])
            yield Update(
                events=[
                    event(8 if last_closed else 9, tool_calls=(frame("id", second),))
                ],
                end=FinishedEvent(reason=reason, usage=usage),
            )

        engine = SimpleNamespace(submit=None, updates=updates)
        text, values, tokens = "", [], []
        async for update in ToolReply(engine, tokenizer, tools).updates(0):
            if not tokens:
                self.assertEqual(update.events[0].delta.content, prose)
            for part in update.events:
                tokens.extend(part.token_ids)
                body, calls = parser.parse(part.delta)
                text += body
                values.extend(c.arguments["id"] for c in calls)
                if calls:
                    self.assertIsNotNone(update.end)
        self.assertIs(update.end.usage, usage)
        middle = [4] if between else []
        self.assertEqual(tokens, [1, 7, 8, *middle, 7, 8 if last_closed else 9])
        return text, values

    async def test_only_model_eos_finishes_the_last_parallel_call(self):
        self.assertEqual(await self.collect(FinishReason.EOS), ("", [1, 2]))
        self.assertEqual(
            await self.collect(FinishReason.EOS, parallel=False), ("", [1])
        )
        self.assertEqual(
            await self.collect(FinishReason.LENGTH, last_closed=True, prose="Here."),
            ("Here.", [1, 2]),
        )
        for reason in (
            FinishReason.LENGTH,
            FinishReason.STOP_STRING,
            FinishReason.CANCELLED,
        ):
            visible, calls = await self.collect(reason)
            self.assertEqual(calls, [])
            self.assertIn(frame("id", "1"), visible)
            self.assertTrue(visible.endswith(frame("id", "2")))

    def test_truncated_function_before_complete_call_is_one_literal(self):
        # Upstream fe14c83. The second opener arrives before the first
        # function has closed. Do not dispatch the complete suffix.
        t = Tokenizer()
        stream = TextStateMachine(
            {
                "normal": [(t.tool_call_start, "tool")],
                "tool": [(t.tool_call_end, None)],
            }
        )
        start, end = t.tool_call_start, t.tool_call_end
        valid = start + frame("id", "2") + end
        tools = schema("id", {"type": "integer"})
        parser = ToolCallParser(tool_tokenizer(t), tools=tools)
        _, calls = parser.parse(stream.reader().finish(valid))
        self.assertEqual([call.arguments for call in calls], [{"id": 2}])
        first = start + frame("id", "1")[:-1]
        for boundary in ("", end, end + "\n"):
            text = first + boundary + valid
            # Also split across the malformed end and the next opener.
            for split in range(
                len(first) - len("</function"), len(first + boundary + start) + 1
            ):
                with self.subTest(boundary=boundary, split=split):
                    reader = stream.reader()
                    delta = reader.feed(text[:split]) + reader.finish(text[split:])
                    self.assertEqual(len(delta.tool_calls), 1 if not boundary else 2)
                    with self.assertRaises(ValueError):
                        parse_group((end + "\n" + start).join(delta.tool_calls), tools)
        # Observe the actual MLX-LM fallback for the adjacent markers.
        with self.assertLogs("mlx_lm.server_v2.chat.tool_call", level="WARNING"):
            result = parser.parse(stream.reader().finish(first + valid))
        self.assertEqual(result, (first + valid, []))

    async def test_preserve_complete_calls_and_intervening_text(self):
        # satellitedown/qwengine#22. MLX-LM sends these as independent
        # events, so the client can keep both the text and the calls.
        for text in ("</think>", "</parameter>", "Next result"):
            self.assertEqual(
                await self.collect(FinishReason.EOS, last_closed=True, between=text),
                (text, [1, 2]),
            )
            visible, calls = await self.collect(FinishReason.EOS, between=text)
            self.assertIn(text, visible)
            self.assertEqual(calls, [])

    async def test_short_literal_prefix_survives_closed_tool_calls(self):
        # Upstream 2e685d5 and 0d18fff. MLX receives a dedicated opener
        # token. No part of an earlier literal belongs to the function.
        for fragment in ("<", "<t", "</"):
            for separator in " \t\r\n":
                prose = "For x" + fragment + separator
                with self.subTest(prose=prose):
                    self.assertEqual(
                        await self.collect(
                            FinishReason.EOS, last_closed=True, prose=prose
                        ),
                        (prose, [1, 2]),
                    )

    async def test_keep_untrusted_suffixes_literal(self):
        for kwargs in ({"prose": "Example: "}, {"second": "xyz"}):
            literal, calls = await self.collect(FinishReason.EOS, **kwargs)
            self.assertEqual(calls, [])
            self.assertIn("<tool_call>", literal)
            self.assertFalse(literal.endswith("</tool_call>"))
