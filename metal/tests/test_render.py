"""Prompt checkpoint reuse must leave the actual MLX-LM request intact."""

import asyncio
import unittest
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app
from mlx_lm.server_v2.chat import rendering
from mlx_lm.server_v2.engine import errors

from qwengine_mlx.render import PromptReuse, supports_reuse


class Inline:
    def run(self, fn, *args, **kw):
        return fn(*args, **kw)


class Tokenizer:
    has_chat_template = True
    has_tool_calling = True
    has_thinking = True
    response_initial_state = None
    think_start = "<think>"

    def __init__(self, *, marker=True, change=False, barrier=None):
        self.marker = marker
        self.change = change
        self.barrier = barrier
        self.probes = []
        self.suffixes = []
        self.decodes = 0

    def apply_chat_template(
        self, messages, *, tokenize=True, add_generation_prompt, **kw
    ):
        text = messages[0]["content"]
        if not add_generation_prompt and self.change:
            text = "changed" + text
        if not add_generation_prompt and self.barrier and not tokenize:
            self.barrier.wait(timeout=5)
        suffix = "\n<think>" if add_generation_prompt else "\n."
        if not tokenize:
            return text + "<|im_end|>" + suffix
        if not add_generation_prompt:
            self.probes.append(text)
        marker = [248046] if self.marker else list(map(ord, "<|im_end|>"))
        return list(map(ord, text)) + marker + list(map(ord, suffix))

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        self.suffixes.append(text)
        return list(map(ord, text))

    def decode(self, ids):
        self.decodes += 1
        return "".join("<|im_end|>" if i == 248046 else chr(i) for i in ids)


def build(queue, tokenizer, prompt="é🙂木" * 600, **kw):
    return queue.run(
        rendering.from_messages,
        tokenizer,
        [{"role": "user", "content": prompt}],
        params=settings.GenerationParams(),
        **kw,
    )


class RenderTests(unittest.TestCase):
    def test_accepts_only_known_implementation(self):
        self.assertFalse(supports_reuse(Tokenizer()))
        self.assertFalse(supports_reuse(SimpleNamespace(_tokenizer=None)))

    def test_reuse_only_changes_probe(self):
        tokenizer = Tokenizer()
        queue = PromptReuse(Inline(), tokenizer)
        request = build(queue, tokenizer)
        self.assertEqual(request, build(Inline(), Tokenizer()))
        self.assertTrue(request.checkpoints)
        self.assertEqual(request.text_state, "reasoning")
        self.assertEqual(tokenizer.suffixes, ["\n."])
        self.assertEqual(tokenizer.probes, [])
        self.assertEqual(tokenizer.decodes, 1)
        self.assertIsNone(queue.view.saved)

    def test_fallback_for_different_prefix_short_or_no_atomic_end(self):
        for tokenizer, prompt in (
            (Tokenizer(change=True), "x" * 1024),
            (Tokenizer(), "short"),
            (Tokenizer(marker=False), "x" * 1024),
        ):
            queue = PromptReuse(Inline(), tokenizer)
            result = build(queue, tokenizer, prompt)
            self.assertEqual(tokenizer.suffixes, [])
            self.assertEqual(len(tokenizer.probes), 1)
            self.assertEqual(result, build(Inline(), tokenizer, prompt))

    def test_other_calls_bypass_reuse(self):
        tokenizer = Tokenizer()
        queue = PromptReuse(Inline(), tokenizer)
        other = Tokenizer()
        for base, kw in (
            (tokenizer, {"tools": [{"type": "function"}]}),
            (tokenizer, {"template_kwargs": {"custom": True}}),
            (other, {}),
        ):
            self.assertEqual(build(queue, base, **kw), build(Inline(), base, **kw))
            self.assertFalse(base.suffixes)
        self.assertIs(queue.run(lambda t: t, tokenizer), tokenizer)

    def test_failed_request_releases_state(self):
        tokenizer = Tokenizer()
        queue = PromptReuse(Inline(), tokenizer)
        with patch.object(rendering, "_text_state", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                build(queue, tokenizer)
        self.assertIsNone(queue.view.saved)
        with patch.object(tokenizer, "apply_chat_template", side_effect=ValueError):
            with self.assertRaises(errors.InvalidRequestError):
                build(queue, tokenizer)
        self.assertIsNone(queue.view.saved)
        self.assertEqual(build(queue, tokenizer), build(Inline(), Tokenizer()))


class ThreadTests(unittest.IsolatedAsyncioTestCase):
    async def test_overlapping_prompts(self):
        tokenizer = Tokenizer(barrier=Barrier(4))
        pool = app.PromptQueue(num_threads=4)
        self.addCleanup(pool._executor.shutdown)
        queue = PromptReuse(pool, tokenizer)
        prompts = [chr(97 + i) * (1024 + i) for i in range(12)]
        actual = await asyncio.gather(*(build(queue, tokenizer, p) for p in prompts))
        self.assertEqual(actual, [build(Inline(), Tokenizer(), p) for p in prompts])
        self.assertEqual(len(tokenizer.suffixes), 12)
        self.assertFalse(tokenizer.probes)
