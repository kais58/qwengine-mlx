import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import mlx.core as mx
from mlx import nn
from mlx_lm.generate import generate_step
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app

from qwengine_mlx import chat
from qwengine_mlx.cli import verified_stream
from qwengine_mlx.reasoning import thinking_limit, thinking_processor


class ThinkingBudgetTests(unittest.TestCase):
    tokenizer = SimpleNamespace(think_start_id=1, think_end_id=2)

    def scores(self, prompt, generated, budget):
        process = thinking_processor(self.tokenizer, len(prompt), budget)
        return process(mx.array(prompt + generated), mx.zeros((1, 6))).tolist()[0]

    def test_limits_leave_answer_space(self):
        self.assertEqual(thinking_limit(384), 96)
        self.assertEqual(thinking_limit(16384), 2048)
        self.assertEqual(thinking_limit(64, 12), 12)
        self.assertEqual(thinking_limit(64, 1000), 62)
        self.assertEqual(thinking_limit(1, 1000), 0)

    def test_force_close_only_at_deadline_in_current_turn(self):
        # The end marker in an earlier turn must not suppress the forced close.
        prompt = [1, 4, 2, 5, 1]
        self.assertEqual(self.scores(prompt, [4], 2), [0] * 6)
        forced = [-float("inf")] * 6
        forced[self.tokenizer.think_end_id] = 0
        self.assertEqual(self.scores(prompt, [4, 5], 2), forced)

    def test_cli_decode_after_chunked_prefill(self):
        class AlwaysWord(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = []

            def __call__(self, inputs, cache=None):
                scores = mx.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
                return mx.broadcast_to(scores, (*inputs.shape, 6))

        prompt = mx.array([5, 2, 4, 1])
        tokens = generate_step(
            prompt,
            AlwaysWord(),
            max_tokens=6,
            prefill_step_size=2,
            logits_processors=[thinking_processor(self.tokenizer, prompt.size, 2)],
        )
        self.assertEqual([int(token) for token, _ in tokens], [3, 3, 2, 3, 3, 3])

    def test_preserve_natural_close_and_block_late_reopening(self):
        prompt = [4, 1]
        ordinary = [0, -float("inf"), 0, 0, 0, 0]
        self.assertEqual(self.scores(prompt, [2, 4], 2), ordinary)
        self.assertEqual(self.scores(prompt, [4, 4, 2], 2), ordinary)
        self.assertEqual(self.scores(prompt, [2, 1], 2)[4], -float("inf"))

    def test_verified_cli_leaves_anchor_and_preserves_greedy_chunks(self):
        calls = []
        model = SimpleNamespace(
            make_cache=list, model=lambda ids, cache: calls.append(ids[0].tolist())
        )
        tokenizer = SimpleNamespace(
            detokenizer=SimpleNamespace(finalize=lambda: None, last_segment=""),
            eos_token_ids=[2],
        )
        tokens = list(range(1100))
        for match, sizes in [(True, [256, 256, 256, 256, 75]), (False, [1024, 75])]:
            args = SimpleNamespace(
                max_new=2,
                thinking_budget=None,
                match_greedy=match,
                prompt_lookup=64,
                draft_width=8,
            )
            calls.clear()
            with (
                patch("mlx_lm.generate.wired_limit"),
                patch("qwengine_mlx.speculative.VerifiedRow") as row,
            ):
                row.return_value.advance.return_value = [2]
                (reply,) = verified_stream(model, tokenizer, tokens, args, None, False)
                self.assertEqual(reply.finish_reason, "stop")
            self.assertEqual([len(part) for part in calls], sizes)
            self.assertEqual(sum(calls, []), tokens[:-1])
            self.assertTrue(row.call_args.args[1].is_prefilled)


class RequestBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_copy_override_leaves_default_greedy_matching_intact(self):
        config = settings.ServerConfig(
            model_id="qwen4", default_params=chat.GenerationParams(match_greedy=True)
        )
        state = app.ServerState(
            engine=SimpleNamespace(config=settings.EngineConfig()),
            tokenizer=None,
            config=config,
        )
        for options, expected in (
            ({}, True),
            ({"match_greedy": False}, False),
            ({}, True),
        ):
            request = chat.ChatRequest(
                messages=[{"role": "user", "content": "Edit this file."}],
                temperature=0,
                max_tokens=4096,
                **options,
            )
            with patch.object(
                chat.route, "chat_completions", new_callable=AsyncMock
            ) as upstream:
                await chat.chat_completions(request, None, state)
            sent = upstream.await_args.args[2]
            self.assertIs(sent.config.default_params.match_greedy, expected)
            self.assertTrue(sent.config.default_params.speculative)
            self.assertIs(sent.prompts, state.prompts)
            self.assertTrue(state.config.default_params.match_greedy)

    async def test_one_token_completion_uses_a_closed_prompt(self):
        config = settings.ServerConfig(
            model_id="qwen4", default_params=chat.GenerationParams()
        )
        state = app.ServerState(
            engine=SimpleNamespace(config=settings.EngineConfig()),
            tokenizer=None,
            config=config,
        )
        body = chat.ChatRequest(
            messages=[{"role": "user", "content": "2+2?"}],
            reasoning_effort="high",
            thinking_budget=12,
            speculative=False,
            match_greedy=True,
            max_completion_tokens=1,
            max_tokens=128,
        )
        with patch.object(
            chat.route, "chat_completions", new_callable=AsyncMock
        ) as upstream:
            await chat.chat_completions(body, None, state)
        forwarded, _, per_request = upstream.await_args.args
        self.assertIs(per_request.prompts, state.prompts)
        self.assertEqual(forwarded.chat_template_kwargs["reasoning_effort"], "off")
        self.assertEqual(per_request.config.default_params.thinking_budget, 12)
        self.assertFalse(per_request.config.default_params.speculative)
        self.assertTrue(state.config.default_params.speculative)
        self.assertTrue(per_request.config.default_params.match_greedy)
        self.assertFalse(state.config.default_params.match_greedy)
        self.assertIsNone(state.config.default_params.thinking_budget)
