"""Connect Qwen4's thinking budget to the pinned MLX-LM chat server."""

import dataclasses
from copy import copy

import fastapi
import mlx.core as mx
import pydantic
from mlx_lm.models.cache import ArraysCache, BatchKVCache
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app
from mlx_lm.server_v2.api.openai import route, schema
from mlx_lm.server_v2.engine.core import Engine

from .options import batch_buffers, decode_buffers
from .prefix_cache import RecurrentPromptTrie, allow_cached_turn, learn_branches
from .reasoning import thinking_limit, thinking_processor
from .tool_calls import ToolReply, tool_tokenizer
from .vision import Vision
from .vision_chat import install_image_prefill, with_images


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True)
class GenerationParams(settings.GenerationParams):
    thinking_budget: int | None = None
    speculative: bool = True
    match_greedy: bool = False


class ChatRequest(schema.ChatRequest):
    thinking_budget: int | None = pydantic.Field(default=None, ge=0)
    speculative: bool | None = None
    match_greedy: bool | None = None


router = fastapi.APIRouter(route_class=route.OpenAIRoute)


@router.post("/v1/chat/completions")
@router.post("/chat/completions")
async def chat_completions(
    body: ChatRequest, req: fastapi.Request, state: app.ServerStateDep
):
    body, state = with_images(body, state)
    params = state.config.default_params
    overrides = body.model_dump(
        include={"thinking_budget", "speculative", "match_greedy"}, exclude_none=True
    )
    parse = body.tools and body.tool_choice != "none"
    if overrides or parse:
        # Keep the shared prompt thread pool, which is an init=False field.
        state = copy(state)
    if overrides:
        params = dataclasses.replace(params, **overrides)
        # One request can override the default without changing other clients' settings.
        state.config = state.config.model_copy(update={"default_params": params})
    total = (
        body.max_completion_tokens or body.max_tokens or state.engine.config.max_tokens
    )
    if total > 0 and thinking_limit(total, params.thinking_budget) == 0:
        # With a tiny completion, close reasoning in the prompt so even one token
        # is available to the answer. Keep other template settings and validation.
        kwargs = {
            **(body.chat_template_kwargs or {}),
            "reasoning_effort": "off",
            "enable_thinking": None,
        }
        body = body.model_copy(update={"chat_template_kwargs": kwargs})
    if (
        parse
        and state.tokenizer.tool_call_start == "<tool_call>"
        and state.tokenizer.tool_call_end == "</tool_call>"
        and len(state.tokenizer.tool_call_start_tokens) == 1
        and len(state.tokenizer.tool_call_end_tokens) == 1
    ):
        state.tokenizer = tool_tokenizer(state.tokenizer)
        state.engine = ToolReply(state.engine, state.tokenizer, body.tools)
    return await route.chat_completions(body, req, state)


# Retain the upstream models and raw-completion endpoints and their error handling.
router.routes.extend(
    r for r in route.router.routes if r.endpoint is not route.chat_completions
)


class QwenEngine(Engine):
    def __init__(
        self,
        model,
        tokenizer,
        *,
        config,
        gpu_ple=False,
        drafter=None,
        lookup_width=0,
        draft_width=8,
        batch_cached_turns=False,
        cache_chat_history=False,
        image_lookup=False,
    ):
        super().__init__(model, tokenizer, config=config)
        self.vision = Vision.for_model(model)
        self.image_lookup = image_lookup and self.vision is not None
        # ArraysCache can never trim, even before a rotating KV cache fills.
        self._recurrent_cache = hasattr(model, "make_cache") and any(
            type(layer) is ArraysCache for layer in model.make_cache()
        )
        self._speculation = (drafter, lookup_width, draft_width)
        # Changing a live batch can change its floating-point reductions.
        self._cached_turns = config.decode_concurrency == 1 or batch_cached_turns
        # Cache entries survive the request that created them. Opt in per
        # server so a fast request cannot turn this on for a later chat.
        self._cache_chat_history = cache_chat_history
        self._budget_tokenizer = tokenizer
        self._decode_buffers = decode_buffers(gpu_ple, config.decode_concurrency)
        self._batch_buffers = batch_buffers(gpu_ple, config.decode_concurrency)

    async def start(self):
        await super().start()
        drafter, lookup_width, draft_width = self._speculation
        # MLX-LM constructs the decode queue on its worker during warm-up.
        if self._recurrent_cache:
            store = self._worker._cache_store
            if not isinstance(store._trie, RecurrentPromptTrie):
                # The store keeps its checkpoints and eviction order on a repeated start.
                index = RecurrentPromptTrie()
                index._trie = store._trie._trie
                store._trie = index
                learn_branches(
                    self._worker,
                    record=bool(lookup_width and self._decode_buffers),
                    tokenizer=self._budget_tokenizer,
                    cache_chat_history=self._cache_chat_history,
                )
                if self._cached_turns:
                    allow_cached_turn(self._worker)
        decoding = self._worker._decoding
        if self._decode_buffers:
            decode = decoding.decode

            def decode_with_buffers():
                # There is at most one row. Larger buffers helped through 32K
                # tokens, but gave inconsistent throughput near the 128K limit.
                row = next(iter(decoding._generations.values()), None)
                if row is None or len(row.request.tokens) + row.num_generated > 32_768:
                    return decode()
                # The same worker also runs prefill. Apply these settings only
                # while it submits a decode step, including its MLX evaluation.
                with mx.config.scoped_update(**self._decode_buffers):
                    return decode()

            decoding.decode = decode_with_buffers
        elif self._batch_buffers:
            decode = decoding.decode

            def decode_batch():
                rows = decoding._generations
                if len(rows) < 2 or mx.config.get("MLX_MAX_MB_PER_BUFFER", 50) != 50:
                    return decode()
                # A merged KV cache pads each row to the longest history.
                # Stay inside the tested 128K total, allowing one partially
                # filled 256-token page per row.
                limit = 131_072 // len(rows) + BatchKVCache.step
                if any(
                    len(r.request.tokens) + r.num_generated > limit
                    for r in rows.values()
                ):
                    return decode()
                with mx.config.scoped_update(**self._batch_buffers):
                    return decode()

            decoding.decode = decode_batch
        # Attach the thinking budget at row admission so it is per request.
        add = decoding.add

        def add_with_budget(generation, *, sampler, logits_processors):
            request = generation.request
            if request.text_state == "reasoning":
                limit = thinking_limit(
                    generation.max_tokens,
                    getattr(request.params, "thinking_budget", None),
                )
                processor = thinking_processor(
                    self._budget_tokenizer, len(request.tokens), limit
                )
                logits_processors = [*logits_processors, processor]
            return add(generation, sampler=sampler, logits_processors=logits_processors)

        decoding.add = add_with_budget

        if self.vision is not None:
            install_image_prefill(self._worker)

        if drafter is not None or lookup_width or self.image_lookup:
            from .speculative import SpeculativeDecoding

            self._worker._decoding = SpeculativeDecoding(
                decoding,
                self._model,
                self._budget_tokenizer,
                self._decode_buffers,
                drafter,
                lookup_width,
                draft_width,
                image_lookup=self.image_lookup,
            )
            if drafter is not None:
                from .draft import keep_draft_context

                keep_draft_context(
                    self._worker._cache_store,
                    drafter,
                    context_limit=self._worker._decoding.context_limit,
                )
