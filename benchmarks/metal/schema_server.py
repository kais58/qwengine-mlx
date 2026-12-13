"""Experimental loopback benchmark route sharing the normal MLX scheduler and weights."""

import dataclasses
import json
import re
from pathlib import Path

import fastapi
import mlx.core as mx
import numpy as np
import pydantic
from mlx_lm.server_v2.api import app
from mlx_lm.server_v2.api.openai import route

from qwengine_mlx import chat, server


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True)
class SchemaParams(chat.GenerationParams):
    # None means ordinary text. The JSON string "null" selects json_object.
    benchmark_format: str | None = None
    benchmark_tool_names: tuple[str, ...] = ()


def can_force(request, processors):
    params = request.params
    return (
        request.text_state != "reasoning"
        and not processors
        and params.temperature == 0
        and params.logprobs is None
        and not params.xtc_probability
    )


def known_token(logits, token):
    # As in upstream ce2e042, a forced ID needs no vocabulary projection.
    # Keep the MLX batch and all cache updates. When every row is known,
    # the lazy graph has no dependency on the head. Uncertain rows still
    # evaluate the original batch and its original reduction order.
    forced = mx.full(logits.shape, -float("inf"), dtype=logits.dtype)
    forced[..., token] = 0
    return forced


def only_choice(words):
    active = np.flatnonzero(words)
    if len(active) == 1:
        word = int(words[active[0]])
        if word & (word - 1) == 0:
            return int(active[0]) * 32 + word.bit_length() - 1
    return None


def mask_processor(matcher, prompt_size, *, force=False, eos=()):
    consumed = prompt_size

    def process(tokens, logits):
        nonlocal consumed
        # MLX pipelines one lookahead step, even after the sampled stop token.
        if matcher.finished:
            return logits
        if tokens.size > consumed:
            for token in tokens[consumed:].tolist():
                matcher.advance(token)
            consumed = tokens.size
            if force and matcher.finished and token in eos:
                # MLX-LM is computing the unused lookahead after the stop ID.
                # The worker will still extract the complete cache on removal.
                return known_token(logits, token)
        if matcher.waiting or matcher.finished:
            return logits
        words = matcher.mask()
        width = logits.shape[-1]
        # Bound deferred cache work when many consecutive tokens are forced.
        if force and (consumed - prompt_size) % 8 != 7:
            token = only_choice(words)
            if token is not None and token < width:
                return known_token(logits, token)
        bits = np.unpackbits(words.view(np.uint8), bitorder="little")
        if bits.size < width:
            bits = np.pad(bits, (0, width - bits.size))
        return mx.where(mx.array(bits[:width], dtype=mx.bool_), logits, -float("inf"))

    return process


def tool_processor(tokenizer, names, prompt_size, *, force=False):
    # Mask the opening Qwen4 call up to an allowed function name. The model
    # writes its arguments and closing tags, and MLX-LM parses the actual call.
    prefixes = [
        tokenizer.encode(f"<tool_call>\n<function={name}>\n", add_special_tokens=False)
        for name in names
    ]
    candidates = prefixes
    position = 0
    finished = False

    def process(tokens, logits):
        nonlocal candidates, position, finished
        if finished:
            return logits
        generated = tokens.size - prompt_size
        if generated:
            if generated != position + 1:
                raise ValueError("Tool prefix token history was discontinuous")
            previous = tokens[-1].item()
            candidates = [ids for ids in candidates if ids[position] == previous]
            position += 1
        if any(len(ids) == position for ids in candidates):
            finished = True
            return logits
        allowed = sorted({ids[position] for ids in candidates})
        if force and position % 8 != 7 and len(allowed) == 1:
            return known_token(logits, allowed[0])
        masked = mx.full_like(logits, -float("inf"))
        masked[..., allowed] = logits[..., allowed]
        return masked

    return process


class SchemaEngine(chat.QwenEngine):
    def __init__(self, model, tokenizer, *, config, gpu_ple=False, **options):
        super().__init__(model, tokenizer, config=config, gpu_ple=gpu_ple, **options)
        import qwbench_schema

        path = Path(tokenizer.name_or_path)
        self.vocab = qwbench_schema.Vocabulary(
            *(
                (path / name).read_text()
                for name in (
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "generation_config.json",
                )
            )
        )

    async def start(self):
        await super().start()
        decoding = self._worker._decoding
        add = decoding.add

        def add_with_schema(generation, *, sampler, logits_processors):
            request = generation.request
            fmt = getattr(request.params, "benchmark_format", None)
            names = getattr(request.params, "benchmark_tool_names", ())
            force = can_force(request, logits_processors)
            if names:
                logits_processors = [
                    *logits_processors,
                    tool_processor(
                        self._budget_tokenizer, names, len(request.tokens), force=force
                    ),
                ]
            if fmt is not None:
                schema = None if fmt == "null" else fmt
                matcher = self.vocab.compile(schema, request.text_state == "reasoning")
                logits_processors = [
                    *logits_processors,
                    mask_processor(
                        matcher,
                        len(request.tokens),
                        force=force,
                        eos=generation.eos_token_ids,
                    ),
                ]
            return add(generation, sampler=sampler, logits_processors=logits_processors)

        decoding.add = add_with_schema


router = fastapi.APIRouter(route_class=route.OpenAIRoute)


@router.post("/benchmark/v1/chat/completions")
async def constrained(
    body: chat.ChatRequest, req: fastapi.Request, state: app.ServerStateDep
):
    if body.tool_choice == "required" or isinstance(body.tool_choice, dict):
        tools = body.tools or []
        names = tuple((t.get("function") or {}).get("name", "") for t in tools)
        if not names or any(
            not isinstance(n, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", n)
            for n in names
        ):
            raise route.http.APIError(
                400, "Expected declared function tools", param="tools"
            )
        if (
            body.reasoning_effort != "off"
            or body.response_format is not None
            or body.chat_template_kwargs
        ):
            raise route.http.APIError(
                400,
                "Tool benchmark requires reasoning off and the standard template",
                param="tool_choice",
            )
        if isinstance(body.tool_choice, dict):
            choice = body.tool_choice
            name = (choice.get("function") or {}).get("name")
            if choice.get("type") != "function" or name not in names:
                raise route.http.APIError(
                    400, "Unknown function choice", param="tool_choice"
                )
            names = (name,)
        params = dataclasses.replace(
            state.config.default_params, benchmark_tool_names=names
        )
        config = state.config.model_copy(update={"default_params": params})
        body = body.model_copy(update={"tool_choice": "auto"})
        return await chat.chat_completions(
            body, req, dataclasses.replace(state, config=config)
        )

    fmt = body.response_format or {}
    try:
        if fmt == {"type": "json_object"}:
            spec = None
        elif fmt.get("type") == "json_schema" and isinstance(
            fmt["json_schema"]["schema"], dict
        ):
            spec = json.dumps(fmt["json_schema"]["schema"])
        else:
            raise ValueError("Expected json_object or json_schema")
        state.engine.vocab.compile(spec)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise route.http.APIError(
            400, str(exc), param="response_format", code="invalid_schema"
        ) from exc

    params = dataclasses.replace(
        state.config.default_params, benchmark_format=spec or "null"
    )
    config = state.config.model_copy(update={"default_params": params})
    body = body.model_copy(update={"response_format": None})
    return await chat.chat_completions(
        body, req, dataclasses.replace(state, config=config)
    )


if __name__ == "__main__":
    router.include_router(chat.router)
    server.GenerationParams = SchemaParams
    server.QwenEngine = SchemaEngine
    server.router = router
    server.main()
