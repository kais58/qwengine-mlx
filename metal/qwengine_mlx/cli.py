import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

from .backend import DEFAULT_CONTEXT, load_engine
from .options import (
    add_speculation_options,
    check_speculation,
    decode_buffers,
    load_drafter,
)
from .reasoning import thinking_limit, thinking_processor
from .vision import MARKER, Source, Vision, image_content

CLI_PREFILL = 256


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def image_path(value):
    path = Path(value).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Image file not found: {value}")
    return path


def verified_stream(model, tokenizer, tokens, args, drafter, thinking):
    """Drive the same single-row verifier as HTTP without a server process."""
    from mlx_lm.generate import GenerationResponse, wired_limit
    from mlx_lm.server_v2.engine.generations import Generation
    from mlx_lm.server_v2.engine.protocol import Request

    from .chat import GenerationParams
    from .speculative import VerifiedRow

    detok = tokenizer.detokenizer
    request = Request(
        tokens,
        params=GenerationParams(
            max_tokens=args.max_new,
            thinking_budget=args.thinking_budget,
            match_greedy=args.match_greedy,
        ),
        text_state="reasoning" if thinking else None,
    )
    cache = model.make_cache()
    generation = Generation(
        handle=0,
        request=request,
        max_tokens=args.max_new,
        eos_token_ids=frozenset(tokenizer.eos_token_ids),
        detokenizer=detok,
        text_reader=None,
        stop_reader=None,
        prompt_cache=cache,
        num_prefilled=len(tokens) - 1,
    )
    with wired_limit(model, [mx.default_stream(mx.gpu)]):
        start = time.perf_counter()
        # Splitting the same prompt into different matrix shapes can change
        # the cache before the first target prediction. Preserve the CLI's
        # native boundaries when matching its greedy answers.
        chunk = CLI_PREFILL if args.match_greedy else 1024
        for i in range(0, len(tokens) - 1, chunk):
            part = tokens[i : min(i + chunk, len(tokens) - 1)]
            model.model(mx.array([part]), cache=cache)
            mx.eval([c.state for c in cache])
        row = VerifiedRow(
            model,
            generation,
            tokenizer,
            decode_buffers(True, 1),
            drafter,
            args.prompt_lookup,
            args.draft_width,
        )
        count = 0
        while count < args.max_new:
            for token in row.advance():
                if not count:
                    first = time.perf_counter()
                count += 1
                eos = token in tokenizer.eos_token_ids
                if not eos:
                    detok.add_token(token)
                done = eos or count >= args.max_new
                if done:
                    detok.finalize()
                yield GenerationResponse(
                    token=token,
                    text=detok.last_segment,
                    logprobs=None,
                    from_draft=False,
                    prompt_tokens=len(tokens),
                    prompt_tps=len(tokens) / (first - start),
                    generation_tokens=count,
                    generation_tps=(count - 1) / max(time.perf_counter() - first, 1e-9),
                    peak_memory=mx.get_peak_memory() / 1e9,
                    finish_reason=("stop" if eos else "length") if done else None,
                )
                if done:
                    return


def generate(
    model, tokenizer, tokens, args, drafter, sampler, thinking, processors, *, pixels=()
):
    from .verify import speculation_limit, supports_ordered

    if (
        not pixels
        and (drafter or args.prompt_lookup)
        and len(tokens) + args.max_new <= speculation_limit(model, args.prompt_lookup)
        and (not args.match_greedy or supports_ordered(model))
    ):
        yield from verified_stream(model, tokenizer, tokens, args, drafter, thinking)
        return
    limits = (
        decode_buffers(args.ple == "gpu", 1)
        if len(tokens) + args.max_new <= 32768
        else {}
    )
    # Keep native MLX settings on the prompt. Larger buffers only help
    # the steady-state single-row decode on the M4 Max.
    inputs = (
        model.embed_inputs(mx.array([tokens]), pixel_values=pixels)[0]
        if pixels
        else None
    )
    stream = stream_generate(
        model,
        tokenizer,
        tokens,
        max_tokens=args.max_new,
        sampler=sampler,
        logits_processors=processors,
        prefill_step_size=CLI_PREFILL,
        input_embeddings=inputs,
    )
    first = next(stream, None)
    if first is None:
        return
    yield first
    with mx.config.scoped_update(**limits) if limits else nullcontext():
        yield from stream


def message_images(messages):
    sources = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each message must be an object")
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") != "text" for part in content
        ):
            if message.get("role") != "user":
                raise ValueError("Only user messages can contain images")
            message["content"] = image_content(content, sources)
    return sources


def main():
    p = argparse.ArgumentParser(description="Run Qwen4 on Metal")
    p.add_argument(
        "--ple",
        choices=("mmap", "gpu"),
        default="mmap",
        help="map the embedding tables from disk or keep them on the GPU",
    )
    p.add_argument(
        "--model-dir", help="local MLX checkpoint (default: pinned 4-bit Qwen4)"
    )
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--messages", type=Path, help="JSON array of chat messages")
    inputs.add_argument(
        "--chat", action="store_true", help="keep a conversation in this terminal"
    )
    p.add_argument(
        "--image",
        type=image_path,
        action="append",
        default=[],
        help="attach a PNG, JPEG or WebP to --prompt or the first --chat turn (repeatable)",
    )
    p.add_argument(
        "--vision",
        action="store_true",
        help="load the image-capable checkpoint even for text",
    )
    p.add_argument("--max-new", type=positive, default=512)
    p.add_argument("--ctx", type=positive, default=DEFAULT_CONTEXT)
    p.add_argument(
        "--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="off"
    )
    p.add_argument(
        "--no-thinking", dest="reasoning_effort", action="store_const", const="off"
    )
    p.add_argument(
        "--thinking-budget", type=nonnegative, help="maximum thinking tokens per reply"
    )
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--stats", action="store_true")
    add_speculation_options(p)
    args = p.parse_args()
    check_speculation(p, args)
    messages = []
    tools = None
    sources = [Source(path) for path in args.image]
    prefix = MARKER * len(sources)
    if args.messages:
        if args.image:
            p.error("With --messages, supply images as image_url content parts")
        document = json.loads(args.messages.read_text())
        if isinstance(document, dict):
            messages = document.get("messages")
            tools = document.get("tools")
        else:
            messages = document
        if not isinstance(messages, list):
            p.error(
                "--messages expects an array or an object containing a messages array"
            )
        try:
            sources = message_images(messages)
        except ValueError as e:
            p.error(str(e))
    elif not args.chat:
        messages.append({"role": "user", "content": prefix + args.prompt})
    try:
        model, tokenizer, ctx = load_engine(
            args.model_dir, args.ple, vision=args.vision or bool(sources)
        )
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))
    vision = Vision.for_model(model)
    if sources or args.dflash or args.dflash_dir or args.prompt_lookup:
        mx.set_cache_limit(1024**3)
    drafter = None if sources else load_drafter(model, args)
    sampler = make_sampler(temp=0 if args.greedy else 0.7, top_p=0.95)
    while True:
        if args.chat:
            try:
                prompt = input("You> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not prompt.strip():
                continue
            messages.append({"role": "user", "content": prefix + prompt})
            prefix = ""
        budget = thinking_limit(args.max_new, args.thinking_budget)
        effort = args.reasoning_effort if budget else "off"
        tokens = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=None,
            reasoning_effort=effort,
            tools=tools,
        )
        pixels = ()
        if sources:
            try:
                tokens, pixels = vision.prepare(tokens, sources)
            except (OSError, ValueError) as e:
                p.error(str(e))
        if len(tokens) + args.max_new > min(args.ctx, ctx):
            p.error("prompt plus --max-new exceeds the context limit")
        thinking = effort != "off"
        processors = (
            [thinking_processor(tokenizer, len(tokens), budget)] if thinking else []
        )
        content, reasoning = [], []
        for part in generate(
            model,
            tokenizer,
            tokens,
            args,
            drafter,
            sampler,
            thinking,
            processors,
            pixels=pixels,
        ):
            if part.token == tokenizer.think_end_id:
                thinking = False
            elif part.token == tokenizer.think_start_id:
                thinking = True
            else:
                (reasoning if thinking else content).append(part.text)
                print(
                    part.text,
                    end="",
                    file=sys.stderr if thinking else sys.stdout,
                    flush=True,
                )
        print(flush=True)
        if args.stats:
            print(
                f"{part.prompt_tokens} prompt tokens, {part.generation_tokens} generated, "
                f"{part.generation_tps:.1f} decode tok/s, "
                f"{part.peak_memory:.2f} GB peak MLX memory",
                file=sys.stderr,
            )
        if not args.chat:
            return
        messages.append(
            {
                "role": "assistant",
                "content": "".join(content),
                "reasoning_content": "".join(reasoning),
            }
        )
