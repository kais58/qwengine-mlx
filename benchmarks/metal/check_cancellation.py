"""Cancel the suspended reader, its borrowed decoder and queued siblings on MLX."""

import argparse
import asyncio
from pathlib import Path


async def exercise(checkpoint, draft_path):
    import mlx.core as mx
    from mlx_lm.server_v2.chat.rendering import from_messages
    from mlx_lm.server_v2.engine.protocol import FinishReason
    from mlx_lm.server_v2.settings import EngineConfig
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.chat import QwenEngine, GenerationParams
    from qwengine_mlx.draft import Drafter
    from suite import PROMPTS, msg

    mx.set_cache_limit(1024**3)
    model, tokenizer, _ = load_engine(checkpoint, "gpu")
    config = EngineConfig(
        context_length=131072,
        max_tokens=64,
        decode_concurrency=1,
        prefill_step_size=1024,
        prompt_cache_size=12,
        prompt_cache_bytes=4096 * 1024**2,
    )
    engine = QwenEngine(
        model,
        tokenizer,
        config=config,
        gpu_ple=True,
        drafter=Drafter(model, draft_path),
        lookup_width=768,
    )

    def request(prompt, limit=64):
        return from_messages(
            tokenizer,
            msg(prompt),
            params=GenerationParams(
                temperature=0.0, max_tokens=limit, match_greedy=True
            ),
            template_kwargs=dict(enable_thinking=None, reasoning_effort="off"),
            parse_tool_calls=False,
        )

    async def consume(handle, cancel=()):
        ids = []
        async for update in engine.updates(handle):
            if cancel and update.events:
                for other in cancel:
                    engine.cancel(other)
                cancel = ()
            for event in update.events:
                ids.extend(event.token_ids)
        if update.end is None or update.end.usage.completion_tokens != len(ids):
            raise ValueError("incomplete stream or inconsistent usage")
        return ids, update.end

    await engine.start()
    try:
        for iteration in range(2):
            warm_request = request(f"Assignment {iteration}. " + PROMPTS["code"])
            reference, end = await consume(engine.submit(warm_request))
            if end.reason != FinishReason.LENGTH:
                raise ValueError("warmup too short")
            scan_request = request(
                f"Page {iteration}. " + " item" * 5200 + "\n" + PROMPTS["json"], 16
            )
            scan = engine.submit(scan_request)
            warm = engine.submit(warm_request)
            waiting = engine.submit(
                request(f"Follower {iteration}. " + PROMPTS["prose"], 16)
            )
            target = scan if iteration == 0 else warm
            (_, long_end), (tokens, warm_end), (_, queued_end) = await asyncio.gather(
                consume(scan), consume(warm, (waiting, target)), consume(waiting)
            )
            if (
                queued_end.reason != FinishReason.CANCELLED
                or queued_end.usage.completion_tokens != 0
            ):
                raise ValueError("queued cancellation failed")
            if warm_end.usage.cached_tokens != len(warm_request.tokens) - 1:
                raise ValueError("continuation was not cached")
            if iteration == 0:
                if (
                    long_end.reason != FinishReason.CANCELLED
                    or long_end.usage.completion_tokens
                ):
                    raise ValueError("suspended reader cancellation failed")
                if tokens != reference or warm_end.reason != FinishReason.LENGTH:
                    raise ValueError("uninterrupted response diverged")
                _, resumed = await consume(engine.submit(scan_request))
                if (
                    resumed.reason != FinishReason.LENGTH
                    or not 0
                    < resumed.usage.cached_tokens
                    < len(scan_request.tokens) - 1
                ):
                    raise ValueError("retry failed to reuse the cancelled prefill")
                print(
                    "reader cancelled, retry reused",
                    resumed.usage.cached_tokens,
                    "tokens",
                    flush=True,
                )
            else:
                if warm_end.reason != FinishReason.CANCELLED or not 0 < len(
                    tokens
                ) < len(reference):
                    raise ValueError("active decoder cancellation failed")
                if (
                    tokens != reference[: len(tokens)]
                    or long_end.reason != FinishReason.LENGTH
                ):
                    raise ValueError("wrong decoded prefix or scan did not resume")
                print(
                    "decoder cancelled after",
                    len(tokens),
                    "tokens, older scan finished",
                    flush=True,
                )
            again, done = await consume(engine.submit(warm_request))
            if done.reason != FinishReason.LENGTH or again != reference:
                raise ValueError("decoder state leaked into the next request")
    finally:
        await engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--dflash-dir", type=Path, required=True)
    args = p.parse_args()
    asyncio.run(exercise(args.checkpoint, args.dflash_dir))
