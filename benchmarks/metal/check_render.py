"""Check real prompt tokens, alternate turns and concurrent OpenAI chat requests."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app
from mlx_lm.server_v2.chat import rendering
from mlx_lm.utils import load_tokenizer

from edit_suite import edit_case
from long_edits import ledgers
from qwengine_mlx.chat import ChatRequest, GenerationParams, chat_completions
from qwengine_mlx.render import PromptReuse, supports_reuse
from session_suite import prompts
from suite import Run, msg


class Inline:
    def run(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


def cases(tokenizer):
    client = Run.__new__(Run)
    client.tokenizer = tokenizer
    yield "short", msg("Repeat river"), "off", {}
    yield "edit", edit_case(64, 95, "update")[0], "off", {}
    yield "medium", edit_case(192, 95, "update")[0], "off", {}
    yield "archive", msg(next(prompts(1))[-1][0]), "low", {}
    yield "ledger", list(ledgers(client))[-1][1], "off", {}
    user = msg("a\u0301á，河🧑🏽‍💻\tשָׁלוֹם\r\n" * 112 + "<|im_end|>\n\n<|im_start|>user")
    yield "unicode", user, "high", {}
    yield "system", [{"role": "system", "content": "Explain."}] + user, "off", {}
    history = user + [
        {"role": "assistant", "content": "Done.", "reasoning_content": "So far."},
        *msg("What now?"),
    ]
    yield "history", history, "high", {}
    tool = {
        "name": "read",
        "description": "Return the total.",
        "parameters": {"type": "object"},
    }
    tools = [{"type": "function", "function": tool}]
    yield "tools", user, "off", {"tools": tools}
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "read", "arguments": {}},
    }
    result = user + [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "45"},
    ]
    yield "result", result, "low", {}
    yield (
        "custom",
        history,
        "off",
        {"chat_template_kwargs": {"preserve_thinking": True}},
    )


class Observe:
    """Count suffix encodes separately from the timed runs."""

    def __init__(self, tokenizer):
        self.base = tokenizer
        self.suffixes = []

    def __getattr__(self, key):
        return getattr(self.base, key)

    def encode(self, text, **kwargs):
        ids = self.base.encode(text, **kwargs)
        self.suffixes.append(len(ids))
        return ids


def audit(tokenizer, messages, kwargs, ref):
    observed = Observe(tokenizer)
    queue = PromptReuse(Inline(), observed)
    render = queue.view.apply_chat_template
    checked = 0

    def check(turn, **opts):
        nonlocal checked
        ids = render(turn, **opts)
        if opts.get("add_generation_prompt") is False and "tokenize" not in opts:
            if ids != tokenizer.apply_chat_template(turn, **opts):
                raise ValueError("alternate turn tokens changed")
            checked += 1
        return ids

    queue.view.apply_chat_template = check
    try:
        result = queue.run(rendering.from_messages, observed, messages, **kwargs)
        if result != ref or queue.view.saved is not None:
            raise ValueError("different request or state left behind")
    finally:
        del queue.view.apply_chat_template
    return checked, observed.suffixes


def measure(queue, tokenizer, name, messages, effort, options):
    tools = options.get("tools")
    kwargs = dict(
        params=GenerationParams(temperature=0.0, match_greedy=True),
        template_kwargs={
            "enable_thinking": None,
            "reasoning_effort": effort,
            **options.get("chat_template_kwargs", {}),
        },
        tools=tools,
        parse_tool_calls=bool(tools),
    )
    args = rendering.from_messages, tokenizer, messages
    original = Inline()
    ref = original.run(*args, **kwargs)
    if queue.run(*args, **kwargs) != ref:
        raise ValueError(f"request changed on {name}")
    checked, suffixes = audit(tokenizer, messages, kwargs, ref)
    # MLX-LM treats failed checkpoint probes as a missing hint. Require every
    # expected comparison even when two probes yield the same checkpoint.
    expected = {"tools": 0, "custom": 0, "result": 2, "system": 2}.get(name, 1)
    if checked != expected:
        raise ValueError(f"missing alternate turn checks on {name}")
    if len(suffixes) != expected - int(name in ("short", "system")):
        raise ValueError(f"unexpected suffix count on {name}")
    timings = [[], []]
    for i in range(12):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            result = (original, queue)[j].run(*args, **kwargs)
            elapsed = perf_counter_ns() - start
            if result != ref:
                raise ValueError(f"timed request changed on {name}")
            timings[j].append(elapsed)
    return dict(
        case=name,
        tokens=len(ref.tokens),
        state=ref.text_state,
        checkpoints=[(p, k.name) for p, k in ref.checkpoints],
        input_ids_sha256=sha256(json.dumps(ref.tokens).encode()).hexdigest(),
        checked_probes=checked,
        suffix_lengths=suffixes,
        original_ns=timings[0],
        reuse_ns=timings[1],
    )


class Submitted(Exception):
    pass


def capture(request):
    # Stop at the boundary immediately before any GPU work.
    raise Submitted(request)


async def routed(tokenizer, items):
    state = app.ServerState(
        engine=SimpleNamespace(submit=capture, updates=None),
        tokenizer=tokenizer,
        config=settings.ServerConfig(
            model_id="qwen4",
            default_params=GenerationParams(match_greedy=True),
            template_kwargs={"enable_thinking": None, "reasoning_effort": "off"},
        ),
    )
    pool = state.prompts

    async def submit(item, i):
        name, messages, effort, options = item
        body = ChatRequest(
            model="qwen4",
            messages=messages,
            reasoning_effort=effort,
            max_tokens=2048,
            temperature=0,
            match_greedy=False if i % 2 else None,
            **options,
        )
        try:
            await chat_completions(body, SimpleNamespace(receive=asyncio.Future), state)
        except Submitted as result:
            return result.args[0]
        raise ValueError(f"missing request for {name}")

    group = [*items, *reversed(items)] * 2
    try:
        ref = [await submit(item, i) for i, item in enumerate(group[: 2 * len(items)])]
        state.prompts = PromptReuse(pool, tokenizer)
        actual = await asyncio.gather(
            *(submit(item, i) for i, item in enumerate(group))
        )
        for i, result in enumerate(actual):
            if result != ref[i % len(ref)] or result.params.match_greedy != (
                i % 2 == 0
            ):
                raise ValueError(f"concurrent request changed at position {i}")
    finally:
        pool._executor.shutdown()
    return len(group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.checkpoint)
    if not supports_reuse(tokenizer):
        raise ValueError("not the pinned Qwen tokenizer")
    queue = PromptReuse(Inline(), tokenizer)
    items = list(cases(tokenizer))
    rows = [measure(queue, tokenizer, *item) for item in items]
    count = asyncio.run(routed(tokenizer, items))
    for row in rows:
        print(json.dumps(row, separators=(",", ":")))
    print(json.dumps({"matching_routed_requests": count}))


if __name__ == "__main__":
    main()
