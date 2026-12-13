"""Compare live cold reads and checkpoints before a changed final question."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm.server_v2.api.openai import inputs
from mlx_lm.server_v2.chat import rendering

from check_blocks import active_state, check_cache
from qwengine_mlx.backend import load_engine
from qwengine_mlx.chat import ChatRequest, GenerationParams
from qwengine_mlx.prefix_cache import _chat_boundary, _chat_markers
from qwengine_mlx.verify import Verifier
from turn_suite import CASES, prompt


def request(tokenizer, case, index):
    body, _ = prompt(1, case, dict(CASES)[case], index, 0)
    chat = ChatRequest(model="qwen4", **body)
    return rendering.from_messages(
        tokenizer,
        [inputs.template_message(m) for m in chat.messages],
        params=GenerationParams(match_greedy=True, max_tokens=1, temperature=0.0),
        template_kwargs={"enable_thinking": None, "reasoning_effort": "off"},
        parse_tool_calls=False,
    )


def differences(a, b):
    """Independently reading only the prefix can change projection shapes."""
    checks = []
    for x, y in zip(a, b, strict=True):
        for t, u in zip(active_state(x), active_state(y), strict=True):
            if type(t) is not type(u):
                raise ValueError("different storage")
            if isinstance(t, mx.array):
                if t.shape != u.shape or t.dtype != u.dtype:
                    raise ValueError("different checkpoint shape")
                checks.append(mx.sum(t != u))
            elif t != u:
                raise ValueError("changed offset")
    mx.eval(checks)
    return sum(t.item() != 0 for t in checks), sum(t.item() for t in checks)


def test(model, tok, case):
    req, other = (request(tok, case, index) for index in (0, 1))
    n = len(req.tokens) - 1
    cut = _chat_boundary(req, 0, _chat_markers(tok))
    if (
        not cut
        or req.tokens[:cut] != other.tokens[:cut]
        or req.tokens[cut:] == other.tokens[cut:]
    ):
        raise ValueError("missing history or unchanged question")
    start = (cut - 1) // 1024 * 1024
    reference = model.make_cache()
    for i in range(0, start, 1024):
        model.model(mx.array(req.tokens[i : i + 1024])[None], cache=reference)
        mx.eval([s.state for s in reference])
    before = deepcopy(reference)
    ids = mx.array(req.tokens[start:n])[None]
    expected = model(ids, cache=reference)
    mx.eval(expected, [s.state for s in reference])

    def capture(tokens, compare=False):
        verify = Verifier(model)
        cache = deepcopy(before)
        logits = verify(tokens, cache)
        mx.eval(logits, [s.state for s in cache])
        checked = 0
        if compare:
            if not mx.array_equal(logits, expected).item():
                raise ValueError(f"changed full cold logits on {case}")
            checked = check_cache(reference, cache)
        verify.commit(cut - start)
        mx.eval([s.state for s in cache])
        return cache, checked

    cache, checked = capture(ids, True)
    second, _ = capture(mx.array(other.tokens[start:n])[None])
    if checked != check_cache(cache, second):
        raise ValueError("inconsistent state count")
    isolated = deepcopy(before)
    model.model(ids[:, : cut - start], cache=isolated)
    changed, elements = differences(cache, isolated)
    return dict(
        case=case,
        prompt=n + 1,
        cut=cut,
        offset=start,
        cold_logits=expected.size,
        cold_arrays=checked,
        shared_arrays=checked,
        separate_read_changed_arrays=changed,
        separate_read_changed_values=elements,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    mx.set_cache_limit(1024**3)
    model, tok, _ = load_engine(args.checkpoint, "gpu")
    for name in ("five", "chat", "handover"):
        print(json.dumps(test(model, tok, name), separators=(",", ":")), flush=True)
