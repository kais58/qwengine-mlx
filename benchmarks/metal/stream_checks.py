"""Check a single MLX-LM chat stream while timing the original text events.

Adapted from the paired server's checks at upstream 338e2ec. MLX-LM can
send both reasoning field names, group several tokens in a delta and send
multiple complete tool calls in separate chunks. It has no timings field.
"""

import json


def require(ok, message):
    if not ok:
        raise ValueError(message)


def accounting(usage, limit):
    require(isinstance(usage, dict), "missing usage")
    prompt = usage.get("prompt_tokens")
    count = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    require(
        all(type(n) is int for n in (prompt, count, total))
        and prompt > 0
        and 0 < count <= limit
        and prompt + count == total,
        "inconsistent stream usage",
    )
    if (details := usage.get("prompt_tokens_details")) is not None:
        require(isinstance(details, dict), "invalid token details")
        cached = details.get("cached_tokens")
        require(type(cached) is int and 0 <= cached <= prompt, "invalid cache count")


def read_chat_stream(lines, model, limit, on_text):
    identity = finish = usage = None
    calls, ids = [], set()
    answer = False
    for line in lines:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        require(line.startswith(b"data: "), "invalid SSE framing")
        if line == b"data: [DONE]":
            require(usage is not None, "incomplete stream")
            return finish, usage, calls

        event = json.loads(line[6:])
        require(
            isinstance(event, dict) and "error" not in event,
            "invalid or failed stream event",
        )
        require(
            event.get("model") == model
            and event.get("object") == "chat.completion.chunk",
            "unexpected reply model or object",
        )
        reply = event.get("id")
        require(isinstance(reply, str) and reply, "missing reply ID")
        require(identity is None or reply == identity, "reply ID changed")
        choices = event.get("choices")
        if event.get("usage") is not None:
            require(finish and usage is None and choices == [], "out-of-order usage")
            usage = event["usage"]
            accounting(usage, limit)
            continue

        require(
            finish is None and isinstance(choices, list) and len(choices) == 1,
            "unexpected choice",
        )
        (choice,) = choices
        require(
            isinstance(choice, dict)
            and type(choice.get("index")) is int
            and choice["index"] == 0
            and isinstance(choice.get("delta"), dict)
            and "finish_reason" in choice,
            "invalid chat choice",
        )
        delta, finish = choice["delta"], choice["finish_reason"]
        if identity is None:
            require(
                finish is None and delta == {"role": "assistant", "content": ""},
                "expected initial assistant role",
            )
            identity = reply
            continue
        if finish is not None:
            # MLX-LM can reach the token cap after emitting a complete call.
            require(
                not delta
                and finish in ("length", "stop", "tool_calls")
                and (finish == "length" or (finish == "tool_calls") == bool(calls)),
                "inconsistent finish reason",
            )
            continue

        require(
            delta.keys() <= {"content", "reasoning", "reasoning_content", "tool_calls"},
            "unexpected chat delta",
        )
        text = delta.get("content", "")
        thinking = delta.get("reasoning_content", delta.get("reasoning", ""))
        require(
            isinstance(text, str)
            and isinstance(thinking, str)
            and delta.get("reasoning", thinking) == thinking
            and not (thinking and answer),
            "inconsistent reasoning delta",
        )
        if text or thinking:
            on_text(text, thinking)
            answer |= bool(text)
        if "tool_calls" in delta:
            batch = delta["tool_calls"]
            require(isinstance(batch, list) and batch, "empty tool delta")
            for c in batch:
                require(isinstance(c, dict), "malformed tool call")
                call_id = c.get("id")
                fn = c.get("function")
                require(
                    type(c.get("index")) is int
                    and c["index"] == len(calls)
                    and isinstance(call_id, str)
                    and call_id
                    and call_id not in ids
                    and c.get("type") == "function"
                    and isinstance(fn, dict)
                    and isinstance(fn.get("name"), str)
                    and fn["name"]
                    and isinstance(fn.get("arguments"), str)
                    and isinstance(json.loads(fn["arguments"]), dict),
                    "invalid tool call",
                )
                ids.add(call_id)
                calls.append(c)
            answer = True
        elif not text and not thinking:
            require(choice.get("logprobs"), "empty chat delta")
    raise ValueError("stream ended before [DONE]")
