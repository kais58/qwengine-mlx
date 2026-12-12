"""Preserve Qwen parallel calls and type local schema references (upstream 1f02173).

MLX-LM's text reader also flushes a tool block on a length or stop cutoff.
The worker supplies the actual end reason and the token that closed each
block. Keep the calls together until we know whether the last one is intact.
"""

from copy import copy
from dataclasses import replace
from functools import lru_cache
import json
import re

from mlx_lm.generate import TextStateMachine
from mlx_lm.server_v2.engine.protocol import FinishReason, TokensEvent
from mlx_lm.tool_parsers.qwen3_coder import _convert_param_value

_START, _END = "<tool_call>", "</tool_call>"
_JOIN = _END + "\n" + _START
_FUNCTION = re.compile(r"<function=([^\s<>]+)>(.*)</function>", re.DOTALL)
_PARAM = re.compile(r"\s*<parameter=([^\s<>]+)>")
_CLOSE = "</parameter>"


def _resolve(node, root):
    """Follow at most 16 local JSON Pointer links, without fetching a URL."""
    aliases = []
    for _ in range(17):
        if not isinstance(node, dict):
            return {}
        if "$ref" not in node:
            break
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return {}
        aliases.append(node)
        node = root
        for key in ref[2:].split("/"):
            if re.search(r"~(?![01])", key):
                return {}
            key = key.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict):
                node = node.get(key)
            elif isinstance(node, list) and re.fullmatch(r"0|[1-9][0-9]{0,8}", key):
                node = node[int(key)] if int(key) < len(node) else None
            else:
                return {}
    else:
        return {}
    for alias in aliases:
        if "type" in alias:
            kinds = alias["type"]
            if node.get("type") not in (kinds if isinstance(kinds, list) else [kinds]):
                return {}
        if any(
            key in alias and alias[key] != node.get(key)
            for key in ("items", "properties")
        ):
            return {}
    return node


def _properties(name, tools):
    for tool in tools or ():
        fn = tool.get("function") or {}
        if fn.get("name") == name:
            root = fn.get("parameters")
            props = _resolve(root, root).get("properties")
            if isinstance(props, dict):
                return {key: _resolve(spec, root) for key, spec in props.items()}
    return {}


def _convert(name, value, props):
    kind = props.get(name, {}).get("type")
    if kind == "string":
        return value
    if kind == "integer" and re.fullmatch(r"-?(0|[1-9][0-9]*)", value.strip()):
        # MLX-LM normally converts through a float, losing large IDs.
        return int(value)
    if kind == "boolean" and value.lower() not in ("true", "false", "null"):
        raise ValueError("invalid boolean argument")
    result = _convert_param_value(value, name, props)
    # A non-JSON number (e.g. 1e500) cannot be sent as JSON.
    json.dumps(result, allow_nan=False)
    return result


def _parse(text, tools):
    match = _FUNCTION.fullmatch(text)
    if not match:
        raise ValueError("incomplete Qwen function")
    name, params = match.groups()
    props = _properties(name, tools)
    args = {}
    pos = 0
    while pos < len(params):
        key = _PARAM.match(params, pos)
        if not key and not params[pos:].strip():
            break
        if not key or key[1] in args:
            raise ValueError("invalid or duplicate Qwen parameter")
        start = key.end()
        end = params.find(_CLOSE, start)
        while (
            end > start
            and params[end - 1] in "\"'"
            and params.startswith(params[end - 1], end + len(_CLOSE))
        ):
            # A quoted literal in code or JSON. The actual delimiter must
            # occupy a separate line after the argument.
            end = params.find("\n" + _CLOSE, end + len(_CLOSE))
            if end >= 0:
                end += 1
        if end < 0:
            raise ValueError("missing Qwen parameter end")
        raw = params[start:end]
        if any(
            tag in raw
            for tag in ("<parameter=", "<function=", "</function>", _START, _END)
        ):
            raise ValueError("nested Qwen markup")
        value = raw.removeprefix("\n").removesuffix("\n")
        args[key[1]] = _convert(key[1], value, props)
        pos = end + len(_CLOSE)
    return dict(name=name, arguments=args)


def parse_group(text, tools):
    # MLX-LM's ToolCallParser accepts a list. If one member fails it keeps
    # the entire block as text, including the surrounding markers.
    return [_parse(part, tools) for part in text.split(_JOIN)]


@lru_cache(maxsize=1)
def tool_tokenizer(tokenizer):
    # Only the HTTP output parser changes. Keep the tokenizer used by
    # the engine and the chat template intact and reuse the template cache.
    view = copy(tokenizer)
    view._tool_parser = parse_group
    return view


class ToolReply:
    """A per-request view of the original event stream. Forward usage unchanged."""

    def __init__(self, engine, tokenizer, tools):
        self.submit = engine.submit
        self._updates = engine.updates
        self._end = tokenizer.tool_call_end_tokens[-1]
        self._start = tokenizer.tool_call_start_tokens[-1]
        self._tools = tools

    def updates(self, handle):
        # Register the engine's cancellation guard before the first read.
        return self._stream(self._updates(handle))

    async def _stream(self, stream):
        blocks = []
        prose = False
        closed = True
        opened = False
        async for update in stream:
            events = []
            for event in update.events:
                delta = event.delta
                if delta.content.strip():
                    prose = True
                if self._start in event.token_ids:
                    opened = True
                if delta.tool_calls:
                    blocks.extend(delta.tool_calls)
                    opened = False
                    closed = self._end in event.token_ids
                    event = replace(event, delta=replace(delta, tool_calls=()))
                elif opened and self._end in event.token_ids:
                    # The stock reader drops an empty call. It cannot
                    # stand in for another member of a group.
                    blocks.append("")
                    opened = False
                    closed = True
                events.append(event)
            if update.end and opened:
                blocks.append("")
                closed = False
            if update.end and blocks:
                body = _JOIN.join(blocks)
                infer = (
                    len(blocks) > 1
                    and not prose
                    and update.end.reason == FinishReason.EOS
                    and _FUNCTION.fullmatch(blocks[-1])
                )
                if not closed and infer:
                    try:
                        parse_group(body, self._tools)
                    except (TypeError, ValueError, OverflowError, RecursionError):
                        infer = False
                if closed or infer:
                    delta = TextStateMachine.Delta(tool_calls=(body,))
                else:
                    delta = TextStateMachine.Delta(content=_START + body)
                events.append(TokensEvent(token_ids=(), delta=delta))
            yield replace(update, events=events)
