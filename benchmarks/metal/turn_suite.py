"""Time the one-token history workload on a private MLX HTTP worker.

Adapted from scripts/bench_history.py at totally-tim/qwengine-dual-sparks
d99bbd2 (Apache-2.0). Add a benchmark-only /tokenize route to each build
so counts go through its real prompt queue. Use OpenAI usage on MLX.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import Barrier
from time import perf_counter_ns
from urllib.request import Request, urlopen


CASES = (
    ("short", 1),
    ("five", 5),
    ("chat", 45),
    ("handover", 225),
    ("calls", 8),
    ("shortagain", 1),
)
PROFILES = ("original", "previous", "render", "history")
WAVES = (("one", 1, 15), ("four", 4, 7), ("reply", 1, 10))


def prompt(trial, case, size, index, slot):
    start = f"File {trial:03d} {case} {slot}. "
    messages = []
    if case == "calls":
        messages.append(
            dict(role="user", content=start + "Please check the stock in all sections.")
        )
        calls = []
        for j in range(size):
            fn = dict(name="stock", arguments=json.dumps(dict(section=f"section{j}")))
            calls.append(dict(id=f"call_{j}", type="function", function=fn))
        messages.append(dict(role="assistant", content=None, tool_calls=calls))
        for j, call in enumerate(calls):
            messages.append(
                dict(
                    role="tool",
                    tool_call_id=call["id"],
                    content=json.dumps(dict(pieces=10 + j)),
                )
            )
    else:
        for j in range(size // 2):
            line = f"Log item {1000 + j} in aisle {1 + j % 8}."
            messages.extend(
                [
                    dict(role="user", content=line if j else start + line),
                    dict(role="assistant", content=f"Logged item {1000 + j}."),
                ]
            )
    digit = str(1 + (trial + index + slot) % 8)
    query = f"Reference {index:03d}. Reply with only the digit {digit}. No other text."
    messages.append(dict(role="user", content=query if messages else start + query))
    return dict(
        messages=messages, max_tokens=1, reasoning_effort="off", temperature=0
    ), digit


def tasks(trial):
    for case, size in CASES:
        for kind, width, rounds in WAVES:
            if case == "calls" and kind == "reply":
                continue
            for index in range(rounds):
                yield (
                    case,
                    kind,
                    index,
                    [prompt(trial, case, size, index, slot) for slot in range(width)],
                )


def driver():
    h = sha256()
    for name in ("turn_suite.py", "restart_suite.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def order(trial):
    # Rotate all four builds and reverse the sequence in the second half.
    offsets = (0, 1, 3, 2)
    if trial > 4:
        offsets = offsets[::-1]
    return tuple(PROFILES[(trial - 1 + k) % 4] for k in offsets)


def serve(root):
    from mlx_lm.server_v2.api import app
    from mlx_lm.server_v2.api.openai import inputs
    from mlx_lm.server_v2.chat import rendering
    from qwengine_mlx import server
    from qwengine_mlx.chat import ChatRequest

    if Path(server.__file__).resolve() != root / "qwengine_mlx/server.py":
        raise RuntimeError("wrong worker")

    @server.router.post("/tokenize")
    async def count(body: ChatRequest, state: app.ServerStateDep):
        inputs.check_model(body.model, served=state.config.model_id)
        inputs.check_chat(body)
        params = inputs.chat_params(body, defaults=state.config.default_params)
        messages = [inputs.template_message(m) for m in body.messages]
        kwargs = {
            **state.config.template_kwargs,
            **inputs.template_kwargs(body, tokenizer=state.tokenizer),
        }
        req = await state.prompts.run(
            rendering.from_messages,
            state.tokenizer,
            messages,
            params=params,
            template_kwargs=kwargs,
            parse_tool_calls=False,
        )
        return {"count": len(req.tokens), "tokens": []}

    del sys.argv[1:3]
    server.main()


def wave(url, kind, bodies):
    times = []
    gate = Barrier(
        len(bodies), action=lambda: times.append(perf_counter_ns()), timeout=20
    )
    path = "/v1/chat/completions" if kind == "reply" else "/tokenize"

    def send(item):
        body, _ = item
        req = Request(
            url + path,
            json.dumps(dict(model="qwen4", **body), separators=(",", ":")).encode(),
            headers={"Content-Type": "application/json"},
        )
        gate.wait()
        with urlopen(req, timeout=180) as response:
            if (
                response.status != 200
                or response.headers.get_content_type() != "application/json"
            ):
                raise RuntimeError("unexpected HTTP response")
            data = json.load(response)
        return perf_counter_ns(), data

    with ThreadPoolExecutor(len(bodies)) as pool:
        values = list(pool.map(send, bodies))
    return max(t for t, _ in values) - times[0], [v for _, v in values]


def reply(value, count):
    from stream_checks import accounting

    usage = value["usage"]
    accounting(usage, 1)
    (choice,) = value["choices"]
    message = choice["message"]
    answer = message["content"]
    if (
        usage["prompt_tokens"] != count
        or value["model"] != "qwen4"
        or choice["index"] != 0
        or choice["finish_reason"] != "length"
        or message["role"] != "assistant"
        or message.get("reasoning_content")
        or message.get("reasoning")
        or message.get("tool_calls")
        or not isinstance(answer, str)
        or not answer
    ):
        raise ValueError("expected a single visible token")
    return usage["prompt_tokens_details"]["cached_tokens"], answer


def run(url, trial):
    counts = {}
    inputs, answers = sha256(), sha256()
    rows = []
    for case, kind, i, bodies in tasks(trial):
        ns, values = wave(url, kind, bodies)
        row = dict(case=case, kind=kind, index=i, ns=ns, prompt=[])
        for slot, ((body, digit), value) in enumerate(zip(bodies, values, strict=True)):
            inputs.update(json.dumps(body, sort_keys=True).encode())
            key = (case, i, slot)
            if kind == "reply":
                n = counts[key]
                cached, answer = reply(value, n)
                raw = json.dumps(answer).encode()
                answers.update(raw)
                row.update(
                    cached=cached,
                    correct=answer == digit,
                    answer_sha256=sha256(raw).hexdigest(),
                )
            else:
                n = value["count"]
                if (
                    value["tokens"] != []
                    or type(n) is not int
                    or n < 1
                    or counts.setdefault(key, n) != n
                ):
                    raise ValueError("inconsistent count")
            row["prompt"].append(n)
        rows.append(row)
    return dict(
        inputs_sha256=inputs.hexdigest(), answers_sha256=answers.hexdigest(), rows=rows
    )


def main():
    if sys.argv[1:2] == ["--worker"]:
        return serve(Path(sys.argv[2]))
    from restart_suite import worker

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "draft", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--trial", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output file")
    args.candidate = args.original = args.source
    with worker(
        args, args.profile, cache_entries=32, cache_mib=16384, observer=(__file__,)
    ) as (url, engine):
        data = run(url.removesuffix("/v1"), args.trial)
    data.update(trial=args.trial, profile=args.profile, driver=driver(), worker=engine)
    with args.output.open("x") as f:
        print(json.dumps(data, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
