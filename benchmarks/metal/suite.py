"""DGX-style Qwen4 HTTP workloads. All prompts are synthetic; writes JSONL."""

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from stream_checks import read_chat_stream
from fixtures import INVALID_SCHEMAS, SEMANTIC_CASES, format_schemas


PROMPTS = {
    "json": 'Produce a JSON array with 80 distinct objects. Each has fields "id", "city", "temperature", and "condition". Output just the array.',
    "code": "Implement a complete, thread-safe LRU cache with expiration, capacity changes, statistics and tests in Python. Give the full source.",
    "prose": "Write a detailed eight-paragraph natural history essay explaining how deciduous forests change over the four seasons, with concrete examples in each paragraph.",
}


def msg(text):
    return [{"role": "user", "content": text}]


class Run:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.path = Path(args.output)
        if self.path.exists():
            raise SystemExit(f"Output already exists: {self.path}")
        self.start = time.monotonic()
        self.tokenizer = None

    def now(self):
        return round(time.monotonic() - self.start, 6)

    def save(self, row):
        with self.lock, self.path.open("a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def chat(
        self,
        case,
        messages,
        limit,
        *,
        effort="off",
        temperature=0,
        barrier=None,
        first_event=None,
        expected=(),
        stream=True,
        json_target=None,
        **options,
    ):
        body = dict(
            model=self.args.model,
            messages=messages,
            temperature=temperature,
            max_tokens=limit,
            reasoning_effort=effort,
            stream=stream,
            **options,
        )
        if stream:
            body["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json"}
        if key := os.getenv("OPENAI_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            self.args.url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
        )
        if barrier:
            barrier.wait(timeout=30)
        row = dict(case=case, limit=limit, effort=effort, start=self.now())
        if temperature:
            row["temperature"] = temperature
            row["top_p"] = options.get("top_p", 1.0)
            for key in ("top_k", "min_p", "match_greedy"):
                if key in options:
                    row[key] = options[key]
        times, content, reasoning = [], [], []
        try:
            with urllib.request.urlopen(req, timeout=1200) as resp:
                row["status"] = resp.status
                if stream:
                    if resp.headers.get_content_type() != "text/event-stream":
                        raise ValueError("expected a chat event stream")

                    def observe(text, thought):
                        times.append(self.now())
                        if len(times) == 1:
                            row["initial_chars"] = len(text) + len(thought)
                        if text.strip() and "first_answer" not in row:
                            row["first_answer"] = times[-1]
                        content.append(text)
                        reasoning.append(thought)
                        if first_event:
                            first_event.set()

                    expected_model = (
                        getattr(self.args, "reply_model", None) or self.args.model
                    )
                    row["finish"], row["usage"], calls = read_chat_stream(
                        resp, expected_model, limit, observe
                    )
                    row["stream_checked"] = True
                    if calls:
                        row["tool_calls"] = calls
                else:
                    item = json.load(resp)
                    choice = item["choices"][0]
                    row.update(usage=item["usage"], finish=choice["finish_reason"])
                    content.append(choice["message"].get("content") or "")
                    row["tool_calls"] = choice["message"].get("tool_calls", [])
        except urllib.error.HTTPError as e:
            row.update(status=e.code, error=e.read(4096).decode(errors="replace")[:450])
        except Exception as e:
            row["error"] = str(e)[:450]
        row.update(end=self.now(), events=times, text="".join(content))
        thought = "".join(reasoning)
        row["reasoning_chars"] = len(thought)
        if case.startswith(
            ("decode/", "auto/", "again/", "off/", "complete/", "extended/", "archive/")
        ):
            row["reasoning_sha256"] = hashlib.sha256(thought.encode()).hexdigest()
        if case.startswith(("budget/", "effort/")) and self.tokenizer is not None:
            row["reasoning_tokens_reencoded"] = len(
                self.tokenizer.encode(thought, add_special_tokens=False)
            )
            row["answer_tokens_reencoded"] = len(
                self.tokenizer.encode(row["text"], add_special_tokens=False)
            )
        if json_target is not None:
            row["json_target"] = json_target
            try:
                row["json_match"] = json.dumps(
                    json.loads(row["text"]), sort_keys=True
                ) == json.dumps(json_target, sort_keys=True)
            except ValueError:
                row["json_match"] = False
        if expected:
            row["expected"] = expected
            row["hits"] = [v.lower() in row["text"].lower() for v in expected]
        self.save(row)
        return row

    def wave(self, prefix, count, fn):
        barrier = threading.Barrier(count)
        with futures.ThreadPoolExecutor(count) as pool:
            jobs = [pool.submit(fn, f"{prefix}/{i}", i, barrier) for i in range(count)]
            return [f.result() for f in jobs]

    def basics(self):
        for effort in ("off", "high"):
            for kind, prompt in PROMPTS.items():
                self.chat(f"single/{kind}/{effort}", msg(prompt), 384, effort=effort)

    def decode(self):
        self.chat("decode/warmup", msg("List the integers from five to twenty."), 24)
        for repeat in range(3):
            for effort in ("off", "high"):
                for kind in ("code", "prose", "json"):
                    self.chat(
                        f"decode/{kind}/{effort}/{repeat}",
                        msg(PROMPTS[kind]),
                        384,
                        effort=effort,
                    )

    def decode_context(self):
        for target in (4096, 32010, 127868):
            messages, keys = self.ledger(target, target + 11)
            for phase in ("cold", "warm"):
                self.chat(
                    f"decode/context/{target}/{phase}", messages, 128, expected=keys
                )
                print(target, phase, flush=True)

    def complete(self):
        """Allow the same six prompts to reach a natural stop."""
        for effort in ("off", "high"):
            for kind in ("code", "prose", "json"):
                r = self.chat(
                    f"complete/{kind}/{effort}", msg(PROMPTS[kind]), 8192, effort=effort
                )
                print(r["case"], r.get("finish"), len(r["text"]), flush=True)

    def extended_code(self):
        """Repeat the high-effort code case with the same 2048 thinking budget."""
        self.chat("extended/code/high", msg(PROMPTS["code"]), 16384, effort="high")

    def switch(self):
        """Alternate verified and ordinary decoding without restarting the worker."""
        for effort in ("off", "high"):
            for kind in ("code", "prose", "json"):
                for mode in ("auto", "off", "again"):
                    options = {"speculative": False} if mode == "off" else {}
                    self.chat(
                        f"{mode}/{kind}/{effort}",
                        msg(PROMPTS[kind]),
                        384,
                        effort=effort,
                        **options,
                    )

    def reasoning(self):
        from mlx_lm.utils import load_tokenizer

        self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
        for kind, prompt in PROMPTS.items():
            for limit in (2048, 8192, 16384):
                row = self.chat(
                    f"budget/{kind}/{limit}", msg(prompt), limit, effort="high"
                )
                print(row["case"], row.get("finish"), len(row["text"]), flush=True)
                if row.get("finish") == "stop" or "error" in row:
                    break

    def answer_recovery(self):
        from mlx_lm.utils import load_tokenizer

        self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
        for limit in (384, 2048, 8192, 16384):
            for kind, prompt in PROMPTS.items():
                if kind == "json" and limit not in (384, 8192):
                    continue
                row = self.chat(
                    f"budget/{kind}/{limit}", msg(prompt), limit, effort="high"
                )
                print(row["case"], row.get("finish"), len(row["text"]), flush=True)

    def sweep(self):
        for count in (1, 2, 4, 8, 16, 24):
            self.wave(
                f"wave/{count}",
                count,
                lambda name, i, b: self.chat(
                    name, msg(PROMPTS["code"]), 256, barrier=b
                ),
            )
            print("wave complete", count, flush=True)

    def distinct(self):
        """Cold, simultaneous code requests with an independent ID in each prompt."""
        self.chat("distinct/warmup", msg("List integers in order."), 24)
        for count in (1, 8, 32, 64, 96):

            def request(name, i, barrier, size=count):
                key = size * 1000 + i
                prompt = (
                    f"For example {key}, implement a thread-safe cache with eviction in Python. "
                    f"Begin the source with the comment # Example {key}. "
                    "Include complete tests, examples and documentation."
                )
                return self.chat(name, msg(prompt), 128, barrier=barrier)

            self.wave(f"distinct/{count}", count, request)

    def code_effort(self):
        from mlx_lm.utils import load_tokenizer

        self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
        for effort in ("off", "low"):
            self.chat(
                f"effort/code/{effort}", msg(PROMPTS["code"]), 8192, effort=effort
            )

    def ledger(self, target, seed, question=None):
        if self.tokenizer is None:
            from mlx_lm.utils import load_tokenizer

            self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
        rng = random.Random(seed)
        words = [
            "cedar",
            "tern",
            "moss",
            "vine",
            "opal",
            "kite",
            "quill",
            "elm",
            "jade",
            "wren",
            "ash",
        ]
        keys = [
            f"{a}-{b}-{rng.randrange(100, 999)}"
            for a, b in (rng.sample(words, 2) for _ in range(3))
        ]
        cities = ["Bath", "Dover", "York", "Perth", "Ely", "Exeter"]
        entries = [
            f"Log {i}: {rng.choice(cities)} cleared {rng.randrange(100, 999)} crates."
            for i in range(target // 8 + 5)
        ]
        ask = question or (
            "Give the three signed passwords in ALPHA, BRAVO, CHARLIE order first. "
            "Then write a detailed six-paragraph guide to checking a shipment."
        )

        def build(n, pad):
            lines = entries[:n]
            for j, pos in reversed(list(enumerate([15, n // 2, n - 10]))):
                lines.insert(
                    pos,
                    f"Signed {'ALPHA BRAVO CHARLIE'.split()[j]} password: {keys[j]}",
                )
            return msg(
                f"Ledger {seed}. Read the audit log.\n"
                + "\n".join(lines)
                + "\n"
                + " ok" * pad
                + "\n"
                + ask
            )

        def length(m):
            return len(
                self.tokenizer.apply_chat_template(
                    m,
                    add_generation_prompt=True,
                    enable_thinking=None,
                    reasoning_effort="off",
                )
            )

        n = target // 14
        for _ in range(5):
            size = length(build(n, 0))
            if 0 <= target - size < 40:
                break
            n = max(50, min(len(entries), int(n * (target - 18) / size)))
        m = build(n, max(0, target - length(build(n, 0))))
        return m, keys

    def context(self):
        for target in (32010, 127868):
            m, keys = self.ledger(target, target + 11)
            for phase in ("cold", "warm"):
                self.chat(f"context/{target}/{phase}", m, 128, expected=keys)
                print("context", target, phase, flush=True)

    def extended(self):
        m, keys = self.ledger(271179, 271190)
        for phase in ("cold", "warm"):
            self.chat(f"context/271179/{phase}", m, 128, expected=keys)
            print("extended", phase, flush=True)

    def extended_output(self):
        m, keys = self.ledger(271179, 271190)
        self.chat("context/271179/warm-long-output", m, 1024, expected=keys)

    def bounds(self):
        # Submit the actual over-limit prompt. The server's error gives its rendered length.
        for target in (138944, 271179, 1026196):
            if self.tokenizer is None:
                from mlx_lm.utils import load_tokenizer

                self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
            prefix = f"Bound test {target}. ALPHA is amber."
            suffix = " BRAVO is green. CHARLIE is blue. List the three values."
            n = target
            for _ in range(2):
                m = msg(prefix + " log" * n + suffix)
                actual = len(
                    self.tokenizer.apply_chat_template(
                        m,
                        add_generation_prompt=True,
                        enable_thinking=None,
                        reasoning_effort="off",
                    )
                )
                n += target - actual
            self.chat(f"bound/{target}", m, 64)
            print("bound", target, flush=True)

    def branches(self):
        """Ask different questions at the end of a shared document."""
        labels = ["ALPHA", "BRAVO", "CHARLIE"]
        for seed in (872, 519):
            m, keys = self.ledger(8192, seed, "Question")
            document = m[0]["content"].removesuffix("Question")
            for i, order in enumerate(
                ((0,), (1,), (2,), (1, 0), (0, 2), (2, 1), (1, 2, 0), (2, 0, 1))
            ):
                names = ", ".join(labels[j] for j in order)
                prompt = (
                    document + f"{names}. Give just the signed passwords for these "
                    "labels, in the given order, one per line, without the labels."
                )
                r = self.chat(
                    f"branches/{seed}/{i}",
                    msg(prompt),
                    48,
                    expected=[keys[j] for j in order],
                )
                print(r["case"], r.get("hits"), flush=True)

    def sessions(self, churn=False):
        label = "churn" if churn else "sessions"
        sessions = []
        for i in range(8):
            m, keys = self.ledger(
                16384 if churn else 2048,
                330 + i if churn else 220 + i,
                "Reply with just the BRAVO password.",
            )
            ans = self.chat(f"{label}/prime/{i}", m, 32, expected=[keys[1]])
            sessions.append(
                (
                    m
                    + [
                        {"role": "assistant", "content": ans["text"]},
                        {
                            "role": "user",
                            "content": "Now give just the CHARLIE password.",
                        },
                    ],
                    keys[2],
                )
            )
        if churn:
            for i in range(2):
                m, keys = self.ledger(
                    127000, 800 + i, "Give the three signed passwords only."
                )
                self.chat(f"churn/scan/{i}", m, 64, expected=keys)
                print("scan", i, flush=True)
        for i, (m, key) in enumerate(sessions):
            self.chat(f"{label}/return/{i}", m, 32, expected=[key])
        print(label, "complete", flush=True)

    def churn(self):
        self.sessions(churn=True)

    def overlap(self):
        # Start the long prefill only once all four short streams have produced output.
        m, keys = self.ledger(
            self.args.mixed_tokens, 908, "Give the three signed passwords only."
        )
        signals = [threading.Event() for _ in range(4)]
        with futures.ThreadPoolExecutor(4) as pool:
            b = threading.Barrier(4)
            jobs = [
                pool.submit(
                    self.chat,
                    f"fair/short/{i}",
                    msg(PROMPTS["code"]),
                    256,
                    first_event=signals[i],
                    barrier=b,
                )
                for i in range(4)
            ]
            for s in signals:
                s.wait(15)
            self.chat("fair/long", m, 64, expected=keys)
            for job in jobs:
                job.result()

    def tool_streams(self):
        """Use three SSE clients alongside three normal clients."""
        self.tools(mixed_only=True)

    def parallel_tools(self):
        """Two calls in one answer, including a local JSON Schema reference."""
        weather = {
            "name": "get_weather",
            "description": "Return the current weather for a single city. To request more than one location, make a separate call for every city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        }
        train = {
            "name": "get_schedule",
            "description": "Return today's departure times for a single numbered station. station_id is an integer.",
            "parameters": {
                "type": "object",
                "properties": {"station_id": {"$ref": "#/$defs/Station"}},
                "$defs": {"Station": {"type": "integer"}},
                "required": ["station_id"],
            },
        }
        instruction = {
            "role": "system",
            "content": (
                "You can use multiple tools at once. For independent requests always "
                "output one separate tool call for each request in the same response. "
                "Do not wait for one result before making the next call."
            ),
        }
        for key, functions, question in (
            (
                "weather",
                [weather],
                "What is the current weather in Lima and Oslo? Use get_weather once "
                "per city. Make the two function calls in parallel now.",
            ),
            (
                "mixed",
                [weather, train],
                "What is the weather in Lima and what is today's departure schedule "
                "for station 175? Use both functions in parallel. I need two tool "
                "calls in the same response.",
            ),
            (
                "pair",
                [train],
                "What time are today's trains from stations 175 and 92? Make two "
                "separate get_schedule calls in one response, one call for each station.",
            ),
        ):
            tools = [dict(type="function", function=fn) for fn in functions]
            for stream in (False, True):
                self.chat(
                    f"parallel/{key}/{int(stream)}",
                    [instruction, *msg(question)],
                    128,
                    tools=tools,
                    tool_choice="auto",
                    parallel_tool_calls=True,
                    stream=stream,
                )

    def paired_tools(self):
        """Repeat the two automatic six-client waves from upstream 338e2ec."""
        fn = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a named city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }
        for case, label, cities in (
            ("tokyo", "Question", ["Tokyo"] * 6),
            (
                "weather",
                "Example",
                ["Tokyo", "London", "Berlin", "Kyoto", "Lima", "Oslo"],
            ),
        ):

            def invoke(name, i, b):
                city = cities[i]
                prompt = (
                    f"{label} 6 version {i}. What is the current weather in {city}? "
                    f"Use the weather function with city {city}."
                )
                return self.chat(
                    name,
                    msg(prompt),
                    100,
                    barrier=b,
                    stream=i % 2 == 1,
                    tools=[fn],
                    tool_choice="auto",
                )

            self.wave(f"paired-tools/{case}", 6, invoke)

    def tools(self, mixed_only=False):
        fn = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up city weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
        cities = ["York", "Oslo", "Lima", "Tokyo", "Perth", "Paris"]
        for count in (6,) if mixed_only else (1, 2, 4, 6):

            def invoke(name, i, b):
                city = cities[i]
                return self.chat(
                    name,
                    msg(f"Trial {count}/{i}. Use get_weather for {city}."),
                    128,
                    barrier=b,
                    stream=count == 6 and i % 2 == 1,
                    tools=[fn],
                    tool_choice="auto",
                )

            self.wave(f"tools/{count}", count, invoke)
        if mixed_only:
            return
        for choice in (
            "required",
            {"type": "function", "function": {"name": "get_weather"}},
        ):
            self.chat(
                "tool-choice/" + ("required" if isinstance(choice, str) else "named"),
                msg("Use get_weather for Oslo."),
                64,
                stream=False,
                tools=[fn],
                tool_choice=choice,
            )

    def plain_json(self):
        for i, (task, target) in enumerate(SEMANTIC_CASES):
            self.chat(
                f"plain-json/{i}",
                msg(task + " Output only raw JSON, without Markdown."),
                128,
                json_target=target,
            )

    def formats(self):
        def request_format(label, fmt):
            self.chat(
                label,
                msg("Generate one JSON value meeting the supplied response format."),
                128,
                stream=False,
                response_format=fmt,
            )

        def fmt(s):
            return {
                "type": "json_schema",
                "json_schema": {"name": "benchmark", "strict": True, "schema": s},
            }

        request_format("format/valid/0", {"type": "json_object"})
        for i, s in enumerate(format_schemas()):
            request_format(f"format/valid/{i + 1}", fmt(s))
        for i, s in enumerate(INVALID_SCHEMAS):
            request_format(f"format/invalid/{i}", fmt(s))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument(
        "--reply-model", help="expected model ID when a proxy remaps the request"
    )
    parser.add_argument("--mixed-tokens", type=int, default=138944)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", help="local checkpoint directory")
    parser.add_argument(
        "groups",
        nargs="+",
        choices=(
            "basics",
            "decode",
            "decode_context",
            "complete",
            "extended_code",
            "switch",
            "answer_recovery",
            "reasoning",
            "code_effort",
            "sweep",
            "distinct",
            "bounds",
            "context",
            "extended",
            "extended_output",
            "branches",
            "sessions",
            "churn",
            "overlap",
            "tools",
            "tool_streams",
            "parallel_tools",
            "paired_tools",
            "formats",
            "plain_json",
        ),
    )
    args = parser.parse_args()
    run = Run(args)
    for group in args.groups:
        print("start", group, flush=True)
        getattr(run, group)()
        print("complete", group, flush=True)


if __name__ == "__main__":
    main()
