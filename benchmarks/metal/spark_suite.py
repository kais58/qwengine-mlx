"""Run the public Qwen4 client from upstream 5f24fcf on a fresh MLX worker.

Supply bench_qwen4.py from claidler/qwen4-35b-a3b-dgx-spark at
ee317684887a06d1b357a7f11bbb6fb6eb44e5cc. Only the stream digests, counters,
grades and the client's summary statistics leave the process.
"""

import argparse
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import runpy
from unittest.mock import patch
from urllib import request

from restart_suite import digest, worker
from stream_checks import read_chat_stream, require

CLIENT = "a7703256bef761f5a79a933ceac1299e099976e4c30f791e8dde625e17946470"
CASES = (
    "warmup",
    "off-0",
    "off-1",
    "low-0",
    "low-1",
    "c2-0",
    "c2-1",
    "c4-0",
    "c4-1",
    "c4-2",
    "c4-3",
    "cold",
    "followup",
    "wrapper",
    "weather",
)


def order(trial):
    profiles = ("original", "matching")
    return profiles if trial % 2 else profiles[::-1]


def invoke(path, trial, base=None):
    """Keep the public clocks and request bodies. Inspect the streams afterwards."""
    require(sha256(path.read_bytes()).hexdigest() == CLIENT, "unexpected public client")
    suite = runpy.run_path(str(path))["run_suite"]
    salt = str(1780100000 + trial)
    rows = []
    real = request.urlopen
    url = base or "http://127.0.0.1"

    @contextmanager
    def capture(req, **kwargs):
        if isinstance(req, str):
            require(req == url + "/metrics", "unexpected metrics URL")
            if base is None:
                raise OSError("offline")
            with real(req, **kwargs) as stream:
                yield stream
            return
        require(req.full_url == url + "/v1/chat/completions", "unexpected chat URL")
        lines = []
        rows.append((req.data, lines))
        if base is None:
            yield [b"data: [DONE]"]
            return

        def read(source):
            for line in source:
                lines.append(line)
                yield line

        with real(req, **kwargs) as stream:
            yield read(stream)

    with patch.object(request, "urlopen", capture), redirect_stdout(StringIO()):
        result = suite(url, "qwen4", "mac", salt, quick=False)
    require(len(rows) == len(CASES), "wrong request count")
    # Concurrent requests can arrive in either order. Sort by the cN-i prefix.
    for start, end in ((5, 7), (7, 11)):
        rows[start:end] = sorted(rows[start:end], key=lambda r: r[0])
    return result, rows


def record(case, raw, lines):
    body = json.loads(raw)
    content, thoughts = [], []

    def on_text(text, thought):
        content.append(text)
        thoughts.append(thought)

    finish, usage, calls = read_chat_stream(lines, "qwen4", body["max_tokens"], on_text)
    answer, reasoning = "".join(content), "".join(thoughts)
    functions = [c["function"] for c in calls]
    row = dict(
        case=case,
        request=sha256(raw).hexdigest(),
        answer=digest(answer),
        reasoning=digest(reasoning),
        tools=digest(json.dumps(functions, sort_keys=True)),
        reasoning_chars=len(reasoning),
        visible_chars=len(answer),
        finish=finish,
        prompt=usage["prompt_tokens"],
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        tokens=usage["completion_tokens"],
    )
    # The public client uses substring checks. Also require standalone
    # numbers so that a mention of module_077 alone cannot satisfy the TTL.
    if case in ("cold", "followup"):
        numbers = ("3438", "82") if case == "cold" else ("2333", "77")
        row["numbers"] = all(
            re.search(r"(?<!\w)" + n + r"(?!\w)", answer) for n in numbers
        )
    elif case == "wrapper":
        row["placeholder"] = "Checked turn" in answer
        row["mentions_lock"] = "RLock" in answer
    elif case == "weather":
        row["seattle"] = (
            len(functions) == 1
            and functions[0]["name"] == "get_weather"
            and json.loads(functions[0]["arguments"]) == {"city": "Seattle"}
            and finish == "tool_calls"
        )
    return row


def measure(args, profile):
    with worker(args, profile, cache_entries=32, cache_mib=16384) as (url, engine):
        result, streams = invoke(args.client, args.trial, url.removesuffix("/v1"))
    rows = [record(case, *stream) for case, stream in zip(CASES, streams, strict=True)]
    for key in ("label", "model", "url"):
        del result[key]
    return dict(profile=profile, worker=engine, summary=result, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "candidate", "checkpoint", "draft", "client", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--trial", type=int, choices=range(1, 9), required=True)
    args = p.parse_args()
    expected = [
        sha256(raw).hexdigest() for raw, _ in invoke(args.client, args.trial)[1]
    ]
    runs = []
    for profile in order(args.trial):
        item = measure(args, profile)
        require([r["request"] for r in item["rows"]] == expected, "different prompts")
        runs.append(item)
        print(profile, len(item["rows"]), "streams checked", flush=True)
    data = dict(trial=args.trial, client=CLIENT, runs=runs)
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
