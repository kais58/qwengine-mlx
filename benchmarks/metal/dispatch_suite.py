"""Measure cold scans and cache hits over one MLX decoder, after upstream 14e97a1.

Start dispatch_worker.py on the same Mac with a fresh cache for each trial.
Keep the exact prompt calibration, 96-token limit and arrival offsets. Measure
host prefill progress on the worker instead of relying on TP2 stream frames.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from threading import Barrier
from time import monotonic_ns, sleep
from urllib.request import Request, urlopen

import dispatch_work as work
from suite import msg
from stream_checks import read_chat_stream


def driver_hash():
    h = sha256()
    for name in (
        "dispatch_work",
        "dispatch_worker",
        "dispatch_suite",
        "suite",
        "stream_checks",
    ):
        h.update(Path(__file__).with_name(name + ".py").read_bytes())
    return h.hexdigest()


class Tokens:
    def __init__(self, checkpoint):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True
        )

    def raw(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def render(self, text):
        return self.tokenizer.apply_chat_template(
            msg(text),
            add_generation_prompt=True,
            enable_thinking=None,
            reasoning_effort="off",
            return_dict=False,
        )

    def count(self, text):
        return len(self.render(text))


def read_reply(response, model, clock):
    headers = clock()
    work.require(
        response.status == 200
        and response.headers.get_content_type() == "text/event-stream",
        "invalid event stream",
    )
    ids, content, visible, hidden = [], [], [], []

    def frames():
        for line in response:
            if not ids and line.startswith(b"data: "):
                ids.append(work.sha(work.parse(line[6:])["id"]))
            yield line

    def observe(text, thought):
        if thought:
            hidden.append(clock())
        if text:
            visible.append(clock())
            content.append(text)

    finish, usage, calls = read_chat_stream(frames(), model, work.LIMIT, observe)
    return dict(
        response_id=ids[0],
        answer="".join(content),
        finish=finish,
        calls=bool(calls),
        thinking=usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
        hidden_events=len(hidden),
        prompt=usage["prompt_tokens"],
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        tokens=usage["completion_tokens"],
        headers=headers,
        events=visible,
        end=clock(),
    )


class Dispatch:
    def __init__(self, args):
        self.args = args

    def batch(self, trial, items, tokens):
        launch = []
        barrier = Barrier(
            len(items), action=lambda: launch.append(monotonic_ns()), timeout=30
        )
        prepared = []
        for item in items:
            spec = item["case"]
            text = work.render(trial, spec, item["pads"])
            ids = tokens.render(text)
            work.require(len(ids) == item["prompt"], "calibration changed")
            req = Request(
                self.args.url.rstrip("/") + "/chat/completions",
                data=work.encode(work.chat(self.args.model, text)).encode(),
                headers={"Content-Type": "application/json"},
            )
            prepared.append((spec, req, work.sha(work.encode(ids))))

        def clock():
            return monotonic_ns() - launch[0]

        def send(job):
            spec, req, key = job
            offset = round(spec["offset"] * 1e9)
            barrier.wait()
            while (remaining := offset - clock()) > 0:
                sleep(remaining / 1e9)
            sent = clock()
            with urlopen(req, timeout=120) as response:
                return dict(
                    read_reply(response, self.args.model, clock),
                    input_ids=key,
                    sent=sent,
                )

        with ThreadPoolExecutor(len(items)) as pool:
            rows = list(pool.map(send, prepared))

        times = {
            r["input_ids"]: r
            for r in map(json.loads, self.args.progress.read_text().splitlines())
        }
        for row in rows:
            record = times[row["input_ids"]]
            for name in ("prompt", "cached"):
                work.require(
                    record[name] == row[name], "server and stream usage disagree"
                )
            row["prefill"] = record["start"] - launch[0]
            row["chunks"] = [
                [count, start - launch[0], end - launch[0]]
                for count, start, end in record["chunks"]
            ]
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.progress.stat().st_size:
        parser.error("start a fresh worker for each trial")
    client = Dispatch(args)
    tokens = Tokens(args.tokenizer)
    waves = work.calibrate(tokens, args.trial)
    with args.output.open("x") as out:
        print(
            work.encode(
                dict(
                    driver=driver_hash(),
                    trial=args.trial,
                    model=args.model,
                    inputs=waves,
                )
            ),
            file=out,
            flush=True,
        )
        for i, items in enumerate(waves):
            rows = client.batch(args.trial, items, tokens)
            print(work.encode(dict(wave=i, rows=rows)), file=out, flush=True)
            print(
                "wave",
                i,
                "cached",
                [r["cached"] for r in rows],
                "end",
                [round(r["end"] / 1e9, 3) for r in rows],
                flush=True,
            )


if __name__ == "__main__":
    main()
