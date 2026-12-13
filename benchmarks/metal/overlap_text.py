"""Measure a code stream overlapping a cold inventory lookup on the M4 Max.

Adapt the event clocks and launch delays in upstream cbacc53 to text.
Each overlap uses two different prompts, a shared monotonic clock, no
cached tokens, and a client signal for the start of the second request.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from hashlib import sha256
from itertools import pairwise
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
from threading import Event
from time import sleep
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_waves  # noqa: E402
from code_waves import ORDERS, PROFILES  # noqa: E402
from compare_restarts import (
    ORIGINAL,
    expected_jobs,
    fingerprint,
    load,
    require,
    verify_streams,
)  # noqa: E402
from restart_suite import Client, digest, msg, record, worker  # noqa: E402

CASES = ((8192, "code"), (8192, "read"), (32768, "code"), (32768, "read"))


def driver():
    h = sha256(code_waves.driver().encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def delay(size, first):
    return 180000 if first == "code" else {8192: 270000, 32768: 650000}[size]


def inputs(trial, index, lines, pad):
    seed = 1000 + trial * 10 + index
    rng = Random(seed)
    tags = rng.sample(range(10000, 100000), 3)
    rows = [
        f"Section {i} stored {rng.randrange(100, 999)} crates." for i in range(lines)
    ]
    for name, position, value in reversed(
        list(zip(("A", "B", "C"), (10, lines // 2, lines - 10), tags, strict=True))
    ):
        rows.insert(position, f"Depot {name} has dispatch ID {value}.")
    prompt = (
        f"Ledger {seed}. Read the inventory.\n"
        + "\n".join(rows)
        + "\n"
        + " ok" * pad
        + "\n"
    )
    read = msg(
        prompt
        + "Give the three dispatch IDs in depot A, B, C order. Return only a JSON array of three integers."
    )
    code = msg(f"Office {seed}. " + code_waves.TASKS["code"])
    return {"code": code, "read": read}, tags


def calibrate(tokenizer, trial, index):
    size = CASES[index][0]

    def count(lines, pad):
        m = inputs(trial, index, lines, pad)[0]["read"]
        return len(
            tokenizer.apply_chat_template(
                m,
                add_generation_prompt=True,
                enable_thinking=None,
                reasoning_effort="off",
                return_dict=False,
            )
        )

    n = size // 13
    for _ in range(6):
        # Include one filler word to keep the two surrounding newlines
        # in separate tokens throughout calibration.
        actual = count(n, 1)
        if 0 <= size - actual < 64:
            break
        n = int(n * (size - 24) / actual)
    pad = 1 + size - actual
    require(0 <= pad <= 64 and count(n, pad) == size, "inventory calibration failed")
    return n, pad


def correct(text, expected):
    try:
        result = json.loads(text)
    except ValueError:
        return False
    return result == expected and all(type(k) is int for k in result)


def pair(client, trial, index, shape):
    size, first = CASES[index]
    messages, _ = inputs(trial, index, *shape)
    signal = Event()

    class Mark:
        def wait(self, timeout=None):
            signal.set()

    def send(which):
        kwargs = {}
        if which == first:
            if which == "code":
                kwargs["first_event"] = signal
            else:
                kwargs["barrier"] = Mark()
        return client.chat(
            "decode/" + which, messages[which], 768 if which == "code" else 64, **kwargs
        )

    other = "read" if first == "code" else "code"
    with ThreadPoolExecutor(2) as pool:
        jobs = {first: pool.submit(send, first)}
        if not signal.wait(90):
            jobs[first].result()
            raise RuntimeError("first request produced no launch signal")
        # Leave a small margin for the signalling thread to take its timestamp.
        sleep((delay(size, first) + 2000) / 1e6)
        jobs[other] = pool.submit(send, other)
        responses = {k: job.result() for k, job in jobs.items()}
    require(
        all(r["text"].strip() and not r.get("tool_calls") for r in responses.values()),
        "missing text",
    )
    return dict(
        shape=list(shape),
        code=record(responses["code"], messages["code"]),
        read=record(responses["read"], messages["read"]),
        lookup=responses["read"]["text"],
    )


def validate_pair(trial, index, data, tokenizer=None):
    size, first = CASES[index]
    require(set(data) == {"shape", "code", "read", "lookup"}, "unexpected result")
    lines, pad = data["shape"]
    require(
        type(lines) is int
        and size // 20 < lines < size // 6
        and type(pad) is int
        and 0 <= pad <= 64,
        "wrong ledger shape",
    )
    messages, answer = inputs(trial, index, lines, pad)
    for item, limit in (("code", 768), ("read", 64)):
        task = ("decode/" + item, messages[item], limit, "off", None)
        r = data[item]
        verify_streams([r], expected_jobs([task], tokenizer))
        require(
            not r["reasoning_chars"] and r["answer_sha256"] != digest(""),
            "unexpected reasoning or empty content",
        )
    c, b = data["code"], data["read"]
    require(
        c["tokens"] == 768
        and c["finish"] == "length"
        and b["prompt"] == size
        and b["answer_sha256"] == digest(data["lookup"]),
        "changed counts or response",
    )
    t, q = c["us"], b["us"]
    offset = q[0] - t[1] if first == "code" else t[0] - q[0]
    require(
        delay(size, first) <= offset <= delay(size, first) + 50000,
        "start outside window",
    )
    require(
        max(q[0], t[0]) < min(q[1], t[-2]) and t[1] < t[-2], "requests did not overlap"
    )
    gaps = list(pairwise(t[1:-1]))
    intersect = [y - x for x, y in gaps if max(q[0], x) < min(q[1], y)]
    return dict(
        code_first_ms=(t[1] - t[0]) / 1000,
        code_gap_ms=max(y - x for x, y in gaps) / 1000,
        gaps_during_read=len(intersect),
        longest_during_read_ms=max(intersect, default=0) / 1000,
        read_first_ms=(q[1] - q[0]) / 1000,
        read_s=(q[-1] - q[0]) / 1e6,
        both_s=(max(t[-1], q[-1]) - min(t[0], q[0])) / 1e6,
        code_rate=767e6 / (t[-1] - t[1]),
        correct=b["finish"] == "stop" and correct(data["lookup"], answer),
    )


def measure(args, profile, calibrations):
    cfg = copy(args)
    observer = None
    kind = "matching"
    if profile != "matching":
        cfg.original = args.original if profile == "original" else args.candidate
        kind = "original"
        observer = (code_waves.__file__,)
    with worker(cfg, kind, observer=observer) as (url, engine):
        c = Client(SimpleNamespace(model="qwen4", url=url, output=args.output))
        c.chat("warmup", msg("Count from 1 through 20."), 48)
        pairs = []
        for index, shape in enumerate(calibrations):
            entry = pair(c, args.trial, index, shape)
            metrics = validate_pair(args.trial, index, entry)
            pairs.append(entry)
            print(profile, *CASES[index], metrics, flush=True)
    return dict(profile=profile, worker=engine, pairs=pairs)


def verify(trials, engine, tokenizer=None, count=6):
    require(1 <= count <= 6 and engine != ORIGINAL, "wrong trial count or engine")
    values = {(mode, i): [] for mode in PROFILES for i in range(len(CASES))}
    for trial, data in zip(range(1, count + 1), trials, strict=True):
        require(
            set(data) == {"trial", "driver", "runs"}
            and data["driver"] == driver()
            and data["trial"] == trial,
            "wrong trial",
        )
        runs = {}
        for mode, run in zip(ORDERS[trial - 1], data["runs"], strict=True):
            require(
                set(run) == {"profile", "worker", "pairs"}
                and run["profile"] == mode
                and run["worker"] == (ORIGINAL if mode == "original" else engine)
                and len(run["pairs"]) == len(CASES),
                "wrong launch or request count",
            )
            runs[mode] = run["pairs"]
        for mode in PROFILES:
            end = 0
            for i, item in enumerate(runs[mode]):
                old = runs["original"][i]
                row = validate_pair(trial, i, item, tokenizer)
                times = [item[k]["us"] for k in ("code", "read")]
                require(
                    end <= min(t[0] for t in times) and item["shape"] == old["shape"],
                    "crossed trials or mismatched inputs",
                )
                end = max(t[-1] for t in times)
                for which in ("code", "read"):
                    require(
                        item[which]["prompt"] == old[which]["prompt"],
                        "prompt count changed",
                    )
                    row[which + "_same"] = (
                        item[which]["answer_sha256"] == old[which]["answer_sha256"]
                    )
                values[mode, i].append(row)
    result = []
    for i, (size, first) in enumerate(CASES):
        for mode in PROFILES:
            trials = values[mode, i]
            summary = {
                k: (sum if type(v) is bool else median)(r[k] for r in trials)
                for k, v in trials[0].items()
            }
            result.append(
                dict(size=size, first=first, mode=mode, trials=count, **summary)
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="*", type=Path)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--trial", choices=range(1, 7), type=int)
    for k in ("original", "output", "checkpoint", "draft"):
        p.add_argument("--" + k, type=Path)
    args = p.parse_args()
    tok = None
    if args.checkpoint:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    engine = fingerprint(args.candidate)
    if args.trial is None:
        result = verify(load(args.inputs), engine, tok)
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    if (
        args.inputs
        or not all((args.original, args.draft, args.checkpoint, args.output))
        or args.output.exists()
    ):
        p.error("provide both workers, model, draft and a new output file")
    os.environ.pop("OPENAI_API_KEY", None)
    shapes = [calibrate(tok, args.trial, i) for i in range(len(CASES))]
    runs = [measure(args, k, shapes) for k in ORDERS[args.trial - 1]]
    with args.output.open("x") as f:
        print(
            json.dumps(
                dict(trial=args.trial, runs=runs, driver=driver()),
                separators=(",", ":"),
                allow_nan=False,
            ),
            file=f,
        )


if __name__ == "__main__":
    main()
