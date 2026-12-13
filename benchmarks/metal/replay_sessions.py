"""Replay the five greedy groups from each archive trial on a release worker.

Sampled groups are omitted. Check the same 120 inputs against the original
uncached replies without interpreting the shorter run as a timing comparison.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_sessions import check, check_stream, load, require  # noqa: E402
from restart_suite import fingerprint, worker  # noqa: E402
from session_suite import Session, digest, driver_hash, prompts  # noqa: E402


def measure(args):
    os.environ.pop("OPENAI_API_KEY", None)
    path = args.output
    if path.exists():
        raise FileExistsError(path)
    groups = []
    with worker(args, "matching", cache_entries=32, cache_mib=16384) as (url, engine):
        client = Session(SimpleNamespace(url=url, model="qwen4", output=path))
        for i, (_, temp, texts) in enumerate(prompts(args.trial)):
            if temp:
                continue
            rows = client.batch(texts, temp, 672)
            for r, text in zip(rows, texts, strict=True):
                require(r["input_sha256"] == digest(text), "wrong prompt")
                check_stream(r, 672, i == 0, False)
            groups.append(dict(wave=i, requests=rows))
            print(
                "completed",
                args.trial,
                i,
                "cached",
                [r["cached"] for r in rows],
                flush=True,
            )
    data = dict(trial=args.trial, driver=driver_hash(), worker=engine, groups=groups)
    with path.open("x") as f:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=f)


def compare(base, runs, candidate):
    trials = len(runs)
    require(trials == 8, "expected eight trials")
    driver = check(base, trials, 672)
    require(driver == driver_hash(), "client changed")
    cache = Counter()
    counts = Counter()
    for trial, run in enumerate(runs, 1):
        require(
            run["trial"] == trial
            and run["driver"] == driver
            and run["worker"] == candidate,
            "wrong trial, driver or engine",
        )
        selected = [w for w in base if w["trial"] == trial and w["temperature"] == 0]
        for old, new in zip(selected, run["groups"], strict=True):
            require(old["wave"] == new["wave"], "out of order")
            for a, b in zip(old["requests"], new["requests"], strict=True):
                check_stream(b, 672, new["wave"] == 0, True)
                require(
                    a["cached"] == 0
                    and a["input_sha256"] == b["input_sha256"]
                    and a["prompt"] == b["prompt"],
                    "unpaired reference",
                )
                cache[b["cached"]] += 1
                answer = a["text_sha256"] == b["text_sha256"]
                reasoning = a["reasoning_sha256"] == b["reasoning_sha256"]
                counts["answer"] += answer
                counts["reasoning"] += reasoning
                counts["both"] += answer and reasoning
                counts["started"] += b["answer_us"] is not None
    require(sum(cache.values()) == 120, "missing replies")
    print("cached tokens", dict(cache), "of 120", dict(counts))
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("inputs", type=Path, nargs="*")
    for option in ("draft", "checkpoint", "output"):
        p.add_argument("--" + option, type=Path)
    p.add_argument("--trial", type=int, choices=range(1, 9))
    args = p.parse_args()
    if args.trial:
        if args.inputs or not (args.draft and args.checkpoint and args.output):
            p.error("measurement needs draft, checkpoint and output")
        measure(args)
    elif args.reference and args.inputs:
        compare(load([args.reference]), load(args.inputs), fingerprint(args.candidate))
    else:
        p.error("provide a trial to measure or a reference and the recorded runs")
