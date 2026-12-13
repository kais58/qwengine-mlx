"""Check the effect of early GPU submissions on two versions of an HTTP worker.

Both paths use real server entry points on the same Mac. Alternate build
order and rotate the six open prompts. Follow each set with two complete
edits. Time both the matching default and the per-request fast override.
"""

import argparse
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from check_gate_streams import jobs, stats  # noqa: E402
from compare_restarts import expected_jobs, load, require, signature, verify_streams  # noqa: E402
from restart_suite import Client, fingerprint, msg, record, worker  # noqa: E402


BEFORE = "cdbdb84d659cdbff7291c22bdb7d479b3d77f60e89a6d7c9bd5d53b44d1c0374"
BUILDS = ("before", "after")
MODES = {"matching": {}, "fast": {"match_greedy": False}}


def driver():
    h = sha256(HERE.read_bytes())
    for name in (
        "check_gate_streams.py",
        "restart_suite.py",
        "suite.py",
        "edit_suite.py",
        "stream_checks.py",
    ):
        h.update(HERE.with_name(name).read_bytes())
    return h.hexdigest()


def order(n):
    profiles = tuple(MODES)
    return BUILDS[:: 1 if n % 2 else -1], profiles[:: 1 if n % 4 in (1, 0) else -1]


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.pop("OPENAI_API_KEY", None)
    builds, profiles = order(args.trial)
    out = dict(trial=args.trial, driver=driver(), runs=[])
    for name in builds:
        launch = copy(args)
        if name == "before":
            launch.candidate = args.before
        with worker(launch, "matching") as (url, engine):
            require(
                (engine == BEFORE) == (name == "before"), "incorrect comparison builds"
            )
            client = Client(SimpleNamespace(model="qwen4", url=url, output=args.output))
            groups = []
            for mode in profiles:
                options = MODES[mode]
                client.chat(
                    "warmup", msg("List integers one through twenty."), 64, **options
                )
                rows = []
                for case, messages, limit, effort, target in jobs(args.trial):
                    response = client.chat(
                        case, messages, limit, effort=effort, **options
                    )
                    if target is not None:
                        require(response["text"] == target, "wrong edit")
                    row = record(response, messages)
                    rows.append(row)
                    print(
                        name,
                        mode,
                        case,
                        row["tokens"],
                        row["us"][-1] - row["us"][0],
                        flush=True,
                    )
                groups.append(dict(mode=mode, options=options, rows=rows))
            out["runs"].append(dict(build=name, worker=engine, groups=groups))
    require(out["driver"] == driver(), "driver changed")
    with args.output.open("x") as f:
        print(json.dumps(out, separators=(",", ":"), allow_nan=False), file=f)


def compare(data, after, *, count=6, tokenizer=None):
    require(1 <= count <= 6 and after != BEFORE, "missing new build")
    result = {}
    seen = {}
    all_rows = {m: {k: [] for k in BUILDS} for m in MODES}
    for i, trial in zip(range(1, count + 1), data, strict=True):
        require(
            trial["driver"] == driver() and trial["trial"] == i, "wrong trial or driver"
        )
        builds, profiles = order(i)
        cases = list(expected_jobs(jobs(i), tokenizer))
        for build, run in zip(builds, trial["runs"], strict=True):
            require(
                run["build"] == build
                and run["worker"] == (BEFORE if build == "before" else after),
                "wrong worker",
            )
            last = 0
            for mode, group in zip(profiles, run["groups"], strict=True):
                require(
                    group["mode"] == mode and group["options"] == MODES[mode],
                    "wrong option",
                )
                rows = group["rows"]
                verify_streams(rows, cases)
                require(rows[0]["us"][0] >= last, "requests overlapped")
                last = rows[-1]["us"][-1]
                for row, c in zip(rows, cases, strict=True):
                    if c[4] is None:
                        require(
                            row["tokens"] == 384 and row["finish"] == "length",
                            "short answer",
                        )
                    else:
                        require(
                            row["answer_sha256"] == c[4]
                            and row["finish"] == "stop"
                            and row["reasoning_chars"] == 0,
                            "wrong edit",
                        )
                    key = mode, c[0]
                    output = (row["prompt"], row["reasoning_chars"], signature(row))
                    require(seen.setdefault(key, output) == output, "answer changed")
                all_rows[mode][build].append(rows)
    for mode in MODES:
        for label, take in (("new text", slice(0, 6)), ("edits", slice(6, 8))):
            detail = {}
            times = []
            for build in BUILDS:
                detail[build], clocks = stats([x[take] for x in all_rows[mode][build]])
                times.append(clocks)
            for j, k in ((1, "decode"), (2, "wall")):
                ratios = [a[j] / b[j] for a, b in zip(*times, strict=True)]
                detail[k] = dict(
                    ratios=ratios,
                    wins=sum(x > 1 for x in ratios),
                    median=median(ratios),
                )
            result[mode + " " + label] = detail
    return result


def table(data):
    rows = [
        "| Requests | Before tok/s | After tok/s | Median paired decode gain | Decode wins | Before s | After s | Paired wall gain | Wall wins |",
        "| --- |" + " ---: |" * 8,
    ]
    for k, v in data.items():
        a, b = v["before"], v["after"]
        d, w = v["decode"], v["wall"]
        n = len(d["ratios"])
        rows.append(
            f"| {k} | {a['pooled_tps']:.2f} | {b['pooled_tps']:.2f} | {d['median']:.3f}× | {d['wins']}/{n} | {a['total_s']:.3f} | {b['total_s']:.3f} | {w['median']:.3f}× | {w['wins']}/{n} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="*")
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    p.add_argument("--before", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--trial", type=int, choices=range(1, 7))
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.inputs:
        tok = None
        if args.tokenizer:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        summary = compare(load(args.inputs), fingerprint(args.candidate), tokenizer=tok)
        print(json.dumps(summary, indent=2) if args.json else table(summary))
    elif all((args.before, args.checkpoint, args.draft, args.output, args.trial)):
        run(args)
    else:
        p.error("provide --before, --checkpoint, --draft, --output and --trial to run")
