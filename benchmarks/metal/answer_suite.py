"""Score actual answers, not just agreement, on six deterministic tasks.

Two fresh inputs per task per trial. Send each with reasoning off and high.
Use every order of three workers exactly once. Verify a strict JSON contract
on synthetic data. No model output is ever treated as executable code.
"""

import argparse
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
from types import SimpleNamespace
from unittest.mock import patch
from urllib import request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_restarts import ORIGINAL, ROW, load, rates, require, signature  # noqa: E402
from restart_suite import Client, ORDERS, digest, fingerprint, msg, record, worker  # noqa: E402
from summarize import sign_test  # noqa: E402

LIMIT = 768
RULE = "Reply only with one JSON array of integers. Do not use Markdown or explain the answer."


def problems(index):
    """Produce a fresh set, alternating smaller and larger data sets."""
    rng = Random(12849 + index)
    n = (8, 12)[index % 2]
    ids = rng.sample(range(12, 97), n)

    ledger = [
        [rng.choice("ABCD"), rng.randint(-6, 12), rng.choice(["yes", "yes", "no"])]
        for _ in ids
    ]
    yield (
        "ledger",
        (
            "Each row contains a department, a signed amount in dollars and an approval flag. "
            "Sum the amounts with flag yes for each department. Return four totals in order A, B, C, D. "
            "Use zero for a department with no approved entries."
        ),
        ledger,
        [sum(v for d, v, ok in ledger if d == name and ok == "yes") for name in "ABCD"],
    )

    times = [[team, rng.randint(1, 9), rng.randint(1, 5)] for team in ids]
    yield (
        "ranking",
        (
            "Each row contains a team number, its points and its penalties. "
            "Rank teams by more points first. Break ties by fewer penalties first and then "
            "by smaller team number first. Return just the team numbers in rank order."
        ),
        times,
        [r[0] for r in sorted(times, key=lambda r: (-r[1], r[2], r[0]))],
    )

    values = [rng.randint(1, 9) for _ in ids]
    start = rng.randint(1, 8)
    state = start
    trace = []
    for v in values:
        state = (2 * state + v) % 17
        trace.append(state)
    yield (
        "loop",
        (
            f"Trace this Python loop using the supplied values. Return the list called trace.\n"
            f"state = {start}\ntrace = []\nfor v in values:\n"
            "    state = (2 * state + v) % 17\n    trace.append(state)"
        ),
        values,
        trace,
    )

    jobs = sorted(
        [[rng.randint(0, 5 * n), rng.randint(1, 6)] for _ in ids], key=lambda r: r[0]
    )
    finishes = []
    free = 0
    for arrival, length in jobs:
        free = max(free, arrival) + length
        finishes.append(free)
    yield (
        "queue",
        (
            "One printer is free at time 0. Jobs must run in the listed order. Each row is "
            "[arrival time, duration]. Each job starts as soon as it has arrived and the printer "
            "is free. A job finishing at time t frees the printer at t. Return the finish times in order."
        ),
        jobs,
        finishes,
    )

    labels = ids[: n // 2]
    events = [[x, rng.choice(["open", "closed"])] for x in labels]
    events.extend([[rng.choice(labels), rng.choice(["open", "closed"])] for _ in ids])
    rng.shuffle(events)
    final = dict(events)
    yield (
        "status",
        (
            "Each row sets the status of a ticket. The rows are in chronological order. "
            "Only the last status for each ticket counts. List the ticket numbers still open, "
            "once each in increasing numeric order. If none are open, return an empty array."
        ),
        events,
        sorted(k for k, v in final.items() if v == "open"),
    )

    catalog = [[item, rng.randint(1, 6)] for item in ids]
    units = dict(catalog)
    cart = [[item, rng.randint(1, 5)] for item in rng.sample(ids, n // 2 + 1)]
    yield (
        "cart",
        (
            "The catalog has [item number, price in dollars] pairs. The cart has "
            "[item number, quantity] pairs. Return one line total in dollars per cart row, "
            "in cart order. Do not include an overall total."
        ),
        dict(catalog=catalog, cart=cart),
        [units[item] * qty for item, qty in cart],
    )


def cases(trial):
    require(type(trial) is int and 1 <= trial <= len(ORDERS), "bad trial")
    entries = []
    for index in (trial * 2 - 2, trial * 2 - 1):
        for task, instruction, data, target in problems(index):
            prompt = f"{instruction}\n{RULE}\nInput data\n" + json.dumps(
                data, separators=(",", ":")
            )
            for effort in ("off", "high"):
                name = f"decode/answers/{task}/{index}/{effort}"
                entries.append((name, msg(prompt), effort, target))
    Random(3551 + trial).shuffle(entries)
    return entries


def answer(text, target):
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return False, False
    well_formed = isinstance(value, list) and all(type(v) is int for v in value)
    return well_formed, well_formed and value == target


def payload(messages, effort, fast):
    result = dict(
        model="qwen4",
        messages=messages,
        temperature=0,
        max_tokens=LIMIT,
        reasoning_effort=effort,
        stream=True,
        stream_options={"include_usage": True},
    )
    if fast:
        result["match_greedy"] = False
    return digest(json.dumps(result, sort_keys=True))


def measure(args, profile):
    opts = {"match_greedy": False} if profile == "fast" else {}
    rows = []
    with worker(args, profile) as (url, engine):
        client = Client(SimpleNamespace(model="qwen4", url=url, output=args.output))
        client.chat("warmup", msg("List integers one through twenty."), 24, **opts)
        send = request.urlopen
        bodies = []

        def capture(req, *a, **kwargs):
            bodies.append(req.data)
            return send(req, *a, **kwargs)

        for name, messages, effort, _ in cases(args.trial):
            with patch.object(request, "urlopen", capture):
                r = client.chat(name, messages, LIMIT, effort=effort, **opts)
            actual = digest(json.dumps(json.loads(bodies.pop()), sort_keys=True))
            require(
                not bodies and actual == payload(messages, effort, profile == "fast"),
                "request changed",
            )
            rows.append(
                dict(
                    **record(r, messages, allow_one_event=True),
                    body_sha256=actual,
                    text=r["text"],
                )
            )
            if len(rows) % 6 == 0:
                print(profile, len(rows), "replies", flush=True)
    return dict(profile=profile, worker=engine, rows=rows)


def check_row(row, case, fast, end=0, tokenizer=None):
    name, messages, effort, target = case
    require(
        set(row) == ROW | {"text", "body_sha256"}
        and row["body_sha256"] == payload(messages, effort, fast)
        and row["prompt_sha256"] == digest(json.dumps(messages, sort_keys=True))
        and row["case"] == name
        and row["effort"] == effort
        and row["cached"] == 0
        and row["answer_sha256"] == digest(row["text"])
        and row["limit"] == LIMIT
        and type(row["tokens"]) is int
        and 1 < row["tokens"] <= LIMIT
        and row["finish"] in ("stop", "length")
        and (row["tokens"] == LIMIT or row["finish"] == "stop"),
        "bad response metadata",
    )
    require(
        len(row["reasoning_sha256"]) == 64
        and all(x in "0123456789abcdef" for x in row["reasoning_sha256"])
        and type(row["reasoning_chars"]) is int
        and row["reasoning_chars"] >= 0
        and (row["reasoning_chars"] == 0) == (row["reasoning_sha256"] == digest(""))
        and (effort != "off" or row["reasoning_chars"] == 0),
        "invalid reasoning metadata",
    )
    us = row["us"]
    require(
        len(us) >= 3
        and all(type(t) is int for t in us)
        and us == sorted(us)
        and us[0] >= end
        and us[-1] > us[1],
        "bad clocks",
    )
    require(type(row["prompt"]) is int and row["prompt"] > 0, "missing prompt")
    if tokenizer:
        ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=None,
            reasoning_effort=effort,
            return_dict=False,
        )
        require(len(ids) == row["prompt"], "wrong prompt length")
    valid, correct = answer(row["text"], target)
    return dict(**row, valid=valid, correct=correct and row["finish"] == "stop")


def verify(data, engine, tokenizer=None):
    require(
        len(data) == len(ORDERS) == 6 and engine != ORIGINAL, "incomplete experiment"
    )
    groups = {profile: [] for profile in ORDERS[0]}
    for trial, entry in enumerate(data, 1):
        require(
            set(entry) == {"trial", "runs"}
            and entry["trial"] == trial
            and tuple(r["profile"] for r in entry["runs"]) == ORDERS[trial - 1],
            "wrong order",
        )
        tasks = cases(trial)
        for run in entry["runs"]:
            profile = run["profile"]
            require(
                set(run) == {"profile", "worker", "rows"}
                and run["worker"] == (ORIGINAL if profile == "original" else engine),
                "wrong worker",
            )
            end = 0
            for row, case in zip(run["rows"], tasks, strict=True):
                groups[profile].append(
                    check_row(row, case, profile == "fast", end, tokenizer)
                )
                end = row["us"][-1]
    for group in zip(*groups.values(), strict=True):
        require(len({row["prompt"] for row in group}) == 1, "inputs differ in length")
    return groups


def summarize(rows, baseline):
    require(len(rows) == len(baseline) > 0, "empty comparison")
    speed, wall = rates(rows)
    pairs = list(zip(rows, baseline, strict=True))
    require(all(a["case"] == b["case"] for a, b in pairs), "mismatched tasks")
    correct = sum(r["correct"] for r in rows)
    return dict(
        n=len(rows),
        correct=correct,
        well_formed=sum(r["valid"] for r in rows),
        stopped=sum(r["finish"] == "stop" for r in rows),
        same_answer=sum(a["text"] == b["text"] for a, b in pairs),
        same_both=sum(signature(a) == signature(b) for a, b in pairs),
        helped=sum(a["correct"] and not b["correct"] for a, b in pairs),
        hurt=sum(b["correct"] and not a["correct"] for a, b in pairs),
        tokens=sum(r["tokens"] for r in rows),
        decode=median(speed),
        median_seconds=median(wall),
        seconds=sum(wall),
        correct_per_minute=60 * correct / sum(wall),
    )


def report(groups):
    result = {}
    for profile, items in groups.items():
        stats = {}
        cuts = {
            "all": lambda r: True,
            "off": lambda r: r["effort"] == "off",
            "high": lambda r: r["effort"] == "high",
        }
        for task, *_ in problems(0):
            cuts[task] = lambda r, task=task: r["case"].split("/")[2] == task
        for name, match in cuts.items():
            stats[name] = summarize(
                [r for r in items if match(r)],
                [r for r in groups["original"] if match(r)],
            )
        offsets = range(0, len(items), 24)
        paired = [
            summarize(items[i : i + 24], groups["original"][i : i + 24])
            for i in offsets
        ]
        wins = sum(t["helped"] > t["hurt"] for t in paired)
        losses = sum(t["helped"] < t["hurt"] for t in paired)
        stats["accuracy_by_launch"] = dict(
            wins=wins,
            losses=losses,
            ties=len(paired) - wins - losses,
            p=sign_test(wins, losses),
        )
        result[profile] = stats
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("inputs", type=Path, nargs="*")
    p.add_argument("--trial", type=int, choices=range(1, 7))
    for name in ("original", "checkpoint", "draft", "output"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    if args.trial is None:
        tok = None
        if args.tokenizer:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        groups = verify(load(args.inputs), fingerprint(args.candidate), tok)
        print(json.dumps(report(groups), indent=2))
    else:
        if (
            not all((args.original, args.checkpoint, args.draft, args.output))
            or args.output.exists()
        ):
            p.error("specify original, checkpoint, draft and a fresh output file")
        os.environ.pop("OPENAI_API_KEY", None)
        result = dict(
            trial=args.trial, runs=[measure(args, s) for s in ORDERS[args.trial - 1]]
        )
        with args.output.open("x") as f:
            print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
