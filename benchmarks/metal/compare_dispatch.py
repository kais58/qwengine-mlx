"""Audit the warehouse workload on a single-decoder Mac Studio.

A warm answer is counted as early only when its HTTP response finishes
before the worker starts submitting the last cold prefill chunk.
Include all errors and slow responses in rates.
"""

import argparse
from collections import Counter
import gzip
import json
from math import ceil
from pathlib import Path
import re
from statistics import median

import dispatch_work as work
from dispatch_work import require
from dispatch_suite import Tokens, driver_hash


def digest(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)


def check_row(row, item):
    spec = item["case"]
    prompt = item["prompt"]
    expected = work.D if spec["rev"] else 0
    require(
        all(
            work.uint(row[k])
            for k in ("prompt", "cached", "tokens", "thinking", "hidden_events")
        )
        and row["prompt"] == prompt
        and row["cached"] == expected
        and 0 < row["tokens"] <= work.LIMIT
        and row["thinking"] <= row["tokens"],
        "invalid usage or unmatched cache hit",
    )
    require(
        isinstance(row["answer"], str)
        and row["finish"] in ("stop", "length", "tool_calls")
        and type(row["calls"]) is bool
        and row["calls"] == (row["finish"] == "tool_calls")
        and digest(row["response_id"])
        and digest(row["input_ids"]),
        "invalid stream receipt",
    )
    clocks = [row["sent"], row["headers"], *row["events"], row["end"]]
    require(
        all(map(work.uint, clocks))
        and clocks == sorted(clocks)
        and clocks[0] < clocks[-1]
        and bool(row["events"]) == bool(row["answer"])
        and 0 <= clocks[0] - round(spec["offset"] * 1e9) <= 100_000_000,
        "stream timing or launch offset changed",
    )
    when = row["prefill"]
    require(work.uint(when) and when >= row["sent"], "start before request")
    position = expected
    for n, start, t in row["chunks"]:
        require(
            work.uint(n)
            and 0 < n - position <= 1024
            and work.uint(start)
            and work.uint(t)
            and t >= start >= when,
            "invalid worker progress",
        )
        position, when = n, t
    require(position == prompt - 1 and when <= clocks[2], "incomplete prefill")


def verify(records, tokenizer=None):
    meta, *waves = records
    trial = meta["trial"]
    require(meta["driver"] == driver_hash(), "different client or worker")
    work.check_inputs(meta["inputs"], trial)
    require(len(waves) == len(meta["inputs"]), "incomplete wave set")
    seen = set()
    prior = {}
    result = []
    for i, (wave, items) in enumerate(zip(waves, meta["inputs"], strict=True)):
        rows = wave["rows"]
        require(wave["wave"] == i and len(rows) == len(items), "wave changed")
        if i < 10:
            require(
                max(r["sent"] for r in rows) < min(r["end"] for r in rows),
                "requests did not overlap",
            )
        else:
            scan = rows[0]
            require(
                all(scan["prefill"] < r["sent"] < scan["end"] for r in rows[1:]),
                "edits must arrive during the scan",
            )
        for j, (row, item) in enumerate(zip(rows, items, strict=True)):
            check_row(row, item)
            spec = item["case"]
            if tokenizer is not None:
                text = work.render(trial, spec, item["pads"])
                raw = tokenizer.raw(text)
                ids = tokenizer.render(text)
                require(
                    len(ids) == row["prompt"]
                    and work.sha(work.encode(ids)) == row["input_ids"]
                    and len(raw) == item["raw"]
                    and work.sha(work.encode(raw)) == item["tokens_sha256"]
                    and work.sha(work.encode(raw[: work.D])) == item["prefix"]
                    and raw[:8] == item["head"]
                    and raw[work.D : work.D + work.PAGE] == item["page"],
                    "tokenization changed",
                )
            for key in (row["response_id"], row["input_ids"]):
                require(key not in seen, "duplicate response or input")
                seen.add(key)
            root = spec["root"]
            truth = work.expected(trial, spec)
            errors = work.mistakes(row, truth, prior.get(root))
            prior[root] = truth
            early = None
            if i >= 10 and j:
                early = row["end"] < rows[0]["chunks"][-1][1]
            result.append(dict(row, wave=i, root=root, early=early, errors=errors))
    return result


def latency(rows):
    duration = [r["end"] - r["sent"] for r in rows]
    first = [r["events"][0] - r["sent"] for r in rows if r["events"]]
    p95 = sorted(duration)[ceil(0.95 * len(duration)) - 1]
    return dict(
        n=len(rows),
        correct=sum(not r["errors"] for r in rows),
        first_ms=round(median(first) / 1e6, 3) if first else None,
        done_ms=round(median(duration) / 1e6, 3),
        p95_done_ms=round(p95 / 1e6, 3),
    )


def summary(rows):
    elapsed = sum(max(r["end"] for r in rows if r["wave"] == i) for i in range(12))
    good = sum(not r["errors"] for r in rows)
    edits = [r for r in rows if r["early"] is not None]
    scans = [r for r in rows if r["wave"] >= 10 and r["early"] is None]
    return dict(
        n=len(rows),
        correct=good,
        errors=dict(Counter(e for r in rows for e in r["errors"])),
        stops=sum(r["finish"] == "stop" for r in rows),
        prompt=sum(r["prompt"] for r in rows),
        cached=sum(r["cached"] for r in rows),
        generated=sum(r["tokens"] for r in rows),
        seconds=round(elapsed / 1e9, 6),
        correct_per_min=round(60e9 * good / elapsed, 3),
        output_tps=round(1e9 * sum(r["tokens"] for r in rows) / elapsed, 3),
        paired=latency(rows[:30]),
        edits=dict(
            latency(edits),
            early=sum(r["early"] for r in edits),
            early_correct=sum(r["early"] and not r["errors"] for r in edits),
        ),
        scans=latency(scans),
        overlap=[
            dict(
                last_chunk_start_ms=round(c["chunks"][-1][1] / 1e6, 3),
                after_edits_sent=c["chunks"][-1][1]
                > max(r["sent"] for r in edits if r["wave"] == c["wave"]),
                edits_done_ms=[
                    round(r["end"] / 1e6, 3) for r in edits if r["wave"] == c["wave"]
                ],
            )
            for c in scans
        ],
    )


def compare(left, right, tokenizer=None):
    require(left[0] == right[0], "mismatched trial, model, inputs or client")
    a, b = verify(left, tokenizer), verify(right, tokenizer)
    require(
        {r["response_id"] for r in a}.isdisjoint(r["response_id"] for r in b),
        "reused stream",
    )
    quality = Counter()
    for x, y in zip(a, b, strict=True):
        require(x["input_ids"] == y["input_ids"], "different input")
        quality["identical_text"] += x["answer"] == y["answer"]
        if x["errors"] and y["errors"]:
            quality["both_wrong"] += 1
            quality["identical_wrong"] += x["answer"] == y["answer"]
        elif x["errors"] or y["errors"]:
            quality["candidate_only" if x["errors"] else "baseline_only"] += 1
        else:
            quality["both_correct"] += 1
    return dict(
        trial=left[0]["trial"],
        quality=dict(quality),
        baseline=summary(a),
        candidate=summary(b),
    )


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return list(map(work.parse, f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    tokens = Tokens(args.tokenizer) if args.tokenizer else None
    print(json.dumps(compare(load(args.before), load(args.after), tokens), indent=2))


if __name__ == "__main__":
    main()
