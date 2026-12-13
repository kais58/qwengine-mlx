"""Recheck the M4 Max follow-up trials without loading the model."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import check_greedy as greedy  # noqa: E402
from check_blocks import CASES  # noqa: E402
from check_prefill import WIDTHS, TRIALS  # noqa: E402


from compare_speed import (  # noqa: E402
    check_edits,
    count,
    group,
    metrics,
    read as read_streams,
    report,
)
from summarize import cached  # noqa: E402


def read(name):
    with gzip.open(HERE / (name + ".jsonl.gz"), "rt") as f:
        return [json.loads(line) for line in f]


def prefill(name="prefill", block_name="blocks"):
    rows = read(name)
    checked, timed = rows[: len(WIDTHS)], rows[len(WIDTHS) :]
    for size, observed in zip(WIDTHS, checked, strict=True):
        assert observed == dict(
            width=size,
            logits=size * 248320,
            layers=40,
            different=0,
            identical_state_arrays=102,
        )
    print(
        sum(r["logits"] for r in checked),
        "logits",
        sum(r["identical_state_arrays"] for r in checked),
        "matching cache arrays",
    )
    for (width, blocks, head), record in zip(TRIALS, timed, strict=True):
        assert (record["width"], record["blocks"], record["head"]) == (
            width,
            blocks,
            head,
        )
        rates = {}
        for label in ("mlx", "tiles"):
            times = record["ns"][label]
            assert len(times) == 5 and all(type(t) is int and t > 0 for t in times)
            rates[label] = width * blocks * 1e9 / median(times)
        assert rates == record["rows_s"]
        print(
            width,
            "scored" if head else "prefill",
            *(round(r, 2) for r in rates.values()),
            "rows/s",
        )
    states = read(block_name)
    controls = [w for _, w in CASES] + [1, 4, 2, 3, 5, 7]
    for (offset, width), keep, result in zip(CASES * 2, controls, states, strict=True):
        assert result == dict(
            offset=offset,
            width=width,
            keep=keep,
            logits=keep * 248320,
            different=0,
            identical_state_arrays=102,
        )
    print(len(states), "whole and partial verification blocks")


def summarize(reference, candidate):
    assert len(reference) == len(candidate) and reference
    elapsed = [r["elapsed_s"] - r["first_s"] for r in candidate]
    count = greedy.TOKENS - 1
    work = [r["work"] for r in candidate]
    return dict(
        requests=len(candidate),
        identical=sum(
            a["text"] == b["text"] for a, b in zip(reference, candidate, strict=True)
        ),
        median=median(count / dt for dt in elapsed),
        pooled=len(candidate) * count / sum(elapsed),
        proposed=sum(w["draft_rows"] for w in work),
        accepted=sum(w["draft_accepted"] for w in work),
    )


def overrides(checkpoint):
    base = HERE.parent / "2026-12-12-studio"
    before = read_streams(
        [base / "before.jsonl.gz", base / "edits-before.jsonl.gz"], require_checked=True
    )
    after = read_streams([HERE / "overrides.jsonl.gz"], require_checked=True)
    expected = {
        k: r for k, r in before.items() if group(k) in {"source", "generated", "open"}
    }
    assert len(expected) == 36
    result = report(expected, after)
    assert not result["changed"]
    for name in ("cold_edits", "source", "generated", "open"):
        data = result["groups"][name]
        print(
            name,
            data["identical"],
            "identical",
            round(data["after"]["median_decode_tps"], 2),
            "tok/s",
            round(data["decode_speedup"], 2),
            "x",
            round(data["worst_decode_speedup"], 2),
            "x minimum",
            round(data["after"]["median_seconds"], 3),
            "s",
            round(data["request_speedup"], 2),
            "x wall",
        )
    assert result["groups"]["cold_edits"]["decode_at_least_10x"] == 18
    for name in ("cold_edits", "open"):
        assert result["groups"][name]["identical"] == 18
    if checkpoint:
        check_edits(after, checkpoint)


def changes(checkpoint):
    from edit_variants import cases

    tokenizer = None
    if checkpoint:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tasks = list(cases(HERE.parents[3]))
    assert len(tasks) == len({key for key, _, _ in tasks}) == 8
    previous = {}
    for tag in ("before", "matching", "fast"):
        rows = read("changes-" + tag)
        for (key, messages, expected), r in zip(tasks, rows, strict=True):
            assert key == r["case"] and r["limit"] == 4096
            assert r.get("temperature", 0) == 0 and r["effort"] == "off"
            assert r["expected_sha256"] == greedy.digest(expected)
            assert r["actual_sha256"] == greedy.digest(r["text"].strip())
            assert r["correct"] is (expected == r["text"].strip())
            assert r["status"] == 200 and r["stream_checked"] and not r.get("error")
            times = [r["start"], *r["events"], r["end"]]
            assert len(times) >= 4 and times == sorted(times)
            assert 0 <= times[0] <= times[1] < times[-1] < float("inf")
            assert cached(r) == 0 and r["reasoning_chars"] == 0
            u = r["usage"]
            assert 1 < count(r) <= r["limit"] and u["prompt_tokens"] > 0
            assert u["total_tokens"] == u["prompt_tokens"] + count(r)
            assert r["finish"] in ("length", "stop")
            if tokenizer:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=None,
                    reasoning_effort="off",
                    return_dict=False,
                )
                assert len(prompt) == u["prompt_tokens"]
                encoded = tokenizer.encode(r["text"], add_special_tokens=False)
                assert len(encoded) + (r["finish"] == "stop") == count(r), key
            if tag == "before":
                previous[key] = r
            else:
                assert previous[key]["usage"]["prompt_tokens"] == u["prompt_tokens"]
        same = [
            r["case"]
            for r in rows
            if (r["text"], count(r), r["finish"])
            == (
                previous[r["case"]]["text"],
                count(previous[r["case"]]),
                previous[r["case"]]["finish"],
            )
        ]
        correct = [r["case"] for r in rows if r["correct"]]
        assert len(same) == len(tasks)
        assert set(previous).difference(correct) == {"changes/class", "changes/fields"}
        print(
            tag,
            "identical",
            len(same),
            "correct",
            len(correct),
            "missed",
            [key for key in previous if key not in correct],
            metrics(rows),
        )


def multilingual():
    results = {}
    for label in ("ordinary", "matching", "fast", "short", "supplemented"):
        rows = read("multilingual-" + label)
        assert len(rows) == 2 * len(greedy.TASKS)
        for trial in (1, 2):
            subset = [r for r in rows if r["trial"] == trial]
            greedy.validate(subset, trial, speculative=label != "ordinary")
            if label != "ordinary":
                ref = [r for r in results["ordinary"] if r["trial"] == trial]
                assert [r["prompt"] for r in ref] == [r["prompt"] for r in subset]
            if label in ("matching", "short", "supplemented"):
                greedy.compare(ref, subset, trial)
        results[label] = sorted(rows, key=lambda r: r["trial"])
    for name, task in (
        ("all", slice(None)),
        ("initial", slice(0, 9)),
        ("added", slice(9, 12)),
        ("Japanese", slice(9, 10)),
        ("Bengali", slice(10, 11)),
        ("Arabic", slice(11, 12)),
    ):

        def select(rows):
            n = len(greedy.TASKS)
            return rows[:n][task] + rows[n:][task]

        for label, rows in results.items():
            stats = summarize(select(results["ordinary"]), select(rows))
            print(
                name,
                label,
                stats["requests"],
                stats["identical"],
                "same",
                round(stats["median"], 2),
                "median",
                round(stats["pooled"], 2),
                "pooled",
                str(stats["accepted"]) + "/" + str(stats["proposed"]),
                "draft",
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to check the assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-edits", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    prefill()
    overrides(args.check_edits)
    changes(args.check_edits)
    multilingual()
