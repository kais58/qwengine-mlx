"""Check the answer-history, prompt index and draft retry measurements."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from verify import HERE, greedy, read, summarize
from verify_lookup import ORIGINAL, validate_stream

from check_index import AllMatches, REPEATS, inputs, workload
from compare_speed import count, decode, metrics, report, read as streams, wall
from series_suite import LIMIT, digest, problems
from suite import msg
from summarize import cached

POLICIES = ("period", "extend", "retry")


def index(checkpoint):
    prompts = iter(inputs(checkpoint)) if checkpoint else None
    for r, size in zip(read("history-index"), (20950, 123948), strict=True):
        assert r["prompt_tokens"] == size and r["queries"] == 384
        if prompts:
            tokens = next(prompts)
            assert len(tokens) == size
            queries = workload(tokens)
            old = AllMatches(tokens)
            expected = [old.find(*pair) for pair in queries]
            assert sum(p is not None for p in expected) == r["hits"]
            content = json.dumps([tokens, queries, expected]).encode()
            assert hashlib.sha256(content).hexdigest() == r["sha256"]
        for variant in ("previous", "compact"):
            data = r["measurements"][variant]
            for key in ("build_ns", "probe_ns"):
                assert len(data[key]) == REPEATS
                assert all(type(n) is int and n > 0 for n in data[key])
            assert 0 < data["live_bytes"] <= data["peak_bytes"]
            print(
                size,
                variant,
                "ms",
                median(data["build_ns"]) / 1e6,
                median(data["probe_ns"]) / 1e6,
                "ms in total",
                median(
                    a + b
                    for a, b in zip(data["build_ns"], data["probe_ns"], strict=True)
                )
                / 1e6,
                "bytes",
                data["live_bytes"],
            )


def steps(rows, label, maximum):
    data = read(label + "-steps")
    position = 0
    stats = {}
    for row in rows:
        source_counts = Counter()
        total = 0
        while total < count(row):
            entry = data[position]
            position += 1
            source, width, kept = [entry[k] for k in ("source", "width", "kept")]
            assert all(type(v) is int for v in (entry["start"], width, kept))
            assert entry["start"] == total
            assert 1 <= kept <= width <= min(row["limit"] - total, maximum)
            bounds = {
                "single": (1, 1),
                "prompt": (2, maximum),
                "period": (2, maximum),
                "draft": (2, 8),
                "extended": (12, 32),
            }
            low, high = bounds[source]
            assert low <= width <= high
            source_counts[source + "_calls"] += 1
            source_counts[source + "_proposed"] += width - 1
            source_counts[source + "_accepted"] += kept - 1
            if source == "extended":
                # The first seven guesses were already in the draft.
                source_counts["additional_proposed"] += width - 8
                source_counts["additional_accepted"] += max(0, kept - 8)
            total += kept
        assert total == count(row)
        assert total == sum(
            v
            for k, v in source_counts.items()
            if k.endswith(("_calls", "_accepted")) and not k.startswith("additional_")
        )
        if source_counts["extended_calls"]:
            print(
                "draft extensions",
                row["case"],
                source_counts["extended_calls"],
                "calls",
                source_counts["additional_accepted"],
                "of",
                source_counts["additional_proposed"],
            )
        stats.setdefault(row["case"].split("/")[0], Counter()).update(source_counts)
    assert position == len(data)
    for kind, counts in stats.items():
        print(label, kind, dict(counts))
    print(label, "all steps", len(data), dict(sum(stats.values(), Counter())))
    return stats


def same(a, b):
    return all(
        a.get(k) == b.get(k) for k in ("text", "finish", "reasoning_sha256", "usage")
    )


def series(checkpoint):
    if checkpoint:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    work = {key: (prompt, target) for key, prompt, target in problems()}
    assert len(work) == 10 and len({v[0] for v in work.values()}) == 10
    sizes = {}
    data = {}
    for tag in (
        "base",
        "prior",
        "oldfast",
        "latest",
        "fast",
        "latest-probe",
        "fast-probe",
    ):
        label = "series-" + tag
        rows = read(label)
        group = {r["case"]: r for r in rows}
        assert len(rows) == len(group) and group.keys() == work.keys()
        fast = tag in ("oldfast", "fast", "fast-probe")
        for key, r in group.items():
            validate_stream(r)
            assert cached(r) == 0 and r["limit"] == LIMIT
            assert r.get("match_greedy") is (False if fast else None)
            prompt, expected = work[key]
            text = r["text"].strip()
            assert r["input_sha256"] == digest(prompt)
            assert r["expected_sha256"] == digest(expected)
            assert r["actual_sha256"] == digest(text)
            assert r["correct"] is (text == expected)
            if r["correct"]:
                assert r["finish"] == "stop"
            n = r["usage"]["prompt_tokens"]
            assert sizes.setdefault(key, n) == n
            if checkpoint:
                ids = tokenizer.apply_chat_template(
                    msg(prompt),
                    add_generation_prompt=True,
                    enable_thinking=None,
                    reasoning_effort="off",
                    return_dict=False,
                )
                assert len(ids) == n
                if r["correct"]:
                    output = tokenizer.encode(r["text"], add_special_tokens=False)
                    assert len(output) + 1 == count(r)
                    assert r["initial_chars"] == len(tokenizer.decode(output[:1]))
        if tag.endswith("-probe"):
            control = data[tag.removesuffix("-probe")]
            assert all(same(r, control[k]) for k, r in group.items())
            stats = steps(rows, label.removesuffix("-probe"), 768 if fast else 128)
            assert stats["series"]["period_accepted"] > 0
            continue
        data[tag] = group
        for part in ("all", "series", "exceptions"):
            keys = [k for k in work if part == "all" or k.startswith(part + "/")]
            subset = [group[k] for k in keys]
            original = [data["base"][k] for k in keys]
            a, b = (metrics(values) for values in (original, subset))
            eq = [same(x, y) for x, y in zip(original, subset, strict=True)]
            print(
                part,
                tag,
                sum(eq),
                "same",
                sum(r["correct"] for r in subset),
                "correct",
                b,
                "median ratio",
                b["median_decode_tps"] / a["median_decode_tps"],
                "wall ratio",
                a["median_seconds"] / b["median_seconds"],
            )
            assert all(eq)
            assert all(group[k]["text"] == work[k][1] for k in keys)
            if part == "all":
                gains = [
                    decode(y) / decode(x) for x, y in zip(original, subset, strict=True)
                ]
                wall_gains = [
                    wall(x) / wall(y) for x, y in zip(original, subset, strict=True)
                ]
                print(
                    tag,
                    "minimum paired gain",
                    min(gains),
                    "wall",
                    min(wall_gains),
                    "at least 10x",
                    sum(g >= 10 for g in gains),
                    "wall",
                    sum(g >= 10 for g in wall_gains),
                )
                continue
            for key in keys:
                r = group[key]
                print(
                    tag,
                    key,
                    r["usage"]["prompt_tokens"],
                    count(r),
                    r["correct"],
                    round(decode(r), 2),
                    round(decode(r) / decode(data["base"][key]), 3),
                    round(r["end"] - r["start"], 3),
                )


def open_text():
    control = streams([ORIGINAL / "before.jsonl.gz"], require_checked=True)
    for group in POLICIES:
        requests = []
        for repeat in ("a", "b"):
            launch = streams(
                [HERE / f"history-{group}-{repeat}.jsonl.gz"], require_checked=True
            )
            assert len(launch) == 18
            comparison = report({k: control[k] for k in launch}, launch)
            assert not comparison["changed"]
            requests.extend(launch.values())
            print(group, repeat, comparison["groups"]["open"]["after"])
        for task in ("", "code/", "prose/", "json/", "code/high/", "code/off/"):
            selection = [r for r in requests if r["case"].startswith("decode/" + task)]
            print(group, task or "all", len(selection), metrics(selection))
    audited = read("history-open-probe")
    assert len(audited) == 6 and len({r["case"] for r in audited}) == 6
    for row in audited:
        assert same(row, control[row["case"]])
        assert row["stream_checked"] and row["status"] == 200
    print("checked", len(audited), "additional streams")
    steps(audited, "history-open", 128)


def languages():
    for suffix, trials, controls, candidates in (
        (
            "prompts",
            (1, 2),
            "multilingual-ordinary",
            ["fold-prompts", *(f"history-{v}-prompts" for v in POLICIES)],
        ),
        (
            "hold",
            (3, 4),
            "history-ordinary-hold",
            ["history-prior-hold", "history-retry-hold"],
        ),
    ):
        ordinary = read(controls)
        assert len(ordinary) == 24
        print(suffix, controls, summarize(ordinary, ordinary))
        for tag in candidates:
            rows = read(tag)
            assert len(rows) == len(ordinary)
            for trial in trials:
                reference, measured = (
                    [r for r in group if r["trial"] == trial]
                    for group in (ordinary, rows)
                )
                greedy.compare(reference, measured, trial)
            measured = summarize(ordinary, rows)
            assert measured["identical"] == len(ordinary)
            print(suffix, tag, measured)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-edits", type=Path)
    args = p.parse_args()
    index(args.check_edits)
    open_text()
    series(args.check_edits)
    languages()
