"""Check the partial commit and filtered sampling trials from upstream 630edb8."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from verify import HERE, read
from verify_lookup import generation, validate_stream

from check_blocks import WIDE
from check_fold import CASES, OFFSET, REPEATS
from compare_speed import (
    check_edits,
    count,
    decode,
    metrics,
    read as streams,
    report,
    wall,
)
from edit_suite import FILTERS, digest, edit_case
from summarize import cached


def replay():
    rows = read("fold-replays")
    expected = [(w, k) for w, counts in CASES.items() for k in counts]
    for (width, kept), row in zip(expected, rows, strict=True):
        assert row["offset"] == OFFSET
        assert (row["width"], row["keep"]) == (width, kept)
        assert row["layers"] == 30 and row["matching_arrays"] == 60
        assert row["state_elements"] == 30 * 32 * 128 * 128
        assert row["conv_elements"] == 30 * 3 * 8192
        native, fold = row["ns"]["native"], row["ns"]["fold"]
        assert len(native) == len(fold) == REPEATS
        assert all(type(t) is int and t > 0 for t in native + fold)
        assert row["gain"] == median(native) / median(fold)
        print(
            width,
            kept,
            "milliseconds",
            round(median(native) / 1e6, 4),
            round(median(fold) / 1e6, 4),
            "speedup",
            round(row["gain"], 3),
        )
    blocks = read("fold-blocks")
    reference = read("release-small") + read("release-blocks")[: len(WIDE)]
    assert len(blocks) == 22 and blocks == reference
    assert all(
        r["different"] == 0 and r["identical_state_arrays"] == 102 for r in blocks
    )
    print(
        "Retained logits",
        sum(r["logits"] for r in blocks),
        "active arrays",
        sum(r["identical_state_arrays"] for r in blocks),
    )


def audit():
    totals = defaultdict(Counter)
    settings = {v: k for k, v in FILTERS.items()}
    rows = read("filters-audit")
    assert len(rows) == 105
    for row in rows:
        name = settings[row["top_p"], row["top_k"], row["min_p"]]
        assert row["vocab"] == 248320
        assert 32 <= row["width"] <= 768
        assert all(
            type(row[k]) is int
            for k in ("width", "vocab", "wrong", "skipped", "native_single")
        )
        assert row["wrong"] == 0
        assert 0 <= row["skipped"] <= row["native_single"] <= row["width"]
        for key in ("width", "skipped", "native_single"):
            totals[name][key] += row[key]
    assert set(totals) == set(FILTERS)
    for name, counts in totals.items():
        assert counts["skipped"] > 0
        print("audit", name, dict(counts))
    aggregate = sum(totals.values(), Counter())
    assert dict(aggregate) == dict(width=61470, skipped=61415, native_single=61428)
    print("all audited rows", dict(aggregate))
    return totals


def filtered(checkpoint):
    if checkpoint:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    totals = audit()
    targets = {
        f"filters/{mode}/{task}/{seed}": edit_case(128, seed, task)
        for mode in FILTERS
        for seed in (126, 127)
        for task in ("rename", "update")
    }
    prompts = {}
    groups = defaultdict(list)
    for label in ("original", "previous-a", "new-a", "new-b", "previous-b", "audited"):
        rows = read("filters-" + label)
        expected_order = [
            f"filters/{mode}/{task}/{seed}"
            for seed in (126, 127)
            for task in ("rename", "update")
            for mode in (FILTERS if task == "rename" else reversed(FILTERS))
        ]
        assert [r["case"] for r in rows] == expected_order
        assert len(set(expected_order)) == len(targets)
        for row in rows:
            name = row["case"]
            mode = name.split("/")[1]
            assert row["temperature"] == 0.7 and row["match_greedy"] is False
            assert (row["top_p"], row["top_k"], row["min_p"]) == FILTERS[mode]
            validate_stream(row, temperature=0.7)
            assert not cached(row) and row["limit"] == 4352
            assert row["usage"]["prompt_tokens"] == prompts.setdefault(
                name, row["usage"]["prompt_tokens"]
            )
            messages, expected = targets[name]
            answer = row["text"].strip()
            assert row["correct"] is (answer == expected)
            assert row["expected_sha256"] == digest(expected)
            assert row["actual_sha256"] == digest(answer)
            if checkpoint:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=None,
                    reasoning_effort="off",
                    return_dict=False,
                )
                assert len(prompt) == row["usage"]["prompt_tokens"]
                assert row["finish"] == "stop"
                assert len(
                    tokenizer.encode(row["text"], add_special_tokens=False)
                ) + 1 == count(row)
            if not row["correct"]:
                print("incorrect file", label, name)
            groups[label.split("-")[0], mode].append(row)
    for mode in FILTERS:
        audit_rows = groups["audited", mode]
        assert len(audit_rows) == 4
        print("audited", mode, sum(r["correct"] for r in audit_rows), "of 4")
        assert totals[mode]["width"] > 0
        for label in ("original", "previous", "new"):
            group = groups[label, mode]
            assert len(group) == (4 if label == "original" else 8)
            m = metrics(group)
            print(
                label,
                mode,
                sum(r["correct"] for r in group),
                "of",
                len(group),
                "median tok/s",
                round(m["median_decode_tps"], 2),
                "median s",
                round(m["median_seconds"], 3),
            )
    for label in ("original", "previous", "new", "audited"):
        rows = [r for mode in FILTERS for r in groups[label, mode]]
        print(label, "all", sum(r["correct"] for r in rows), "of", len(rows))
        if label != "audited":
            print(metrics(rows))
    original = {r["case"]: r for mode in FILTERS for r in groups["original", mode]}
    for label in ("previous", "new"):
        for correct_only in (False, True):
            pairs = [
                (original[r["case"]], r)
                for mode in FILTERS
                for r in groups[label, mode]
                if not correct_only or (r["correct"] and original[r["case"]]["correct"])
            ]
            print(
                label,
                "correct only" if correct_only else "all",
                len(pairs),
                "paired",
                sum(r["text"] == b["text"] for b, r in pairs),
                "identical",
                "smallest gain",
                round(min(decode(r) / decode(b) for b, r in pairs), 3),
                "decode gain",
                round(
                    median(decode(r) for b, r in pairs)
                    / median(decode(b) for b, r in pairs),
                    3,
                ),
                "time gain",
                round(
                    median(wall(b) for b, r in pairs)
                    / median(wall(r) for b, r in pairs),
                    3,
                ),
            )
    return groups


def release(checkpoint, series="fold"):
    for name in ("matching", "override", "pairs-matching", "pairs-override"):
        before, after = [read(f"{label}-{name}") for label in ("release", series)]
        old = {r["case"]: r for r in before}
        lengths = {
            "matching": 50,
            "override": 68,
            "pairs-matching": 6,
            "pairs-override": 6,
        }
        assert len(old) == len(before) == len(after) == lengths[name]
        assert set(old) == {r["case"] for r in after}
        for r in after:
            p = old[r["case"]]
            if series == "history":
                if name.endswith("override") and not r["case"].startswith("decode/"):
                    assert r["match_greedy"] is False
                else:
                    assert "match_greedy" not in r
            if not r["case"].startswith("decode/"):
                validate_stream(r)
            for key in (
                "text",
                "finish",
                "reasoning_sha256",
                "reasoning_chars",
                "effort",
                "limit",
                "correct",
                "expected_sha256",
                "actual_sha256",
            ):
                assert r.get(key) == p.get(key), (r["case"], key)
            assert r["usage"] == p["usage"]
        for label in ("changes", "renames", "bigfiles", "longedits", "pairs"):
            rows = [r for r in after if r["case"].startswith(label + "/")]
            if rows:
                print(
                    name,
                    label,
                    sum(r["correct"] for r in rows),
                    "correct of",
                    len(rows),
                    "median rates",
                    round(
                        metrics([old[r["case"]] for r in rows])["median_decode_tps"], 2
                    ),
                    round(metrics(rows)["median_decode_tps"], 2),
                )
        if name.startswith("pairs-"):
            continue
        prefix = HERE.parent / "2026-12-12-studio"
        control = streams(
            [prefix / "before.jsonl.gz", prefix / "edits-before.jsonl.gz"],
            require_checked=True,
        )
        actual = streams([HERE / f"{series}-{name}.jsonl.gz"], require_checked=True)
        assert len(actual) == (48 if name == "override" else 30)
        if checkpoint:
            check_edits(actual, checkpoint)
        comparison = report({k: control[k] for k in actual}, actual)
        assert not comparison["changed"]
        for kind in ("cold_edits", "revision_followup", "open"):
            if kind in comparison["groups"]:
                result = comparison["groups"][kind]
                print(
                    name,
                    kind,
                    result["identical"],
                    "matched",
                    result["after"],
                    "decode",
                    round(result["decode_speedup"], 2),
                    "wall",
                    round(result["request_speedup"], 2),
                )
    if series == "fold":
        generation(series)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-edits", type=Path)
    args = parser.parse_args()
    replay()
    filtered(args.check_edits)
    release(args.check_edits)
