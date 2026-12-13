"""Reconstruct the wide lookup, multi-part edit and cached continuation results."""

import argparse
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from verify import HERE, greedy, prefill, read, summarize

from check_blocks import DRAFT_WIDTHS, WIDE, WIDTHS
from compare_speed import (
    check_edits,
    count,
    decode,
    group,
    metrics,
    read as streams,
    report,
)
from edit_variants import cases, rename_pairs
import long_edits
from suite import Run
from summarize import cached, ttft

ORIGINAL = HERE.parent / "2026-12-12-studio"
REPO = HERE.parents[3]


def blocks(series="lookup"):
    prefill(f"{series}-prefill", f"{series}-small")
    rows = read(f"{series}-blocks")
    checks, times = rows[: len(WIDE)], rows[len(WIDE) :]
    for (offset, width, keep), r in zip(WIDE, checks, strict=True):
        assert r == dict(
            offset=offset,
            width=width,
            keep=keep,
            logits=248320 * keep,
            different=0,
            identical_state_arrays=102,
        )
    print(
        sum(r["logits"] for r in checks),
        "logits",
        sum(r["identical_state_arrays"] for r in checks),
        "arrays",
    )
    for width, r in zip(WIDTHS, times, strict=True):
        assert (r["offset"], r["width"], r["positions"]) == (3411, width, 384)
        assert r["identical_state_arrays"] == 102
        assert len(r["ns"]) == 3 and all(type(t) is int and t > 0 for t in r["ns"])
        assert r["rows_s"] == 384e9 / median(r["ns"])
        print(width, round(r["rows_s"], 2), "supplied rows/s")


def draft_widths():
    for label in ("before", "after"):
        times = read("draft-widths-" + label)
        for width, r in zip(DRAFT_WIDTHS, times, strict=True):
            assert (r["offset"], r["width"], r["positions"]) == (3411, width, 840)
            assert r["identical_state_arrays"] == 102
            assert len(r["ns"]) == 3 and all(type(t) is int and t > 0 for t in r["ns"])
            assert r["rows_s"] == 840e9 / median(r["ns"])
            print("draft width", label, width, round(r["rows_s"], 2), "supplied rows/s")


def generation(series):
    baseline, measured = read("multilingual-ordinary"), read(series + "-prompts")
    for trial in (1, 2):
        a, b = [
            [r for r in rows if r["trial"] == trial] for rows in (baseline, measured)
        ]
        greedy.validate(a, trial, speculative=False)
        greedy.validate(b, trial, speculative=True)
        greedy.compare(a, b, trial)
    print("multilingual", summarize(baseline, measured))


def earlier(tag, checkpoint, series="lookup"):
    before = streams(
        [ORIGINAL / "edits-before.jsonl.gz", ORIGINAL / "before.jsonl.gz"],
        require_checked=True,
    )
    candidate = streams([HERE / f"{series}-{tag}.jsonl.gz"], require_checked=True)
    groups = {"revision", "source", "generated"}
    if tag == "override":
        groups.add("open")
        if series == "packed":
            groups.remove("revision")
    paired = {k: r for k, r in before.items() if group(k) in groups}
    expected = (
        dict(lookup=48, packed=36, release=48)[series] if tag == "override" else 30
    )
    assert len(paired) == expected
    if checkpoint:
        check_edits(paired, checkpoint)
        check_edits(candidate, checkpoint)
    result = report(paired, candidate)
    assert not result["changed"]
    for label in ("cold_edits", "source", "generated", "revision_followup", "open"):
        if label in result["groups"]:
            r = result["groups"][label]
            print(
                tag,
                label,
                r["identical"],
                "identical",
                r["after"],
                "decode",
                round(r["decode_speedup"], 2),
                "wall",
                round(r["request_speedup"], 2),
                "minimum",
                round(r["worst_decode_speedup"], 2),
                "10x",
                r["decode_at_least_10x"],
            )


def validate_stream(row, *, temperature=0):
    assert row["status"] == 200 and row["stream_checked"] and not row.get("error")
    assert row.get("temperature", 0) == temperature and row["effort"] == "off"
    times = [row["start"], *row["events"], row["end"]]
    assert len(times) >= 4 and times == sorted(times)
    assert 0 <= times[0] <= times[1] < times[-1] < float("inf")
    usage = row["usage"]
    assert 0 <= cached(row) < usage["prompt_tokens"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + count(row)
    assert 1 < count(row) <= row["limit"] and row["reasoning_chars"] == 0
    assert row["finish"] in ("length", "stop")


def edits(checkpoint):
    tasks = {
        k: (m, 4096, exp) for fn in (cases, rename_pairs) for k, m, exp in fn(REPO)
    }
    for key, m, limit, exp in long_edits.sources(REPO):
        tasks[key] = (m, limit, exp)
    for n in long_edits.LENGTHS:
        for phase in ("cold", "warm"):
            tasks[f"longedits/{n}/{phase}"] = (None, 4352, long_edits.ledger_edit(n)[1])
    assert len(tasks) == 20
    tokenizer = None
    if checkpoint:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)

        def render(messages, **kwargs):
            return tokenizer.apply_chat_template(messages, return_dict=False, **kwargs)

        client = Run.__new__(Run)
        client.tokenizer = SimpleNamespace(apply_chat_template=render)
        for key, m, limit, exp in long_edits.ledgers(client):
            assert tasks[key] == (None, limit, exp)
            tasks[key] = (m, limit, exp)
    previous = {}
    for tag, expected_count in (
        ("before", 12),
        ("matching", 50),
        ("override", 68),
        ("packed-matching", 50),
        ("release-matching", 50),
        ("release-override", 68),
    ):
        rows = read(tag if "-" in tag else "lookup-" + tag)
        assert len(rows) == expected_count
        if tag == "before":
            rows = read("changes-before") + rows
        measured = {r["case"]: r for r in rows if r["case"] in tasks}
        assert set(tasks) == set(measured)
        for key, (messages, limit, expected) in tasks.items():
            row = measured[key]
            validate_stream(row)
            assert row["limit"] == limit
            assert row["expected_sha256"] == greedy.digest(expected)
            assert row["actual_sha256"] == greedy.digest(row["text"].strip())
            assert row["correct"] is (row["text"] == expected)
            if key.startswith(("longedits/", "bigfiles/")):
                assert row["correct"] and row["finish"] == "stop"
            u = row["usage"]
            assert cached(row) == (
                u["prompt_tokens"] - 1 if key.endswith("/warm") else 0
            )
            if tokenizer:
                prompt = render(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=None,
                    reasoning_effort="off",
                )
                assert len(prompt) == u["prompt_tokens"], key
                tokens = tokenizer.encode(row["text"], add_special_tokens=False)
                assert len(tokens) + (row["finish"] == "stop") == count(row), key
            if tag == "before":
                previous[key] = row
            else:
                ref = previous[key]
                assert (u, row["text"], row["finish"]) == (
                    ref["usage"],
                    ref["text"],
                    ref["finish"],
                ), key
        for label in ("changes", "renames", "bigfiles", "longedits"):
            subset = [r for key, r in measured.items() if key.startswith(label + "/")]
            print(
                tag,
                label,
                len(subset),
                "same",
                sum(r["correct"] for r in subset),
                "correct",
                metrics(subset),
            )
            for r in subset:
                k = r["case"]
                print(
                    k,
                    round(decode(r), 2),
                    round(ttft(r), 3),
                    round(r["end"] - r["start"], 3),
                    round(decode(r) / decode(previous[k]), 2),
                    r["correct"],
                )


def fences(checkpoint):
    tokenizer = None
    if checkpoint:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    for name in (
        "fences-matching",
        "fences-override",
        "packed-matching",
        "release-matching",
        "release-override",
    ):
        variant = name.split("-")[-1]
        old = streams([HERE / f"lookup-{variant}.jsonl.gz"], require_checked=True)
        updated = streams([HERE / f"{name}.jsonl.gz"], require_checked=True)
        new = {k: r for k, r in updated.items() if k.startswith("revision/")}
        comparison = report(
            {k: r for k, r in old.items() if k.startswith("revision/")}, new
        )
        assert len(new) == 12 and not comparison["changed"]
        if checkpoint:
            check_edits(new, checkpoint)
        for key, r in new.items():
            _, file, i = key.split("/")
            prefix = {"backend": 1488, "download_model": 2332}[file]
            assert cached(r) == (prefix if int(i) else 0)
            assert cached(old[key]) == (prefix + 5 if int(i) >= 2 else 0)
        for stage in ("0", "1", "2345"):
            keys = [key for key in new if key[-1] in stage]
            for label, data in (("old", old), ("new", new)):
                print("file", name, stage, label, metrics([data[key] for key in keys]))
    previous = {}
    for tag in (
        "pairs-before",
        "pairs-matching",
        "pairs-override",
        "packed-pairs",
        "release-pairs-matching",
        "release-pairs-override",
    ):
        pairs = read(tag)
        for (key, messages, limit, expected), r in zip(
            long_edits.file_pairs(REPO), pairs, strict=True
        ):
            validate_stream(r)
            assert key == r["case"] and limit == r["limit"]
            assert r["expected_sha256"] == greedy.digest(expected)
            assert r["actual_sha256"] == greedy.digest(r["text"].strip())
            assert r["correct"] is (r["text"] == expected)
            prefix = {"summarize": 2667, "suite": 4650, "recurrent": 16832}[
                key.split("/")[1]
            ]
            assert cached(r) == (
                prefix if tag != "pairs-before" and key.endswith("/1") else 0
            )
            if tokenizer:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=None,
                    reasoning_effort="off",
                    return_dict=False,
                )
                assert len(prompt) == r["usage"]["prompt_tokens"]
                if cached(r):
                    assert (
                        tokenizer.decode(prompt[cached(r) - 2 : cached(r)]) == "```\n\n"
                    )
                assert len(tokenizer.encode(r["text"], add_special_tokens=False)) + (
                    r["finish"] == "stop"
                ) == count(r)
            if tag == "pairs-before":
                previous[key] = r
            else:
                base = previous[key]
                assert base["usage"]["prompt_tokens"] == r["usage"]["prompt_tokens"]
                assert (base["text"], count(base), base["finish"]) == (
                    r["text"],
                    count(r),
                    r["finish"],
                )
            print(
                tag,
                key,
                cached(r),
                r["correct"],
                round(ttft(r), 3),
                round(r["end"] - r["start"], 3),
                round(decode(r), 2),
            )


def turn_streams(name, tails, live):
    data = read(name)
    items = {r["case"]: r for r in data}
    assert len(items) == len(data) == (12 if live else 9)
    for key, row in items.items():
        validate_stream(row)
        if key.endswith("/live"):
            assert count(row) == 192 and row["finish"] == "length"
        else:
            assert row["hits"] == [True] * 3
            assert len(row["expected"]) == 3
            assert all(x.lower() in row["text"].lower() for x in row["expected"])
    for i, tail in enumerate(tails):
        scan, reply, seed = [items[f"turn/{i}/" + k] for k in ("scan", "reply", "seed")]
        assert not cached(seed) and not cached(scan)
        assert seed["usage"]["prompt_tokens"] == 4097
        assert scan["usage"]["prompt_tokens"] == 16385
        assert seed["expected"] == reply["expected"]
        assert scan["start"] < reply["start"] < scan["events"][0]
        assert cached(reply) == 4096
        assert reply["usage"]["prompt_tokens"] == 4097 + tail
        if live:
            other = items[f"turn/{i}/live"]
            assert other["events"][0] <= scan["start"] and reply["start"] < other["end"]
    return items


def turns():
    for profile, tails in (
        ("serial", (513, 0, 513)),
        ("mixed", (192, 0, 192)),
        ("split", (512, 257, 384)),
    ):
        files = {
            "before": f"turns-{profile}-before",
            "after": f"turns-{profile}-after",
            "default": f"turns-{profile}-default",
        }
        if profile == "mixed":
            files["opt"] = "turns-mixed-opt"
        if profile == "split":
            files = {tag: "split-" + tag for tag in files}
        else:
            files["repeat"] = "split-" + profile
        for mode, name in files.items():
            items = turn_streams(name, tails, profile != "serial")
            if mode == "before":
                before = items
            changed = set()
            for key, row in items.items():
                ref = before[key]
                assert row["usage"] == ref["usage"]
                assert row["finish"] == ref["finish"]
                assert row.get("expected") == ref.get("expected")
                if row["text"] != ref["text"]:
                    changed.add(key)
            expected_changes = (
                {"turn/0/live", "turn/1/live"}
                if profile != "serial" and mode not in ("before", "default")
                else set()
            )
            assert changed == expected_changes
            print(profile, mode, "different text", sorted(changed))
            if mode == "after":
                candidate = items
            if mode not in ("before", "after"):
                comparison = (
                    before if mode == "default" and profile != "serial" else candidate
                )
                assert all(
                    comparison[k]["text"] == row["text"] for k, row in items.items()
                )
            for part in ("reply", "scan", "live"):
                selection = [r for k, r in items.items() if k.endswith("/" + part)]
                if selection:
                    print(
                        profile,
                        mode,
                        part,
                        "same",
                        sum(r["text"] == before[r["case"]]["text"] for r in selection),
                        [round(ttft(r), 3) for r in selection],
                        metrics(selection),
                    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-edits", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    draft_widths()
    for series in ("lookup", "release"):
        generation(series)
    for series in ("lookup", "packed", "release"):
        print("verification series", series)
        blocks(series)
        for mode in ("matching", "override"):
            earlier(mode, args.check_edits, series)
    edits(args.check_edits)
    turns()
    fences(args.check_edits)
