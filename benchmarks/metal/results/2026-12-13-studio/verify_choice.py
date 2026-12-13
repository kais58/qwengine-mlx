"""Compare giving a verified cycle or a new input match first choice."""

import argparse
from pathlib import Path
from statistics import median

from verify import read
from verify_history import same, steps
from verify_lookup import validate_stream

from compare_speed import count, decode, metrics, wall
from edit_suite import digest
from series_suite import LIMIT, problems
from summarize import cached


def check(rows, reference, *, reverse=False, fast=False):
    cases = list(problems())
    if reverse:
        cases.reverse()
    assert len(rows) == len(cases) == len(reference) == 10
    for row, (key, text, target) in zip(rows, cases, strict=True):
        assert row["case"] == key and row["limit"] == LIMIT
        assert row.get("match_greedy") is (False if fast else None)
        validate_stream(row)
        assert cached(row) == 0 and row["input_sha256"] == digest(text)
        assert row["correct"] and row["actual_sha256"] == row[
            "expected_sha256"
        ] == digest(target)
        assert row["text"] == target and row["finish"] == "stop"
        assert same(row, reference[key])


def compare_choice(text_ids, start, zero, keep):
    from qwengine_mlx.history import continuation

    guess = continuation(text_ids[max(0, start - 512) : start], zero, 127)
    length = 0
    for a, b in zip(text_ids[start:], guess):
        if a != b:
            break
        length += 1
    return keep - 1, length


def trace(label, reference, tokenizer=None):
    # Count instances where a whole accepted period is immediately followed by a new prompt match.
    rows = read(label + "-probe")
    check(rows, reference)
    steps(rows, label, 128)
    counts = []
    stream = iter(read(label + "-steps"))
    alternate = []
    for row in rows:
        if tokenizer:
            from qwengine_mlx.history import digit_base

            ids = tokenizer.encode(row["text"], add_special_tokens=False)
            assert len(ids) + 1 == count(row)
            zero = digit_base(tokenizer)
            assert zero is not None
        total = 0
        full = False
        resumed = prompt = 0
        while total < count(row):
            cur = next(stream)
            if full:
                if cur["source"] == "prompt":
                    prompt += 1
                    if tokenizer:
                        alternate.append(compare_choice(ids, total, zero, cur["kept"]))
                if cur["source"] == "period":
                    resumed += 1
            full = cur["source"] == "period" and cur["width"] == cur["kept"]
            total += cur["kept"]
        counts.append((row["case"], resumed, prompt))
    print(
        label,
        "following complete cycles",
        sum(c for _, c, _ in counts),
        "more cycles,",
        sum(c for _, _, c in counts),
        "prompt matches",
    )
    conflicts = [(key, n) for key, _, n in counts if n]
    print(conflicts)
    assert conflicts == (
        [("series/seats/1", 21), ("series/seats/401", 51)]
        if label == "choice-old"
        else []
    )
    if tokenizer and conflicts:
        assert len(alternate) == sum(n for _, n in conflicts)
        assert all(y > x for x, y in alternate)
        # These are sums over possibly overlapping proposed continuations.
        print(
            "prompt and alternative matched lengths",
            sum(x for x, y in alternate),
            sum(y for x, y in alternate),
        )
        print(
            label,
            len(alternate),
            "alternative guesses",
            sum(y > x for x, y in alternate),
            "longer matches at the same positions",
        )


def main(checkpoint=None):
    tokenizer = None
    if checkpoint:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ref = {r["case"]: r for r in read("series-base")}
    for version in ("old", "new"):
        trace("choice-" + version, ref, tokenizer)
    for mode in ("matching", "fast"):
        data = {}
        for version in ("old", "new"):
            all_rows = []
            for rep in ("a", "b"):
                rows = read(f"choice-{version}-{mode}-{rep}")
                check(rows, ref, reverse=rep == "b", fast=mode == "fast")
                all_rows += rows
            data[version] = all_rows
        for group in ("all", "series/seats/", "other"):

            def select(rows):
                return [
                    r
                    for r in rows
                    if group == "all"
                    or r["case"].startswith("series/seats/") == (group != "other")
                ]

            previous, latest = map(select, data.values())
            a, b = map(metrics, (previous, latest))
            before = [ref[r["case"]] for r in latest]
            original = metrics(before)
            paired = [
                decode(y) / decode(x) for x, y in zip(previous, latest, strict=True)
            ]
            if group == "all":
                for version, rows in data.items():
                    gain = [decode(r) / decode(ref[r["case"]]) for r in rows]
                    wall_gain = [wall(ref[r["case"]]) / wall(r) for r in rows]
                    print(
                        mode,
                        version,
                        "smallest gain",
                        min(gain),
                        "at 10x",
                        sum(x >= 10 for x in gain),
                        "wall at 10x",
                        sum(x >= 10 for x in wall_gain),
                        "median total s",
                        median(map(wall, rows)),
                        "largest gap s",
                        metrics(rows)["largest_stream_gap_s"],
                    )
            print(
                mode,
                group,
                len(latest),
                "requests",
                "old/new median",
                *(round(m["median_decode_tps"], 3) for m in (a, b)),
                "pooled",
                *(round(m["pooled_decode_tps"], 3) for m in (a, b)),
                "total seconds",
                *(round(sum(map(wall, x)), 3) for x in (previous, latest)),
                "median paired",
                round(median(paired), 4),
                "wins",
                sum(v > 1 for v in paired),
                "decode/original",
                round(b["median_decode_tps"] / original["median_decode_tps"], 4),
                "wall/original",
                round(original["median_seconds"] / b["median_seconds"], 4),
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-edits", type=Path)
    main(parser.parse_args().check_edits)
