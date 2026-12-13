"""Rebuild every comparison on the twelve held-out sequence tasks."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from verify import read
from verify_history import same as same_answer
from verify_lookup import validate_stream

from compare_speed import count, decode, metrics, wall
from edit_suite import digest
from series_suite import LIMIT, fresh_problems
from suite import msg
from summarize import cached

PROFILES = ("original", "matching", "fast", "prior-matching", "prior-fast")


def validate(profile, tokenizer):
    rows = read("fresh-" + profile)
    cases = list(fresh_problems(1)) + list(reversed(list(fresh_problems(2))))
    assert len(cases) == len(rows) == 12
    exact = {}
    for (name, text, target), row in zip(cases, rows, strict=True):
        validate_stream(row)
        assert row["case"] == name and name not in exact
        assert not cached(row) and row["limit"] == LIMIT
        assert row.get("match_greedy") is (False if profile.endswith("fast") else None)
        assert row["input_sha256"] == digest(text)
        assert row["expected_sha256"] == digest(target)
        assert row["actual_sha256"] == digest(row["text"].strip())
        assert row["correct"] is (row["text"].strip() == target)
        exact[name] = row["text"] == target and row["finish"] == "stop"
        if tokenizer is not None:
            prompt = tokenizer.apply_chat_template(
                msg(text),
                add_generation_prompt=True,
                enable_thinking=None,
                reasoning_effort="off",
                return_dict=False,
            )
            n = len(tokenizer.encode(target, add_special_tokens=False)) + 1
            assert n < LIMIT and len(prompt) == row["usage"]["prompt_tokens"]
            if exact[name]:
                assert count(row) == n
    return rows, exact


def compare(checkpoint):
    tokenizer = None
    if checkpoint:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    inputs = {profile: validate(profile, tokenizer) for profile in PROFILES}
    control, _ = inputs["original"]
    # Exclude mistakes symmetrically when comparing the same correct work.
    common = {
        row["case"]
        for i, row in enumerate(control)
        if all(
            exact[row["case"]] and same_answer(row, rows[i])
            for rows, exact in inputs.values()
        )
    }
    print("correct with identical output across all five", len(common))
    print("other cases", [r["case"] for r in control if r["case"] not in common])
    for profile, (rows, exact) in inputs.items():
        groups = defaultdict(list)
        for a, b in zip(control, rows, strict=True):
            key = b["case"]
            assert a["case"] == key
            assert a["usage"]["prompt_tokens"] == b["usage"]["prompt_tokens"]
            same = same_answer(a, b)
            pair = (a, b, same, exact[key])
            groups["all"].append(pair)
            groups[key.split("/")[0]].append(pair)
            if key in common:
                groups["common"].append(pair)
            print(
                profile,
                key,
                b["usage"]["prompt_tokens"],
                count(b),
                same,
                exact[key],
                round(decode(b), 2),
                round(wall(b), 3),
                round(decode(b) / decode(a), 3),
                round(wall(a) / wall(b), 3),
            )
        for name, pairs in groups.items():
            a, b, same, ok = zip(*pairs, strict=True)
            before, after = map(metrics, (a, b))
            ratios = [decode(new) / decode(old) for old, new in zip(a, b, strict=True)]
            print(
                profile,
                name,
                len(pairs),
                sum(same),
                "identical",
                sum(ok),
                "exact",
                after,
                "decode",
                after["median_decode_tps"] / before["median_decode_tps"],
                "wall",
                before["median_seconds"] / after["median_seconds"],
                "worst decode and wall",
                min(ratios),
                min(wall(x) / wall(y) for x, y in zip(a, b, strict=True)),
                "median paired",
                median(ratios),
                "identical and correct at 10x",
                sum(
                    m and c and gain >= 10
                    for m, c, gain in zip(same, ok, ratios, strict=True)
                ),
                "also 10x on whole request",
                sum(
                    m and c and gain >= 10 and wall(src) / wall(dst) >= 10
                    for m, c, gain, src, dst in zip(same, ok, ratios, a, b, strict=True)
                ),
            )

    for mode in ("matching", "fast"):
        previous, current = (inputs[k][0] for k in ("prior-" + mode, mode))
        print(
            mode,
            "total seconds",
            sum(map(wall, previous)),
            sum(map(wall, current)),
            "wins",
            sum(decode(y) > decode(x) for x, y in zip(previous, current, strict=True)),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-edits", type=Path)
    compare(parser.parse_args().check_edits)
