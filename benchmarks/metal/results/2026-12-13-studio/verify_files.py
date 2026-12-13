"""Check the file predictor and restarted server results on the M4 Max."""

import argparse
from collections import Counter
import json
from pathlib import Path

from verify import HERE, read
from check_file_guesses import files, replay
from compare_lookup import compare, verify
from lookup_suite import files as inputs
import order_files

ROOT = HERE.parents[3]


def guesses(tokenizer):
    data = json.loads((HERE / "file-guesses.json").read_bytes())
    lengths = dict(cold=18, upstream=64, followup=12, renames=6, changes=8)
    assert list(data) == ["previous", "tagged", "probe", "line", "final"]
    for label, rows in data.items():
        assert len(rows) == 10
        assert {(r["group"], r["width"]) for r in rows} == {
            (group, width) for group in lengths for width in (128, 768)
        }
        for row in rows:
            assert set(row) <= {
                "group",
                "width",
                "files",
                "remaining",
                "proposed",
                "matched",
                "blocks",
                "bonus_or_correction",
                "single",
                "miss",
                "overrun",
            }
            assert all(
                type(n) is int and n >= 0 for k, n in row.items() if k != "group"
            )
            r = Counter(row)
            assert 0 < r["blocks"] <= r["proposed"] <= r["blocks"] * (r["width"] - 1)
            assert r["miss"] <= r["bonus_or_correction"] <= r["blocks"]
            assert r["files"] == lengths[r["group"]]
            assert (
                r["matched"] + r["bonus_or_correction"] + r["single"] == r["remaining"]
            )
            assert r["proposed"] >= r["matched"] + r["overrun"] + r["miss"]
            if label == "final" and r["group"] != "changes":
                assert r["proposed"] == r["matched"] and not r["single"]
            if r["width"] == 768 and r["group"] in ("upstream", "cold"):
                print(
                    label,
                    r["group"],
                    "blocks",
                    r["blocks"],
                    "single",
                    r["single"],
                    "interior misses",
                    r["miss"],
                    "waste",
                    r["proposed"] - r["matched"],
                )
        for width in (128, 768):
            total = Counter()
            for r in rows:
                if r["width"] == width and r["group"] != "changes":
                    total.update({k: v for k, v in r.items() if k != "group"})
            assert total["files"] == 100 and total["remaining"] == 113904
            print(
                label,
                width,
                "simple edits",
                {
                    k: total[k]
                    for k in (
                        "blocks",
                        "single",
                        "miss",
                        "overrun",
                        "matched",
                        "proposed",
                        "bonus_or_correction",
                    )
                },
            )
    if tokenizer is not None:
        from qwengine_mlx.speculative import Lookup

        totals = {}
        for name, messages, target in files(ROOT):
            prompt = tokenizer.apply_chat_template(
                messages,
                enable_thinking=None,
                reasoning_effort="off",
                add_generation_prompt=True,
                return_dict=False,
            )
            answer = tokenizer.encode(target, add_special_tokens=False)
            for width in (128, 768):
                stats = replay(Lookup(prompt, width, tokenizer), prompt, answer)
                totals.setdefault((name, width), Counter()).update(stats)
        assert [dict(group=k, width=w, **c) for (k, w), c in totals.items()] == data[
            "final"
        ]
        print("Reproduced final forecasts against all 108 edit targets per width")


def workers(tokenizer):
    records = {}
    for label in ("original", "previous", "matching", "fast"):
        rows = read("files-" + label)
        assert verify(rows, 8, tokenizer) == ("fast" if label == "previous" else label)
        assert sum(r["prompt"] for r in rows) == 43383
        assert all(r["model"] == "qwen4" for r in rows)
        records[label] = rows
        for t in (0, 1):
            group = [r for r in rows if r["temperature"] == t]
            counts = Counter(r["kind"] for r in group if r["correct"])
            print(label, t, "correct", dict(counts))
            original = [r for r in records["original"] if r["temperature"] == t]
            equal = sum(
                all(x[k] == y[k] for k in ("answer_sha256", "tokens", "finish"))
                for x, y in zip(group, original, strict=True)
            )
            if t == 0:
                assert equal == 32
            print(label, t, "equal to original", equal)
        print(
            label,
            "misses",
            [
                (r["trial"], r["kind"], r["temperature"])
                for r in rows
                if not r["correct"]
            ],
        )
    for a, b in (("original", "matching"), ("original", "fast"), ("previous", "fast")):
        result = compare(records[a], records[b], 8)
        for name, r in result.items():
            lft, rgt = r["baseline"], r["candidate"]
            print(
                a,
                b,
                name,
                "median tok/s",
                round(lft["median_tps"], 2),
                round(rgt["median_tps"], 2),
                "paired ratio",
                round(r["median_ratio"], 4),
                "wins",
                r["wins"],
                "steps",
                lft["work"]["steps"],
                rgt["work"]["steps"],
                "correct",
                lft["correct"],
                rgt["correct"],
            )


def order(tokenizer):
    groups = order_files.check(read("order-files"), reference=HERE, tokenizer=tokenizer)
    for mode in ("matching", "fast"):
        previous = groups[mode, False]
        current = groups[mode, True]
        timed = {
            (r["trial"], r["kind"]): r
            for r in read("files-" + mode)
            if r["temperature"] == 0
        }
        for key, (ok, before) in previous.items():
            success, after = current[key]
            assert success and before["answer"] == timed[key]["answer_sha256"]
            assert before["prompt"] == after["prompt"]
            assert before["tokens"] == after["tokens"] == before["expected"]
            if not ok:
                trial, kind = key
                source = next(s for k, _, s, _ in inputs(trial) if k == kind)
                assert source.count("locale_") == 22
                assert before["miss"] == source.replace("locale_", "primary_")
        unchanged = {k for k, (ok, _) in previous.items() if ok}
        assert len(unchanged) == 25
        for first, group in ((False, previous), (True, current)):
            assert sum(r["prompt"] for _, r in group.values()) == 21698
            assert sum(r["tokens"] for _, r in group.values()) == 19096
            ns = sum(r["ns"] for _, r in group.values())
            kept = sum(group[k][1]["ns"] for k in unchanged)
            print(
                mode,
                "file first",
                first,
                "pooled tok/s",
                round(19096e9 / ns, 2),
                "time on 25 previously correct",
                round(kept / 1e9, 3),
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    guesses(tokenizer)
    workers(tokenizer)
    order(tokenizer)
