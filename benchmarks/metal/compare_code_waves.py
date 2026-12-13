"""Check balanced code waves and compare latency, token rates and answer digests."""

import argparse
from itertools import combinations, pairwise
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from code_waves import CLIENTS, LIMIT, ORDERS, PROFILES, driver, prompts  # noqa: E402
from compare_restarts import ORIGINAL, fingerprint, load, require  # noqa: E402
from compare_sessions import digest, fingerprint as valid_hash  # noqa: E402
from suite import msg  # noqa: E402
from summarize import pct, sign_test  # noqa: E402

FIELDS = set(
    "input_sha256 text_sha256 reasoning_sha256 answer_chars reasoning_chars prompt cached tokens total finish start_us events_us elapsed_us answer_us".split()
)


def check(rows, tokenizer=None):
    """Validate one barrier release, using relative microseconds."""
    n = len(rows)
    require(n in CLIENTS, "unexpected concurrency")
    for i, (row, prompt) in enumerate(zip(rows, prompts(n), strict=True), 1):
        require(set(row) == FIELDS, "unexpected fields")
        size = 58 + len(str(i))
        if tokenizer is not None:
            ids = tokenizer.apply_chat_template(
                msg(prompt),
                add_generation_prompt=True,
                enable_thinking=None,
                reasoning_effort="off",
                return_dict=False,
            )
            require(len(ids) == size, "tokenizer changed")
        require(
            row["input_sha256"] == digest(prompt)
            and row["reasoning_sha256"] == digest("")
            and valid_hash(row["text_sha256"])
            and row["text_sha256"] != digest(""),
            "changed prompt or missing answer",
        )
        require(
            all(
                type(row[k]) is int
                for k in (
                    "tokens",
                    "total",
                    "cached",
                    "prompt",
                    "reasoning_chars",
                    "answer_chars",
                )
            ),
            "missing count",
        )
        require(
            row["tokens"] == LIMIT
            and row["finish"] == "length"
            and row["total"] == LIMIT + size
            and row["prompt"] == size
            and 0 <= row["cached"] < size
            and row["answer_chars"] > 0
            and row["reasoning_chars"] == 0,
            "inconsistent usage",
        )
        events = row["events_us"]
        times = [row["start_us"], *events, row["elapsed_us"]]
        require(
            len(events) >= 2
            and all(type(t) is int and t >= 0 for t in times)
            and times == sorted(times)
            and type(row["answer_us"]) is int
            and row["answer_us"] in events
            and events[-1] > events[0] > row["start_us"],
            "bad stream clocks",
        )
    require(
        max(r["start_us"] for r in rows) < min(r["elapsed_us"] for r in rows),
        "no overlap",
    )
    return rows


def run(entry, profile, engine, tokenizer=None):
    require(
        set(entry) == {"profile", "worker", "groups"}
        and entry["profile"] == profile
        and entry["worker"] == (ORIGINAL if profile == "original" else engine),
        "wrong build or profile",
    )
    seen = set()
    waves = entry["groups"]
    for n, rows in zip(CLIENTS, waves, strict=True):
        require(len(rows) == n, "wrong group size")
        check(rows, tokenizer)
        for r in rows:
            require(
                not r["cached"] or r["input_sha256"] in seen,
                "cache hit before first prompt",
            )
            seen.add(r["input_sha256"])
    return waves


def totals(waves):
    elapsed = sum(max(r["elapsed_us"] for r in wave) for wave in waves)
    count = sum(len(wave) for wave in waves)
    return count * LIMIT * 1e6 / elapsed


def stats(waves):
    rows = [r for wave in waves for r in wave]
    gaps = [max(b - a for a, b in pairwise(r["events_us"])) for r in rows]
    return dict(
        replies=len(rows),
        cached=sum(r["cached"] for r in rows),
        hits=sum(r["cached"] > 0 for r in rows),
        pooled=totals(waves),
        median_group=median(totals([w]) for w in waves),
        first_p95_ms=pct([r["events_us"][0] for r in rows], 0.95) / 1000,
        gap_p95_ms=pct(gaps, 0.95) / 1000,
        longest_ms=max(gaps) / 1000,
        decode=median(
            (LIMIT - 1) * 1e6 / (r["elapsed_us"] - r["events_us"][0]) for r in rows
        ),
        through_last_event=median(
            (LIMIT - 1) * 1e6 / (r["events_us"][-1] - r["events_us"][0]) for r in rows
        ),
    )


def agreements(pairs):
    """Compare only corresponding clients in the same size wave."""
    total = same = matched = identical = cold = cold_same = 0
    for left, right in pairs:
        for a, b in zip(left, right, strict=True):
            require(a["input_sha256"] == b["input_sha256"], "different client prompts")
            equal = a["text_sha256"] == b["text_sha256"]
            total += 1
            same += equal
            if a["cached"] == b["cached"]:
                matched += 1
                identical += equal
                if a["cached"] == 0:
                    cold += 1
                    cold_same += equal
    return dict(
        pairs=total,
        same=same,
        matched_cache=matched,
        same_with_matched_cache=identical,
        both_cold=cold,
        same_cold=cold_same,
    )


def compare(trials, engine, tokenizer=None, *, count=6):
    require(
        1 <= count <= 6 and valid_hash(engine) and engine != ORIGINAL, "wrong settings"
    )
    recordings = []
    sha = driver()
    for j, trial in zip(range(1, count + 1), trials, strict=True):
        require(
            set(trial) == {"driver", "trial", "runs"}
            and trial["driver"] == sha
            and trial["trial"] == j,
            "changed driver or trial",
        )
        rec = {}
        for mode, bundle in zip(ORDERS[j - 1], trial["runs"], strict=True):
            rec[mode] = run(bundle, mode, engine, tokenizer)
        recordings.append(rec)
    out = {}
    for n in (*CLIENTS, "all"):
        sets = {
            k: [
                [
                    wave
                    for size, wave in zip(CLIENTS, rec[k], strict=True)
                    if n in (size, "all")
                ]
                for rec in recordings
            ]
            for k in PROFILES
        }
        flatten = {k: [w for waves in sets[k] for w in waves] for k in PROFILES}
        ref = sets["original"]
        section = {}
        for k in PROFILES:
            item = stats(flatten[k])
            pairs = [(totals(a), totals(b)) for a, b in zip(ref, sets[k], strict=True)]
            ratios = [b / a for a, b in pairs]
            wins = sum(g > 1 for g in ratios)
            losses = sum(g < 1 for g in ratios)
            item.update(
                paired_gain=median(ratios),
                wins=wins,
                losses=losses,
                p=sign_test(wins, losses),
                rates=[b for _, b in pairs],
            )
            item.update(agreements(zip(flatten["original"], flatten[k], strict=True)))
            # Separate HTTP submissions can form different batches even on
            # the same build. Use each pair of distinct launches once.
            item["repeated"] = agreements(
                (a, b)
                for first, second in combinations(sets[k], 2)
                for a, b in zip(first, second, strict=True)
            )
            section[k] = item
        out[n] = section
    return out


def table(result):
    lines = [
        "| Clients | Original batch | Updated batch | Paired gain | Batch wins | Same code | Same cache count | Matching queue |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n, section in result.items():
        a, b, s = (section[k] for k in PROFILES)
        key = "pooled" if n == "all" else "median_group"
        lines.append(
            f"| {n} | {a[key]:.2f} | {b[key]:.2f} | {b['paired_gain']:.3f}× | "
            f"{b['wins']}/{len(b['rates'])} | {b['same']}/{b['replies']} | "
            f"{b['matched_cache']}/{b['replies']} | {s[key]:.2f} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--table", action="store_true")
    args = p.parse_args()
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    result = compare(load(args.paths), fingerprint(args.candidate), tok)
    print(
        table(result) if args.table else json.dumps(result, allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    main()
