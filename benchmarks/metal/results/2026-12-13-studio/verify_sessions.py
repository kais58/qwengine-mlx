"""Recompute both fixed-length and first-attempt Mac session statistics."""

import argparse
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import compare_sessions as bench  # noqa: E402
import replay_sessions as replay  # noqa: E402


def first_attempts(records, replacements):
    first = {name: list(runs) for name, runs in records.items()}
    replaced = set()
    for early in replacements:
        key = early["worker"], early["trial"]
        waves = early["waves"]
        if not (
            key not in replaced
            and key[0] in first
            and 1 <= key[1] <= 8
            and len(waves) == len(bench.WIDTHS)
            and any(r["finish"] == "stop" for w in waves for r in w["requests"])
        ):
            raise ValueError("unexpected repeated trial")
        replaced.add(key)
        lo = len(bench.WIDTHS) * (key[1] - 1)
        repeated = first[key[0]][lo : lo + len(bench.WIDTHS)]
        greedy = identical = 0
        changed = []
        stops = []
        for source, repeat in zip(waves, repeated, strict=True):
            for x, y in zip(source["requests"], repeat["requests"], strict=True):
                if x["input_sha256"] != y["input_sha256"]:
                    raise ValueError("changed input in repeat")
                if x["finish"] == "stop":
                    stops.append((source["wave"], x["tokens"]))
                if source["temperature"] == 0:
                    greedy += 1
                    same = all(
                        x[k] == y[k]
                        for k in ("text_sha256", "reasoning_sha256", "tokens", "finish")
                    )
                    identical += same
                    if not same or x["cached"] != y["cached"]:
                        changed.append(
                            (
                                source["wave"],
                                source["task"],
                                x["cached"],
                                y["cached"],
                                x["text_sha256"] == y["text_sha256"],
                                x["reasoning_sha256"] == y["reasoning_sha256"],
                            )
                        )
        print(
            key,
            "early wave and length",
            stops,
            "greedy matches on repeat",
            identical,
            "of",
            greedy,
            "changed (wave, task, original prefix, repeated prefix, same answer, same reasoning)",
            changed,
        )
        first[key[0]][lo : lo + len(bench.WIDTHS)] = waves
    return first


def report(records, *, first=False, tokenizer=None):
    for name, runs in records.items():
        source = bench.check(
            runs,
            8,
            672,
            aligned=name == "candidate",
            tokenizer=tokenizer,
            allow_sampled_stops=first,
        )
        if source != bench.driver_hash():
            raise ValueError("different client")
        original = records["original"]
        identities = Counter()
        for a, b in zip(original, runs, strict=True):
            if a["temperature"]:
                continue
            for x, y in zip(a["requests"], b["requests"], strict=True):
                eq = all(
                    x[k] == y[k]
                    for k in ("reasoning_sha256", "text_sha256", "tokens", "finish")
                )
                group = "cold" if not b["wave"] else ("hit" if y["cached"] else "miss")
                identities[
                    group,
                    eq,
                    x["text_sha256"] == y["text_sha256"],
                    x["reasoning_sha256"] == y["reasoning_sha256"],
                ] += 1
        totals = bench.summarize(runs)
        print(name, dict(identities), totals)
        if name != "candidate":
            result = bench.compare(
                runs,
                records["candidate"],
                8,
                672,
                aligned=True,
                allow_cache_change=True,
                allow_sampled_stops=first,
            )
            for k in ("all", "cold", "followup"):
                pair = result[k]
                a, b = pair["baseline"], pair["candidate"]
                print(
                    name,
                    k,
                    "pooled ratio",
                    round(b["aggregate_tps"] / a["aggregate_tps"], 6),
                    "median ratio",
                    round(pair["median_ratio"], 6),
                    "wins",
                    pair["wins"],
                    "sign test",
                    pair["sign_test_p"],
                    "different cache counts",
                    pair["cache_changes"],
                    "matched waves",
                    pair["matched_waves"],
                    "of",
                    pair["waves"],
                )


def table(records):
    lines = [
        "| Workload | Worker | Hits | Reused input | Elapsed s | Total tok/s | Decode tok/s | First event p95 s | Answer p95 s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for workload, cold in (("All", None), ("First read", True), ("Follow-up", False)):
        for name, waves in records.items():
            subset = [w for w in waves if cold is None or (w["wave"] == 0) == cold]
            x = bench.summarize(subset)
            worker = "Updated" if name == "candidate" else name.title()
            lines.append(
                f"| {workload} | {worker} | {x['hits']}/{x['requests']} | {x['reuse']:.2%} | "
                f"{x['seconds']:,.3f} | {x['aggregate_tps']:.2f} | {x['median_decode_tps']:.2f} | "
                f"{x['first_p95_s']:.3f} | {x['answer_p95_s']:.3f} |"
            )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def read(label):
        return bench.load([HERE / ("sessions-" + label + ".jsonl.gz")])

    records = {label: read(label) for label in ("original", "previous", "candidate")}
    print("Fixed output length")
    report(records, tokenizer=tokenizer)
    print(table(records))
    if (HERE / "SESSIONS.md").exists() and (HERE / "SESSIONS.md").read_text().count(
        table(records)
    ) != 1:
        raise ValueError("manuscript table differs from measurements")
    print("First attempt including natural stops")
    report(first_attempts(records, read("early")), first=True, tokenizer=tokenizer)
    print("Greedy release replay")
    replay.compare(
        records["original"],
        read("release"),
        # Published worker at 3498ace. SESSIONS.md also checks the source from Git.
        "cdbdb84d659cdbff7291c22bdb7d479b3d77f60e89a6d7c9bd5d53b44d1c0374",
    )


if __name__ == "__main__":
    main()
