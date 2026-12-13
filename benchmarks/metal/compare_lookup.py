"""Verify ordered, paired restarts for the upstream file workload.

Report all measured times even when a sampled answer misses the exact file.
Use --require-exact to make any such miss a verification failure.
"""

import argparse
import gzip
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lookup_suite import cases, check_work, digest, payload, require, sizes  # noqa: E402

FIELDS = frozenset(
    "model profile trial kind temperature ns prompt_sha256 answer_sha256 target_sha256 "
    "prompt tokens expected finish correct work".split()
)


def verify(rows, trials, tokenizer=None):
    require(trials > 0 and len(rows) == 8 * trials, "incomplete trials")
    model, profile = rows[0]["model"], rows[0]["profile"]
    require(isinstance(model, str) and model, "missing model name")
    for trial in range(1, trials + 1):
        for i, (kind, temp, text, target) in enumerate(cases(trial)):
            r = rows[8 * (trial - 1) + i]
            require(set(r) == FIELDS, "unexpected record fields")
            require(
                all(
                    type(r[k]) is int and r[k] > 0
                    for k in ("trial", "ns", "prompt", "tokens", "expected")
                )
                and type(r["temperature"]) is int,
                "invalid counts or timing",
            )
            require(
                (r["model"], r["profile"], r["trial"], r["kind"], r["temperature"])
                == (model, profile, trial, kind, temp),
                "unexpected request order or profile",
            )
            require(
                r["prompt_sha256"] == digest(text)
                and r["target_sha256"] == digest(target),
                "changed file",
            )
            require(
                re.fullmatch("[0-9a-f]{64}", r["answer_sha256"]),
                "invalid response digest",
            )
            require(r["finish"] in ("stop", "length"), "invalid finish")
            correct = (
                r["target_sha256"] == r["answer_sha256"]
                and r["tokens"] == r["expected"]
                and r["finish"] == "stop"
            )
            require(r["correct"] is correct, "inconsistent grade")
            check_work(r["work"], r["prompt"], r["tokens"], profile, temp)
            if tokenizer is not None:
                counts = sizes(tokenizer, payload(model, text, temp), target)
                require(counts == (r["prompt"], r["expected"]), "tokenization changed")
    if trials == 8:
        require(sum(r["expected"] for r in rows) == 38193, "wrong target length")
    return profile


def summarize(rows, trials):
    seconds = sum(r["ns"] for r in rows) / 1e9
    total = sum(r["tokens"] for r in rows)
    rates = []
    for i in range(1, trials + 1):
        part = [r for r in rows if r["trial"] == i]
        rates.append(sum(r["tokens"] for r in part) * 1e9 / sum(r["ns"] for r in part))
    return dict(
        profile=rows[0]["profile"],
        requests=len(rows),
        correct=sum(r["correct"] for r in rows),
        prompt=sum(r["prompt"] for r in rows),
        tokens=total,
        seconds=seconds,
        pooled_tps=total / seconds,
        rates=rates,
        median_tps=median(rates),
        work={key: sum(r["work"][key] for r in rows) for key in rows[0]["work"]},
    )


def compare(left, right, trials, tokenizer=None):
    for rows in (left, right):
        verify(rows, trials, tokenizer)
    for a, b in zip(left, right, strict=True):
        require(
            all(
                a[k] == b[k]
                for k in (
                    "model",
                    "prompt",
                    "expected",
                    "prompt_sha256",
                    "target_sha256",
                )
            ),
            "unpaired requests",
        )
    result = {}
    for name, temp in (("all", None), ("greedy", 0), ("sampled", 1)):
        a, b = [
            summarize(
                [r for r in rows if temp is None or r["temperature"] == temp], trials
            )
            for rows in (left, right)
        ]
        ratios = [x / y for x, y in zip(b["rates"], a["rates"], strict=True)]
        result[name] = dict(
            baseline=a,
            candidate=b,
            ratios=ratios,
            median_ratio=median(ratios),
            wins=sum(r > 1 for r in ratios),
        )
    return result


def load(paths):
    result = []
    for path in paths:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            result.extend(json.loads(line) for line in f)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument(
        "--tokenizer",
        help="optional local checkpoint for prompt and output length checks",
    )
    parser.add_argument("--require-exact", action="store_true")
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = load(args.before), load(args.after)
    result = compare(*rows, args.trials, tokenizer)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.require_exact and not all(r["correct"] for group in rows for r in group):
        raise SystemExit("one or more replies missed the expected file")


if __name__ == "__main__":
    main()
