"""Move the same instruction below a synthetic file with prompt caching off.

Each of 32 greedy requests runs in both orders and decoder settings on one
matching worker. Keep the mismatching synthetic replies to audit exact grades.
"""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_lookup import load, verify  # noqa: E402
from lookup_suite import cases, payload, post, digest, require, sizes  # noqa: E402
from restart_suite import fingerprint, worker  # noqa: E402

VARIANTS = (("matching", False), ("matching", True), ("fast", False), ("fast", True))


def requests():
    for trial in range(1, 9):
        for kind, temp, prompt, target in islice(cases(trial), 4):
            require(temp == 0, "expected greedy request")
            instruction, source = prompt.split("\n", 1)
            require(
                source.startswith("<source>\n") and source.endswith("\n</source>"),
                "file tags",
            )
            # Every variant occurs twice in every slot for each file type.
            for offset in (0, 1, 3, 2):
                profile, first = VARIANTS[(trial - 1 + offset) % 4]
                text = source + "\n" + instruction if first else prompt
                body = payload("qwen4", text, 0)
                if profile == "fast":
                    body["match_greedy"] = False
                yield trial, kind, profile, first, body, target


def label(trial, kind, profile, first, body, target):
    return dict(
        trial=trial,
        kind=kind,
        profile=profile,
        file_first=first,
        request=digest(json.dumps(body, sort_keys=True)),
        target=digest(target),
    )


def measure(args, tokenizer):
    os.environ.pop("OPENAI_API_KEY", None)
    with worker(args, "matching") as (url, engine), args.output.open("x") as output:
        for item in requests():
            trial, kind, profile, first, body, target = item
            prompt, expected = sizes(tokenizer, body, target)
            start = perf_counter_ns()
            response = post(url.removesuffix("/v1"), body)
            elapsed = perf_counter_ns() - start
            (choice,) = response["choices"]
            usage = response["usage"]
            msg = choice["message"]
            text = msg["content"]
            tokens = usage["completion_tokens"]
            require(
                response["model"] == "qwen4"
                and isinstance(text, str)
                and not any(
                    msg.get(k) for k in ("tool_calls", "reasoning", "reasoning_content")
                )
                and usage["prompt_tokens"] == prompt
                and usage["total_tokens"] == prompt + tokens,
                "unexpected response",
            )
            row = label(*item)
            row.update(
                worker=engine,
                prompt=prompt,
                expected=expected,
                tokens=tokens,
                cached=usage["prompt_tokens_details"]["cached_tokens"],
                finish=choice["finish_reason"],
                answer=digest(text),
                ns=elapsed,
            )
            if text != target:
                row["miss"] = text
            print(json.dumps(row), file=output, flush=True)
            if kind == "csv" and (profile, first) == VARIANTS[(trial + 1) % 4]:
                print("completed trial", trial, flush=True)


def check(rows, candidate=None, reference=None, tokenizer=None):
    require(len(rows) == 128, "need 32 files in four settings")
    engine = fingerprint(candidate) if candidate else rows[0]["worker"]
    originals = {}
    if reference:
        for profile in ("matching", "fast"):
            entries = load([reference / ("files-" + profile + ".jsonl.gz")])
            require(verify(entries, 8, tokenizer) == profile, "wrong reference")
            for entry in entries:
                if entry["temperature"] == 0:
                    originals[entry["trial"], entry["kind"], profile] = entry

    results = {key: {} for key in VARIANTS}
    repeated = 0
    for row, item in zip(rows, requests(), strict=True):
        trial, kind, profile, first, body, target = item
        require(all(row[k] == v for k, v in label(*item).items()), "input or order")
        require(
            row["worker"] == engine
            and row["cached"] == 0
            and all(
                type(row[k]) is int and row[k] > 0
                for k in ("ns", "prompt", "tokens", "expected")
            )
            and row["tokens"] <= body["max_tokens"]
            and row["finish"] in ("stop", "length")
            and (row["finish"] == "stop" or row["tokens"] == body["max_tokens"]),
            "worker, cache or counts",
        )
        if tokenizer:
            require(
                sizes(tokenizer, body, target) == (row["prompt"], row["expected"]),
                "tokenization",
            )
        text = row.get("miss", target)
        require(
            isinstance(text, str)
            and digest(text) == row["answer"]
            and (text == target) == ("miss" not in row),
            "response digest",
        )
        if originals and not first:
            r = originals[trial, kind, profile]
            require(
                (row["prompt"], row["expected"]) == (r["prompt"], r["expected"]),
                "different input size",
            )
            repeated += int(
                (row["answer"], row["tokens"], row["finish"])
                == (r["answer_sha256"], r["tokens"], r["finish"])
            )
        correct = (
            text == target
            and row["tokens"] == row["expected"]
            and row["finish"] == "stop"
        )
        results[profile, first][trial, kind] = (correct, row)
    if originals:
        print("Repeated timed outputs", repeated, "of", len(originals))
    for (profile, first), group in results.items():
        before = results[profile, False]
        require(len(group) == 32, "incomplete set")
        corrected = [k for k, (ok, _) in group.items() if ok and not before[k][0]]
        lost = [k for k, (ok, _) in group.items() if not ok and before[k][0]]
        grades = {
            name: sum(ok for (_, kind), (ok, _) in group.items() if kind == name)
            for name in ("sql", "one", "many", "csv")
        }
        seconds = sum(r["ns"] for _, r in group.values()) / 1e9
        print(
            profile,
            "file first" if first else "instruction first",
            sum(grades.values()),
            "of 32",
            grades,
            "seconds",
            round(seconds, 3),
            "fixed",
            corrected,
            "lost",
            lost,
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--reference", type=Path, help="directory with the timed comparison")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--measure", action="store_true")
    args = p.parse_args()
    if args.measure:
        if (
            not (args.candidate and args.checkpoint and args.draft)
            or args.output.exists()
            or args.output.suffix == ".gz"
        ):
            p.error("measurement needs a model, draft, candidate and unused JSONL file")
    tokenizer = None
    if args.checkpoint:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.checkpoint, local_files_only=True
        )
    if args.measure:
        measure(args, tokenizer)
    check(load([args.output]), args.candidate, args.reference, tokenizer)


if __name__ == "__main__":
    main()
