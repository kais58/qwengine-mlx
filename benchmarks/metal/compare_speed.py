"""Audit and compare single-client greedy runs, accepting JSONL or JSONL.gz."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from summarize import cached, ttft


def group(name):
    if name.startswith("source/"):
        return "source_repeats" if "/repeat" in name else "source"
    if name.startswith("edits/"):
        return "generated"
    if name.startswith("revision/"):
        return "revision"
    if name.startswith("decode/context/"):
        return "context"
    if name.startswith("decode/") and not name.endswith("warmup"):
        return "open"
    return None


def read(paths, *, require_checked=False):
    result = {}
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                key = r["case"]
                if not group(key):
                    continue
                if key in result:
                    raise ValueError(f"duplicate {key}")
                if require_checked and r.get("stream_checked") is not True:
                    raise ValueError(f"missing stream validation for {key}")
                if r.get("status") != 200 or r.get("error") or len(r["events"]) < 2:
                    raise ValueError(f"incomplete request {key}")
                times = [r["start"], *r["events"], r["end"]]
                if (
                    not all(map(math.isfinite, times))
                    or sorted(times) != times
                    or r["end"] <= r["events"][0]
                ):
                    raise ValueError(f"invalid clock {key}")
                u = r["usage"]
                if (
                    u["total_tokens"] != u["prompt_tokens"] + count(r)
                    or not 0 <= cached(r) < u["prompt_tokens"]
                    or not 1 < count(r) <= r["limit"]
                    or r.get("temperature", 0) != 0
                ):
                    raise ValueError(f"invalid token accounting or sampling {key}")
                if group(key) in {"open", "context"}:
                    fixed = 384 if group(key) == "open" else 128
                    if count(r) != fixed or r["finish"] != "length":
                        raise ValueError(f"unexpected token count {key}")
                    if group(key) == "context" and r["hits"] != [True] * 3:
                        raise ValueError(f"retrieval failure {key}")
                else:
                    if group(key) in ("source", "generated") and cached(r):
                        raise ValueError(f"unexpected warm edit {key}")
                    digest = hashlib.sha256(r["text"].strip().encode()).hexdigest()
                    if (
                        digest != r["expected_sha256"]
                        or digest != r["actual_sha256"]
                        or not r["correct"]
                        or r["finish"] != "stop"
                    ):
                        raise ValueError(f"incorrect file {key}")
                result[key] = r
    return result


def check_edits(rows, checkpoint):
    """Rebuild both sides of each edit and re-tokenize with the target."""
    from transformers import AutoTokenizer

    from edit_suite import edit_case, revision_cases, source_cases

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    repository = Path(__file__).resolve().parents[2]
    sources = {
        case: (messages, expected)
        for extra in (False, True)
        for case, messages, expected in source_cases(repository, extra)
    }
    revisions = {
        case: (messages, expected)
        for case, messages, expected in revision_cases(repository)
    }
    for key, r in rows.items():
        parts = key.split("/")
        if parts[0] == "source":
            messages, expected = sources[parts[1]]
        elif parts[0] == "revision":
            messages, expected = revisions["/".join(parts[1:])]
        elif parts[0] == "edits":
            messages, expected = edit_case(int(parts[2]), 93 + int(parts[3]), parts[1])
        else:
            continue
        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=None,
            reasoning_effort="off",
            return_dict=False,
        )
        tokens = tokenizer.encode(r["text"], add_special_tokens=False)
        if (
            r["text"] != expected
            or len(prompt) != r["usage"]["prompt_tokens"]
            or len(tokens) + 1 != count(r)
            or r["reasoning_chars"] != 0
            or (
                "initial_chars" in r
                and len(tokenizer.decode(tokens[:1])) != r["initial_chars"]
            )
        ):
            raise ValueError(f"edit or tokenizer discrepancy {key}")


def count(r):
    return r["usage"]["completion_tokens"]


def wall(r):
    return r["end"] - r["start"]


def decode(r):
    # Include the final chunk, stop event, usage, and HTTP stream terminator.
    return (count(r) - 1) / (r["end"] - r["events"][0])


def metrics(rows):
    return dict(
        tokens=sum(map(count, rows)),
        median_decode_tps=median(map(decode, rows)),
        pooled_decode_tps=sum(count(r) - 1 for r in rows)
        / sum(r["end"] - r["events"][0] for r in rows),
        median_seconds=median(map(wall, rows)),
        pooled_request_tps=sum(map(count, rows)) / sum(map(wall, rows)),
        median_first_s=median(map(ttft, rows)),
        cached_prompt_tokens=sum(map(cached, rows)),
        largest_stream_gap_s=max(
            b - a for r in rows for a, b in zip(r["events"], r["events"][1:])
        ),
    )


def report(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError(f"unpaired workload {sorted(set(before) ^ set(after))}")
    by_group = {}

    def add(label, k):
        by_group.setdefault(label, []).append(k)

    changed = []
    for k, r in before.items():
        q = after[k]
        if (
            r["limit"],
            r["effort"],
            r["usage"]["prompt_tokens"],
            count(r),
            r["finish"],
        ) != (
            q["limit"],
            q["effort"],
            q["usage"]["prompt_tokens"],
            count(q),
            q["finish"],
        ):
            raise ValueError(f"work changed {k}")
        if r.get("expected_sha256") != q.get("expected_sha256"):
            raise ValueError(f"different expected file {k}")
        if (r["text"], r.get("reasoning_sha256")) != (
            q["text"],
            q.get("reasoning_sha256"),
        ):
            changed.append(k)
        label = group(k)
        add(label, k)
        if label in ("source", "generated", "source_repeats", "revision"):
            if r["text"] != q["text"]:
                raise ValueError(f"editing output differs {k}")
            if label in ("source", "generated"):
                add("cold_edits", k)
            if label == "revision":
                add(
                    "revision_setup"
                    if int(k.split("/")[-1]) < 2
                    else "revision_followup",
                    k,
                )
        if label == "open":
            add("/".join(k.split("/")[:3]), k)
        if label == "generated":
            add("rows/" + k.split("/")[2], k)
        if label == "context" or label == "source":
            add(k, k)
    results = {}
    for label, names in sorted(by_group.items()):
        a, b = [metrics([rows[k] for k in names]) for rows in (before, after)]
        speed = [decode(after[k]) / decode(before[k]) for k in names]
        results[label] = dict(
            requests=len(names),
            identical=sum(k not in changed for k in names),
            before=a,
            after=b,
            decode_speedup=b["median_decode_tps"] / a["median_decode_tps"],
            request_speedup=a["median_seconds"] / b["median_seconds"],
            worst_decode_speedup=min(speed),
            decode_at_least_10x=sum(x >= 10 for x in speed),
        )
    return {"groups": results, "changed": sorted(changed)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", nargs="+", type=Path, required=True)
    p.add_argument("--after", nargs="+", type=Path, required=True)
    p.add_argument("--check-edits", type=Path, metavar="CHECKPOINT")
    p.add_argument(
        "--require-checked",
        action="store_true",
        help="reject runs from clients without stream identity checks",
    )
    args = p.parse_args()
    before, after = [
        read(paths, require_checked=args.require_checked)
        for paths in (args.before, args.after)
    ]
    if args.check_edits:
        check_edits(before, args.check_edits)
        check_edits(after, args.check_edits)
    print(json.dumps(report(before, after), indent=2))
