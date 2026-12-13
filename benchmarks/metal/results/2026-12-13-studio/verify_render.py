"""Audit the prompt rendering measurements with the Python standard library."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
ENGINES = {
    "previous": "6de308760c5be477110770303b72519558203406a2cb82e2c867bad2bb265edd",
    "candidate": "e482b983e0a1f7da3a62db897a070b9cc2be0d53ea13763042afd2bebaa8b5ef",
}
COUNTS = dict(
    short=25,
    edit=1626,
    medium=4595,
    archive=20950,
    ledger=123948,
    unicode=2826,
    system=2835,
    history=2846,
    tools=2948,
    result=2853,
    custom=2847,
)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value)


def check(rows, expected=None):
    require(
        len(rows) == 12 and rows[-1] == {"matching_routed_requests": 44},
        "missing queue checks",
    )
    fields = set(
        "case tokens state checkpoints input_ids_sha256 checked_probes suffix_lengths original_ns reuse_ns".split()
    )
    for i, (name, n) in enumerate(COUNTS.items()):
        row = rows[i]
        require(set(row) == fields and row["case"] == name and row["tokens"] == n, name)
        reasoning = name in ("archive", "unicode", "history", "result")
        require(row["state"] == ("reasoning" if reasoning else "normal"), name)
        checkpoints = ([[23, "SYSTEM"]] if name == "system" else []) + [[n - 1, "USER"]]
        require(
            row["checkpoints"] == checkpoints and sha(row["input_ids_sha256"]), name
        )
        require(
            row["checked_probes"]
            == {"tools": 0, "custom": 0, "result": 2, "system": 2}.get(name, 1),
            name,
        )
        suffix = (
            []
            if name in ("tools", "custom", "short")
            else [15, 28]
            if name == "result"
            else [15]
        )
        require(row["suffix_lengths"] == suffix, name)
        if expected:
            require(
                all(row[k] == expected[i][k] for k in fields if not k.endswith("_ns")),
                name,
            )
        a, b = row["original_ns"], row["reuse_ns"]
        require(
            len(a) == len(b) == 12 and all(type(t) is int and t > 0 for t in a + b),
            name,
        )
        print(
            f"{name:9s} {n:6d} tokens   {median(a) / 1e6:8.3f} -> {median(b) / 1e6:8.3f} ms   {median(a) / median(b):.3f}x   {sum(t > u for t, u in zip(a, b))}/12"
        )


def http(rows):
    fields = set(
        "case trial version engine repeat effort prompt_sha256 answer_sha256 reasoning_sha256 tokens finish prompt cached first_us total_us".split()
    )
    groups = defaultdict(list)
    results = {}
    at = 0
    for trial in range(1, 5):
        order = ("previous", "candidate")
        if trial % 2 == 0:
            order = order[::-1]
        names = ["short", "edit", "archive"]
        if trial in (1, 4):
            names.append("ledger")
        for version in order:
            for name in names:
                for i in range(13):
                    r = rows[at]
                    at += 1
                    require(
                        set(r) == fields
                        and (r["trial"], r["version"], r["case"], r["repeat"])
                        == (trial, version, name, i),
                        at,
                    )
                    require(
                        r["engine"] == ENGINES[version]
                        and r["effort"] == ("low" if name == "archive" else "off"),
                        at,
                    )
                    require(all(sha(r[k]) for k in fields if k.endswith("_sha256")), at)
                    require(
                        all(
                            type(r[k]) is int
                            for k in (
                                "prompt",
                                "tokens",
                                "cached",
                                "first_us",
                                "total_us",
                                "trial",
                                "repeat",
                            )
                        ),
                        at,
                    )
                    require(
                        r["prompt"] == COUNTS[name]
                        and r["cached"] == (COUNTS[name] - 1 if i else 0),
                        f"cache {at}",
                    )
                    require(
                        0 < r["first_us"] <= r["total_us"]
                        and r["tokens"] == 8
                        and r["finish"] == "length",
                        at,
                    )
                    result = tuple(
                        r[k]
                        for k in (
                            "prompt_sha256",
                            "answer_sha256",
                            "reasoning_sha256",
                            "tokens",
                            "finish",
                        )
                    )
                    require(results.setdefault(name, result) == result, f"reply {at}")
                    if i:
                        groups[name, trial, version].append(r)
    require(at == len(rows) == 364, "extra or missing trials")
    for name in results:
        for field in ("first_us", "total_us"):
            cold = [
                median(
                    r[field] / 1000
                    for r in rows
                    if (r["case"], r["version"], r["repeat"]) == (name, version, 0)
                )
                for version in ENGINES
            ]
            print(f"{name:9s} {field:9s} cold   {cold[0]:8.3f} -> {cold[1]:8.3f} ms")
            a, b = [
                [
                    [r[field] / 1000 for r in g]
                    for (n, _, v), g in groups.items()
                    if n == name and v == version
                ]
                for version in ENGINES
            ]
            before, after = [
                median(t for pair in runs for t in pair) for runs in (a, b)
            ]
            print(
                f"{name:9s} {field:9s} warm   {before:8.3f} -> {after:8.3f} ms   {before / after:.3f}x   {sum(median(x) > median(y) for x, y in zip(a, b))}/{len(a)} pairs"
            )
            print(
                "   paired medians in ms",
                [(round(median(x), 3), round(median(y), 3)) for x, y in zip(a, b)],
            )


def read(name):
    with gzip.open(ROOT / name, "rt") as f:
        return list(map(json.loads, f))


def check_inputs(checkpoint, rows):
    import hashlib
    import sys

    sys.path.insert(0, str(ROOT.parents[1]))
    from check_render import GenerationParams, cases, load_tokenizer, rendering

    tokenizer = load_tokenizer(checkpoint)
    for case, row in zip(cases(tokenizer), rows[:-1], strict=True):
        name, messages, effort, options = case
        tools = options.get("tools")
        request = rendering.from_messages(
            tokenizer,
            messages,
            params=GenerationParams(temperature=0.0, match_greedy=True),
            template_kwargs={
                "enable_thinking": None,
                "reasoning_effort": effort,
                **options.get("chat_template_kwargs", {}),
            },
            tools=tools,
            parse_tool_calls=bool(tools),
        )
        digest = hashlib.sha256(json.dumps(request.tokens).encode()).hexdigest()
        require(name == row["case"] and digest == row["input_ids_sha256"], name)
    print("Confirmed all eleven input ID sequences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", type=Path)
    args = parser.parse_args()
    rows = read("render.jsonl.gz")
    check(rows)
    if args.check_inputs:
        check_inputs(args.check_inputs, rows)
    http(read("render-http.jsonl.gz"))
