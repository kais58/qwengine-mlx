"""Run the upstream exact-file workload on a single isolated MLX worker.

Adapted from scripts/bench_lookup.py in totally-tim/qwengine-dual-sparks
at 1ae2a23 (Apache-2.0). Keep the same files, request parameters, ordering
and whole-response measurement. Use lookup_worker.py for MLX counters.
Preserve mismatches in the output, including a changed trailing newline.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter_ns
from urllib.request import Request, urlopen


def files(seed):
    rng = random.Random(935301 + seed)
    keys = (
        "tau psi epsilon theta iota kappa eta pi sigma mu alpha upsilon omega zeta "
        "delta gamma nu chi rho omicron lambda beta"
    ).split()
    rng.shuffle(keys)
    columns = [
        f"    {k}_code TEXT NOT NULL DEFAULT '{k.upper()}-{rng.randrange(10000, 99999)}' "
        f"CHECK(length({k}_code) > 2)"
        for k in keys
    ]
    sql = (
        "CREATE TABLE records (\n    id INTEGER PRIMARY KEY,\n"
        + ",\n".join(columns)
        + "\n);"
    )
    yield (
        "sql",
        "Reproduce this SQL migration exactly, preserving whitespace.",
        sql,
        sql,
    )

    rows = [
        f"    {k!r}: ('locale_{k}', {10000 + i}, {rng.randrange(1000, 90000)}, 'use {k} variant'),"
        for i, k in enumerate(keys)
    ]
    src = (
        "REGISTRY = {\n"
        + "\n".join(rows)
        + "\n}\n\ndef name(key):\n    return REGISTRY[key][0]"
    )
    for kind, indices in (("one", [10]), ("many", [4, 9, 16, 19])):
        target = src
        edits = []
        for j in indices:
            old, new = f"locale_{keys[j]}", f"primary_{keys[j]}"
            target = target.replace(old, new)
            edits.append(f"replace {old} with {new}")
        op = "Edit the Python module, keeping every other character intact. In the quoted values "
        yield kind, op + ", ".join(edits) + ".", src, target

    cities = ["Paris", "Madrid", "Copenhagen", "Berlin"]
    lines = [
        f"{rng.randrange(10000000, 99999999)},{rng.randrange(4)},"
        f"{rng.choice(cities)},{k},{rng.randrange(200, 7200)}"
        for k in keys
    ]
    csv = "Key,Priority,City,Group,ElapsedSeconds\n" + "\n".join(lines)
    yield "csv", "Print this CSV verbatim, including the header row.", csv, csv


def cases(trial):
    for temp in (0, 1):
        for kind, op, source, target in files(trial + 1000 * temp):
            prompt = (
                f"Task {trial}/{temp}/{kind}. {op} Return only the full file contents as plain text "
                f"with no surrounding tags, no code fences and no explanation.\n<source>\n{source}\n</source>"
            )
            yield kind, temp, prompt, target


def digest(text):
    return sha256(text.encode()).hexdigest()


def payload(model, text, temperature):
    return dict(
        model=model,
        messages=[dict(role="user", content=text)],
        temperature=float(temperature),
        reasoning_effort="off",
        max_tokens=1120,
    )


def sizes(tokenizer, body, target):
    ids = tokenizer.apply_chat_template(
        body["messages"],
        enable_thinking=None,
        reasoning_effort="off",
        add_generation_prompt=True,
        return_dict=False,
    )
    return len(ids), len(tokenizer.encode(target, add_special_tokens=False)) + 1


def post(url, body):
    request = Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=900) as response:
        return json.load(response)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_work(work, prompt, tokens, profile, temperature):
    require(profile in ("original", "matching", "fast"), "unknown profile")
    names = {"requests", "prompt", "computed", "cached", "steps", "committed"}
    for src in ("lookup", "draft"):
        names.update(src + suffix for suffix in ("_rounds", "_proposed", "_accepted"))
    require(
        set(work) == names and all(type(v) is int and v >= 0 for v in work.values()),
        "bad counters",
    )
    require(work["requests"] == 1, "overlapping requests")
    require(
        work["computed"] == work["prompt"] == prompt > 0 and work["cached"] == 0,
        "unexpected prefill",
    )
    for src in ("lookup", "draft"):
        n = work[src + "_rounds"]
        k = work[src + "_proposed"]
        require(
            (n == 0) == (k == 0) and n <= k and work[src + "_accepted"] <= k,
            "bad proposals",
        )
    rounds = work["lookup_rounds"] + work["draft_rounds"]
    enabled = profile == "fast" or (profile == "matching" and temperature == 0)
    require(
        rounds <= work["steps"] and bool(rounds) == enabled, "unexpected decode mode"
    )
    require(
        1 < tokens <= 1120
        and tokens - 1
        == work["committed"]
        == work["steps"] + work["lookup_accepted"] + work["draft_accepted"],
        "inconsistent decode work",
    )


def measure(answer, body, target, lengths, work, profile):
    require(
        answer["model"] == body["model"] and len(answer["choices"]) == 1,
        "unexpected model or choice count",
    )
    choice = answer["choices"][0]
    msg = choice["message"]
    require(
        not msg.get("reasoning_content")
        and not msg.get("reasoning")
        and not msg.get("tool_calls"),
        "unexpected extra output",
    )
    text = msg["content"]
    require(isinstance(text, str), "missing text")
    usage = answer["usage"]
    prompt, expected = lengths
    tokens = usage["completion_tokens"]
    require(
        type(tokens) is int
        and usage["prompt_tokens"] == prompt
        and usage["total_tokens"] == prompt + tokens
        and usage["prompt_tokens_details"]["cached_tokens"] == 0,
        "inconsistent usage",
    )
    check_work(work, prompt, tokens, profile, body["temperature"])
    return dict(
        prompt_sha256=digest(body["messages"][0]["content"]),
        target_sha256=digest(target),
        answer_sha256=digest(text),
        prompt=prompt,
        tokens=tokens,
        expected=expected,
        finish=choice["finish_reason"],
        correct=text == target
        and tokens == expected
        and choice["finish_reason"] == "stop",
        work=work,
    )


def run(url, model, profile, trial, tokenizer, work, output):
    with output.open("x") as out:
        for i, (kind, temperature, prompt, target) in enumerate(cases(trial), 1):
            body = payload(model, prompt, temperature)
            lengths = sizes(tokenizer, body, target)
            start = perf_counter_ns()
            answer = post(url, body)
            elapsed = perf_counter_ns() - start
            lines = work.read_text().splitlines()
            require(len(lines) == i, "need exactly one new counter record per request")
            row = measure(answer, body, target, lengths, json.loads(lines[-1]), profile)
            row.update(
                model=model,
                profile=profile,
                trial=trial,
                kind=kind,
                temperature=temperature,
                ns=elapsed,
            )
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5877")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument(
        "--profile", choices=("original", "matching", "fast"), required=True
    )
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.trial > 0, "trial numbers start at one")
    from transformers import AutoTokenizer

    args.tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True
    )
    run(**vars(args))


if __name__ == "__main__":
    main()
