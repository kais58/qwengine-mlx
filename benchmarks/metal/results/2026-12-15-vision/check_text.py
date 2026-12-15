"""Replay 11 text requests against a fresh serial worker and compare with both builds."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

samples = [
    ("intro", "What is 19 times 23? Answer with just the number.", 32, {}),
    (
        "coding",
        "Write a Python function that groups a list of strings by first letter. Include type hints. Output just the code.",
        192,
        {},
    ),
    (
        "structured",
        "Build a JSON list with integers i from 1 to 20 and their squares under keys i and square. Return only JSON.",
        320,
        {},
    ),
    (
        "plain",
        "Please explain why wet sand is darker than dry sand in two sentences.",
        160,
        {"speculative": False},
    ),
    (
        "thought",
        "What positive number times 21 equals 1239? Reply with just the number.",
        90,
        {"reasoning_effort": "high", "thinking_budget": 48},
    ),
    ("repeat", "What is 19 times 23? Answer with just the number.", 32, {}),
]
file = "".join(f"key_{i:03} = 'value-{(i + 11) * 13}'\n" for i in range(240))
for key in (115, 172, 115):
    samples.append(
        (
            f"lookup-{key}",
            "Read this file.\n```python\n"
            + file
            + f"```\nWhat is the string stored in key_{key}? Give only the string.",
            64,
            {},
        )
    )
samples.append(
    (
        "copy",
        "Copy the provided data exactly with no additional text.\n"
        + "".join(f"pad:{i:03} : red pine\n" for i in range(32)),
        256,
        {},
    )
)
samples.append(
    (
        "override",
        "Write 5 very short comments to explain a for loop.",
        128,
        {"match_greedy": False},
    )
)


def check(post):
    expected = json.loads(Path(__file__).with_name("text-both.json").read_text())
    failed = []
    for (key, prompt, limit, kwargs), reference in zip(samples, expected, strict=True):
        body = dict(
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            max_tokens=limit,
            **kwargs,
        )
        with post(body) as response:
            data = json.load(response)
        choice = json.dumps(data["choices"][0], sort_keys=True)
        usage = data["usage"]
        result = dict(
            case=key,
            sha=hashlib.sha256(choice.encode()).hexdigest(),
            tokens=usage["completion_tokens"],
            cached=usage["prompt_tokens_details"]["cached_tokens"],
            prompt=usage["prompt_tokens"],
        )
        print(json.dumps(result))
        diff = [k for k in reference if reference[k] != result[k]]
        if diff:
            failed.append((key, diff))
    if failed:
        raise SystemExit(f"Different fields by case {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    def post(body):
        req = Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            json.dumps(dict(model="qwen4", **body)).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urlopen(req, timeout=120)

    check(post)


if __name__ == "__main__":
    main()
