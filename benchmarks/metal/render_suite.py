"""Isolate the prompt change on repeated HTTP requests with fresh paired workers.

Run once per trial. Start one server at a time and reverse the order each
trial. Record a cold request and twelve warm requests per prompt. Include
the 124k-token ledger in the first and fourth pair, once in each order.
"""

import argparse
from copy import copy
import json
from pathlib import Path
from types import SimpleNamespace

from mlx_lm.utils import load_tokenizer

from check_render import cases
from restart_suite import Client, digest, worker
from suite import msg
from summarize import cached


def measure(args, version, tasks):
    config = copy(args)
    config.candidate = getattr(args, version)
    with worker(config, "matching", cache_entries=32, cache_mib=16384) as (url, engine):
        client = Client(SimpleNamespace(model="qwen4", url=url, output=args.output))
        client.chat("warmup", msg("List integers one through twenty."), 24)
        for name, messages, effort, _ in tasks:
            print(version, name, flush=True)
            for repeat in range(13):
                # Track both reasoning and answer digests, including the first event.
                row = client.chat("again/" + name, messages, 8, effort=effort)
                if not row["events"] or row["status"] != 200:
                    raise ValueError(f"empty or failed stream on {name}")
                start = row["start"]
                yield dict(
                    trial=args.trial,
                    version=version,
                    engine=engine,
                    case=name,
                    repeat=repeat,
                    effort=effort,
                    prompt_sha256=digest(json.dumps(messages, sort_keys=True)),
                    answer_sha256=digest(row["text"]),
                    reasoning_sha256=row["reasoning_sha256"],
                    tokens=row["usage"]["completion_tokens"],
                    finish=row["finish"],
                    prompt=row["usage"]["prompt_tokens"],
                    cached=cached(row),
                    first_us=round(1e6 * (row["events"][0] - start)),
                    total_us=round(1e6 * (row["end"] - start)),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "candidate", "checkpoint", "draft", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--trial", type=int, choices=range(1, 5), required=True)
    args = parser.parse_args()
    keep = {"short", "edit", "archive"}
    if args.trial in (1, 4):
        keep.add("ledger")
    tasks = [item for item in cases(load_tokenizer(args.checkpoint)) if item[0] in keep]
    order = ("previous", "candidate")
    if args.trial % 2 == 0:
        order = order[::-1]
    rows = [row for side in order for row in measure(args, side, tasks)]
    with args.output.open("x") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
