"""Compare the two MLX prompt suffix indexes on actual client inputs.

Time CPU construction and probing separately with garbage collection off.
The memory column counts Python allocations in an independent pass.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns
import tracemalloc
from types import SimpleNamespace

from session_suite import prompts
from long_edits import ledgers
from suite import Run, msg

REPEATS = 16


class AllMatches:
    """Previous index, including all positions in the equal-distance tie break."""

    def __init__(self, tokens):
        self.prompt = list(tokens)
        self.index = {}
        for i in range(6, len(tokens)):
            self.index.setdefault(tuple(tokens[i - 6 : i]), []).append(i)

    def find(self, seen, wanted):
        matches = self.index.get(tuple(seen[-6:]))
        if not matches:
            return None
        if wanted is None:
            return matches[-1]
        best = min(matches, key=lambda i: abs(i - wanted))
        return best if abs(best - wanted) <= 24 else None


def workload(tokens):
    rng = Random(790)
    queries = []
    for i in rng.choices(range(6, len(tokens)), k=128):
        suffix = tokens[i - 6 : i]
        queries.append((suffix, None))
        queries.append((suffix, i + rng.randrange(-32, 33)))
        queries.append((tuple(rng.choices(tokens, k=6)), None))
    rng.shuffle(queries)
    return queries


def compare(tokens):
    from qwengine_mlx.speculative import Lookup

    def all_positions():
        return AllMatches(tokens).find

    def compact():
        return Lookup(tokens, 768)._match

    queries = workload(tokens)

    def probe(find):
        return [find(suffix, anchor) for suffix, anchor in queries]

    expected = probe(all_positions())
    if probe(compact()) != expected:
        raise ValueError("different prompt match")
    runs = {"previous": all_positions, "compact": compact}
    timings = {k: {"build_ns": [], "probe_ns": []} for k in runs}
    gc.collect()
    gc.disable()
    try:
        for i in range(REPEATS):
            for name in reversed(runs) if i % 2 else runs:
                start = perf_counter_ns()
                find = runs[name]()
                mid = perf_counter_ns()
                positions = probe(find)
                end = perf_counter_ns()
                if positions != expected:
                    raise ValueError("unstable matches")
                timings[name]["build_ns"].append(mid - start)
                timings[name]["probe_ns"].append(end - mid)
                del find, positions
    finally:
        gc.enable()
    for name, build in runs.items():
        gc.collect()
        tracemalloc.start()
        try:
            find = build()
            timings[name]["live_bytes"], timings[name]["peak_bytes"] = (
                tracemalloc.get_traced_memory()
            )
            del find
        finally:
            tracemalloc.stop()
    fingerprint = hashlib.sha256(json.dumps([tokens, queries, expected]).encode())
    return dict(
        prompt_tokens=len(tokens),
        queries=len(queries),
        hits=sum(p is not None for p in expected),
        sha256=fingerprint.hexdigest(),
        measurements=timings,
    )


def inputs(checkpoint):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)

    def render(messages, **kwargs):
        return tokenizer.apply_chat_template(messages, return_dict=False, **kwargs)

    client = Run.__new__(Run)
    client.tokenizer = SimpleNamespace(apply_chat_template=render)
    archive = msg(next(prompts(1))[-1][0])
    ledger = list(ledgers(client))[-1][1]
    for messages, effort in ((archive, "low"), (ledger, "off")):
        yield tuple(
            render(
                messages,
                enable_thinking=None,
                add_generation_prompt=True,
                reasoning_effort=effort,
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    for tokens in inputs(args.checkpoint):
        print(json.dumps(compare(tokens)), flush=True)


if __name__ == "__main__":
    main()
