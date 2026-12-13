"""Record the actual index and attention paths on a private Studio worker.

Observe calls at the class and function boundaries without replacing modules,
changing limits or modifying the dispatch code. This run records no timings.
See upstream 36ffce0 for the profiler discrepancy that motivated the check.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import local
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def serve(root, trace):
    from mlx_lm.models.qwen4_exp.layers import Attention, QSAIndexer
    from qwengine_mlx import attention, indexer, server

    if Path(server.__file__).resolve() != root / "qwengine_mlx/server.py":
        raise RuntimeError("wrong server")
    current = local()
    original = attention.MetalAttention.__call__

    def observed(fn, label):
        def run(*args, **kw):
            if getattr(current, "calls", None) is not None:
                current.calls.append(label)
            return fn(*args, **kw)

        return run

    def forward(layer, x, mask=None, cache=None):
        if cache is None or x.shape[0] != 1:
            return original(layer, x, mask, cache)
        state = cache[0]
        start = state._idx if hasattr(state, "_idx") else state.offset
        current.calls = []
        try:
            out = original(layer, x, mask, cache)
            row = [start, x.shape[1], layer.verify_limit, *current.calls]
            log.write(json.dumps(row) + "\n")
            return out
        finally:
            current.calls = None

    with trace.open("x", buffering=1) as log, ExitStack() as stack:
        for owner, name, label in (
            (Attention, "__call__", "native"),
            (Attention, "_sparse_attention", "sparse"),
            (attention, "_dense", "dense"),
            (attention, "indexed_attention", "indexed"),
            (QSAIndexer, "__call__", "full"),
            (QSAIndexer, "_update_cache", "keys"),
            (indexer, "block_scores", "rank"),
            (indexer, "_prefill_scores", "matrix"),
            (indexer, "_large_prefill", "tiled"),
        ):
            stack.enter_context(
                patch.object(owner, name, observed(getattr(owner, name), label))
            )
        stack.enter_context(patch.object(attention.MetalAttention, "__call__", forward))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *sys.argv[4:]]))
        server.main()


def requests(client):
    from edit_suite import edit_case
    from long_edits import ledgers
    from suite import PROMPTS, msg

    yield "code", msg(PROMPTS["code"]), 384, None, {}
    for size, fast in ((64, False), (192, True)):
        messages, target = edit_case(size, 93, "update")
        yield (
            f"edit-{size}",
            messages,
            size * 32 + 256,
            target,
            ({"match_greedy": False} if fast else {}),
        )
    _, messages, limit, target = list(ledgers(client))[-1]
    yield "ledger", messages, limit, target, {}


def compress(lines):
    # Each target pass has ten full-attention layers with identical settings.
    if not lines or len(lines) % 10:
        raise ValueError("missing attention calls")
    groups = []
    for i in range(0, len(lines), 10):
        row = json.loads(lines[i])
        if any(s != lines[i] for s in lines[i : i + 10]):
            raise ValueError("attention paths differ within a pass")
        groups.append(row)
    return groups


def measure(args, trace):
    from restart_suite import Client, record, worker

    results = []
    with worker(args, "matching", observer=(__file__, trace)) as (url, engine):
        client = Client(
            SimpleNamespace(
                model="qwen4", url=url, tokenizer=args.checkpoint, output=args.output
            )
        )
        with trace.open() as calls:
            for name, messages, limit, target, options in requests(client):
                calls.seek(0, 2)
                response = client.chat(name, messages, limit, **options)
                if target and response["text"] != target:
                    raise ValueError("unexpected edit on " + name)
                row = record(response, messages)
                del row["us"]
                row["passes"] = compress(calls.readlines())
                results.append(row)
                print(name, len(row["passes"]), "passes", flush=True)
    return dict(worker=engine, rows=results)


def check_frame(row, limit, messages):
    from edit_suite import digest

    # The long input is rendered by the checkpoint tokenizer in Run.ledger().
    expected = (
        "0b2aa6fdb730f2fa50bf8bb7f08e394e608a61f04203a6719e835904fe27e2b9"
        if messages is None
        else digest(json.dumps(messages, sort_keys=True))
    )
    if (
        row["prompt_sha256"] != expected
        or row["effort"] != "off"
        or row["limit"] != limit
        or row["reasoning_chars"] != 0
    ):
        raise ValueError("wrong input or settings")
    n = row["prompt"] + row["tokens"]
    if row["passes"][-1][:2] != [n - 1, 1]:
        raise ValueError("trace does not end on the final token")


def check_calls(start, width, limit, labels):
    # Validate the observed calls, including their order. Do not use the
    # production dispatcher to synthesize missing events.
    end = start + width
    if "native" in labels:
        index = [name for name in labels if name not in ("native", "sparse")]
        if index not in (
            ["keys"],
            ["full", "keys"],
            ["keys", "matrix"],
            ["keys", "tiled"],
        ):
            raise ValueError("unexpected native index")
        expected = ["native", *index]
        if end > 2048:
            expected.append("sparse")
    else:
        if width > limit:
            raise ValueError("excess verification width")
        expected = ["keys"]
        if end > 2048:
            expected.append("rank")
        if start < 2048:
            expected.append("dense")
        if end > 2048:
            expected.append("indexed")
    if labels != expected:
        raise ValueError("unexpected call sequence")


def check(data):
    from edit_suite import digest, edit_case
    from long_edits import ledger_edit
    from suite import PROMPTS, msg

    # The code digest is from the ordinary worker in precision-audit.json.
    expected = (
        (
            "code",
            49,
            384,
            384,
            msg(PROMPTS["code"]),
            "e78539f5616108ec0b6f9cbb549c7002dff26e83b35969e679878d9b30961f82",
        ),
        (
            "edit-64",
            1627,
            1548,
            2304,
            edit_case(64, 93, "update")[0],
            digest(edit_case(64, 93, "update")[1]),
        ),
        (
            "edit-192",
            4602,
            4523,
            6400,
            edit_case(192, 93, "update")[0],
            digest(edit_case(192, 93, "update")[1]),
        ),
        ("ledger", 123948, 3046, 4352, None, digest(ledger_edit(120832)[1])),
    )
    for row, (name, prompt, tokens, cap, messages, answer) in zip(
        data["rows"], expected, strict=True
    ):
        if (
            row["case"] != name
            or row["cached"] != 0
            or row["prompt"] != prompt
            or row["tokens"] != tokens
            or row["answer_sha256"] != answer
            or row["reasoning_sha256"] != digest("")
            or row["finish"] != ("length" if name == "code" else "stop")
            or not row["passes"]
        ):
            raise ValueError("wrong stream")
        previous = -1
        end = 0
        combinations = Counter()
        for start, width, limit, *labels in row["passes"]:
            if (
                not previous < start <= end
                or start + width > 131072
                or not 1 <= width <= 1024
                or limit not in (1, 8, 128)
            ):
                raise ValueError("bad dimensions")
            previous, end = start, start + width
            index = set(labels) & {"full", "rank", "matrix", "tiled"}
            if len(index) > 1 or labels.count("keys") != 1:
                raise ValueError("unexpected index or cache update")
            policy = next(iter(index), "keys only")
            if policy == "keys only" and (
                start + width > 2048 or (width != 1 and limit != 128)
            ):
                raise ValueError("invalid key-only update")
            if policy == "tiled" and (
                width != 1024 or width * ((start + width) // 4) <= 24 * 1024**2
            ):
                raise ValueError("unexpected staging")
            check_calls(start, width, limit, labels)
            if "native" in labels:
                path = "MLX sparse" if "sparse" in labels else "MLX dense"
            elif "dense" in labels:
                path = "mixed" if "indexed" in labels else "dense"
            elif "indexed" in labels:
                path = "indexed"
            else:
                raise ValueError("missing attention")
            combinations[(policy, path)] += 1
        check_frame(row, cap, messages)
        print(name, row["prompt"], row["tokens"], dict(combinations))


def main():
    if sys.argv[1:2] == ["--worker"]:
        return serve(Path(sys.argv[2]), Path(sys.argv[3]))
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "checkpoint", "draft"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.checkpoint is None:
        with (gzip.open if args.output.suffix == ".gz" else open)(
            args.output, "rt"
        ) as f:
            data = json.load(f)
        if args.candidate:
            from restart_suite import fingerprint

            if fingerprint(args.candidate) != data["worker"]:
                raise ValueError("engine changed")
        return check(data)
    if not args.candidate or not args.draft or args.output.exists():
        p.error("need the candidate, draft and an unused output path")
    os.environ.pop("OPENAI_API_KEY", None)
    with TemporaryDirectory() as directory:
        data = measure(args, Path(directory) / "calls")
    with args.output.open("x") as f:
        json.dump(data, f)
    check(data)


if __name__ == "__main__":
    main()
