"""Bound work started before the first HTTP content on private workers in both modes.

The client creates a fresh marker only after the stream reader sees nonempty
text or reasoning. The worker checks for it before each advance. Give away
the entire advance if the marker was absent, including any pending lookahead.
This causal check needs no synchronization between the two processes' clocks.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch


class Marker:
    def __init__(self, directory, index):
        self.path = directory / f"{index}.first"

    def set(self):
        self.path.touch(exist_ok=False)


class Monitor:
    def __init__(self, directory, fast=False):
        self.directory = directory
        self.fast = fast
        self.index = 0
        self.steps = []
        self.width = 1
        self.seen = False

    def observe_block(self, block):
        def measured(row, i, room, lookup):
            out = block(row, i, room, lookup)
            self.width = row.verify.width
            return out

        return measured

    def observe_advance(self, advance):
        def measured(row):
            at = len(row.tokens) - row.start
            if at == 0 and (self.steps or row.pending is not None):
                raise ValueError("overlapping measurements")
            if not self.seen:
                self.seen = Marker(self.directory, self.index).path.exists()
            self.width = 1
            start = perf_counter_ns()
            kept = advance(row)
            ns = perf_counter_ns() - start
            self.steps.append(
                [at, self.width, len(kept), row.pending is not None, self.seen, ns]
            )
            if at + len(kept) == row.generation.max_tokens:
                with (self.directory / f"{self.index}.steps").open("x") as f:
                    json.dump(self.steps, f)
                if self.fast:
                    self.write_classes(row)
                self.index += 1
                self.steps = []
                self.seen = False
            return kept

        return measured

    def write_classes(self, row):
        # Keep equality classes and the ten digits for the history check.
        # No token IDs, text or scores are needed for the bound.
        from forecast_limit import symbols
        from qwengine_mlx.history import digit_base

        zero = digit_base(row.tokenizer)
        if zero is None or row.verify.match_greedy:
            raise ValueError("unexpected fast probe")
        data = symbols(row.tokens[: row.start], row.tokens[row.start :], zero)
        with (self.directory / f"{self.index}.classes").open("x") as f:
            json.dump(data, f)


def serve(root, directory, fast=False):
    from qwengine_mlx import server
    from qwengine_mlx.speculative import VerifiedRow

    if Path(server.__file__).resolve() != root / "qwengine_mlx/server.py":
        raise RuntimeError("wrong worker")
    if fast:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    monitor = Monitor(directory, fast)
    with (
        patch.object(
            VerifiedRow, "advance", monitor.observe_advance(VerifiedRow.advance)
        ),
        patch.object(VerifiedRow, "_block", monitor.observe_block(VerifiedRow._block)),
        patch.object(sys, "argv", [sys.argv[0], *sys.argv[5 if fast else 4 :]]),
    ):
        server.main()


def measure(args, directory):
    from restart_suite import Client, open_requests, record, worker
    from suite import msg

    rows = []
    probe = (__file__, directory, "--fast") if args.fast else (__file__, directory)
    opts = {"match_greedy": False} if args.fast else {}
    with worker(args, "fast" if args.fast else "matching", observer=probe) as (
        url,
        engine,
    ):
        client = Client(SimpleNamespace(model="qwen4", url=url, output=args.output))
        # Below the speculation threshold. No VerifiedRow is created.
        client.chat("warmup", msg("List integers one through twenty."), 24, **opts)
        for i, (case, messages, limit, effort, _) in enumerate(open_requests()):
            marker = Marker(directory, i)
            if marker.path.exists():
                raise RuntimeError("stale observation")
            response = client.chat(
                case, messages, limit, effort=effort, first_event=marker, **opts
            )
            if not marker.path.is_file() or response["finish"] != "length":
                raise ValueError(f"missing first event or incomplete stream on {case}")
            row = record(response, messages)
            row["steps"] = json.loads((directory / f"{i}.steps").read_bytes())
            if args.fast:
                row["classes"] = json.loads((directory / f"{i}.classes").read_bytes())
            rows.append(row)
    return dict(
        trial=args.trial,
        worker=engine,
        rows=rows,
        **({"override": opts} if args.fast else {}),
    )


def main():
    if sys.argv[1:2] == ["--worker"]:
        return serve(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:5] == ["--fast"])
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "checkpoint", "draft", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--fast", action="store_true", help="record the fast override and token classes"
    )
    parser.add_argument("--trial", type=int, choices=range(1, 7), required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output file")
    os.environ.pop("OPENAI_API_KEY", None)
    with TemporaryDirectory() as directory:
        result = measure(args, Path(directory))
    with args.output.open("x") as f:
        print(json.dumps(result, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
