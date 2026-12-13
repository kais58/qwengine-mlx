"""Repeat the 18 cold edits and 18 open streams in all six worker orders.

Run from a full clone on an idle Mac. Each profile gets a fresh loopback
server, disabled prompt caching, and one warm-up before each workload.
Pass the directories containing the original and candidate qwengine_mlx
packages. Only digests, counters and timings are written to the output.
"""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen

from edit_suite import source_cases, edit_case, digest
from suite import Run, PROMPTS, msg
from summarize import cached

ORDERS = tuple(permutations(("original", "matching", "fast")))


def requests(repo):
    for extra in (False, True):
        for case, messages, target in source_cases(repo, extra):
            yield "source/" + case, messages, 8192 if extra else 4096, "off", target
    for i in range(3):
        for n in (64, 192):
            for kind in ("rename", "update"):
                messages, target = edit_case(n, i + 93, kind)
                yield f"edits/{kind}/{n}/{i}", messages, n * 32 + 256, "off", target
    yield from open_requests()


def open_requests():
    for i in range(3):
        for effort in ("off", "high"):
            for kind in ("code", "prose", "json"):
                yield (
                    f"decode/{kind}/{effort}/{i}",
                    msg(PROMPTS[kind]),
                    384,
                    effort,
                    None,
                )


def fingerprint(folder):
    h = sha256()
    for file in sorted((folder / "qwengine_mlx").iterdir()):
        if file.suffix in {".py", ".metal"}:
            h.update(file.name.encode())
            h.update(file.read_bytes())
    return h.hexdigest()


def record(row, messages, *, allow_one_event=False):
    if row.get("error") or row.get("status") != 200 or not row.get("stream_checked"):
        raise RuntimeError(f"incomplete stream {row['case']}")
    usage = row["usage"]
    if (
        cached(row) != 0
        or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
    ):
        raise ValueError("unexpected cache hit or token accounting")
    stamps = [round(1e6 * t) for t in [row["start"], *row["events"], row["end"]]]
    if (
        len(stamps) < (3 if allow_one_event else 4)
        or stamps != sorted(stamps)
        or stamps[-1] == stamps[1]
    ):
        raise ValueError("invalid stream clocks")
    if row["reasoning_chars"] and "reasoning_sha256" not in row:
        raise ValueError("missing reasoning digest")
    return dict(
        case=row["case"],
        limit=row["limit"],
        effort=row["effort"],
        prompt_sha256=digest(json.dumps(messages, sort_keys=True)),
        answer_sha256=digest(row["text"]),
        reasoning_sha256=row.get("reasoning_sha256", digest("")),
        reasoning_chars=row["reasoning_chars"],
        finish=row["finish"],
        prompt=usage["prompt_tokens"],
        cached=cached(row),
        tokens=usage["completion_tokens"],
        us=stamps,
    )


class Client(Run):
    def save(self, row):
        # Run.chat returns the response in memory. Record its digest and
        # timing after the last event without writing any text to disk.
        if row.get("error") or not row.get("stream_checked"):
            raise RuntimeError(f"failed {row['case']}")


@contextmanager
def worker(args, profile, *, cache_entries=0, cache_mib=0, observer=None):
    root = args.original if profile == "original" else args.candidate
    root = root.resolve(strict=True)
    engine = fingerprint(root)
    with socket.socket() as temp:
        temp.bind(("127.0.0.1", 0))
        port = temp.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    code = (
        "from qwengine_mlx import server; import sys; from pathlib import Path; "
        "root=Path(sys.argv.pop(1))\n"
        "if Path(server.__file__).resolve() != (root/'qwengine_mlx/server.py').resolve():\n"
        "    raise RuntimeError('wrong server package')\n"
        "server.main()"
    )
    launch = ["-c", code, str(root)]
    if observer is not None:
        script, *options = observer
        launch = [str(script), "--worker", str(root), *map(str, options)]
    command = [
        sys.executable,
        "-P",
        *launch,
        "--model-dir",
        str(args.checkpoint),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ple",
        "gpu",
        "--prompt-cache-entries",
        str(cache_entries),
        "--prompt-cache-mib",
        str(cache_mib),
    ]
    if profile != "original":
        command.extend(
            [
                "--match-greedy",
                "--prompt-lookup",
                "768",
                "--dflash-dir",
                str(args.draft),
            ]
        )
    child = subprocess.Popen(command, env={**os.environ, "PYTHONPATH": str(root)})
    try:
        for _ in range(180):
            if child.poll() is not None:
                raise RuntimeError("benchmark worker exited during startup")
            try:
                with urlopen(base + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("benchmark worker did not become ready")
        yield base + "/v1", engine
        if child.poll() is not None or fingerprint(root) != engine:
            raise RuntimeError("worker or source changed during the run")
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def measure(args, profile, cases):
    options = {"match_greedy": False} if profile == "fast" else {}
    rows = []
    with worker(args, profile) as (url, engine):
        client = Client(SimpleNamespace(model="qwen4", url=url, output=args.output))
        for i, (case, messages, limit, effort, _) in enumerate(cases):
            if i in (0, 18):
                client.chat(
                    "warmup", msg("List integers one through twenty."), 24, **options
                )
            row = client.chat(case, messages, limit, effort=effort, **options)
            rows.append(record(row, messages))
            if i in (5, 17, 35):
                print(profile, i + 1, "streams", flush=True)
    return dict(profile=profile, worker=engine, override=options, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "candidate", "checkpoint", "draft", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--trial", type=int, choices=range(1, 7), required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    os.environ.pop("OPENAI_API_KEY", None)
    cases = list(requests(args.repo))
    results = []
    for profile in ORDERS[args.trial - 1]:
        result = measure(args, profile, cases)
        results.append(result)
    with args.output.open("x") as stream:
        json.dump(
            dict(trial=args.trial, runs=results),
            stream,
            allow_nan=False,
            separators=(",", ":"),
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
