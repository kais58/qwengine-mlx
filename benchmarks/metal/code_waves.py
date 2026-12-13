"""Run upstream c679a43's 384-token Python workload at eight client counts.

Each trial starts three fresh cache-enabled workers, one at a time. A
single matching decoder accepts the same concurrent submissions as the
two 32-slot workers. Only the 32-slot pair uses the same scheduling policy.
No text, private prompts or server commands are written into the records.
"""

import argparse
from copy import copy
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_restarts import ORIGINAL, require  # noqa: E402
from restart_suite import fingerprint, worker  # noqa: E402
from session_suite import Session, TASKS, driver_hash  # noqa: E402

PROFILES = ("original", "batch", "matching")
ORDERS = tuple(permutations(PROFILES))
CLIENTS = (1, 2, 3, 4, 8, 16, 24, 32)
LIMIT = 384


def prompts(n):
    return [f"Project {i}. {TASKS['code']}" for i in range(1, n + 1)]


def driver():
    h = sha256(driver_hash().encode())
    for name in ("code_waves.py", "restart_suite.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


class Code(Session):
    def chat(self, case, messages, limit, *, effort, temperature, barrier):
        require(limit == LIMIT and temperature == 0, "wrong workload")
        row = super().chat(
            case,
            messages,
            limit,
            effort="off",
            temperature=temperature,
            barrier=barrier,
        )
        require(
            not row.get("tool_calls") and "\x00" not in row["text"],
            "invalid code stream",
        )
        return row


def serve():
    """Use the same launch and cleanup path as restart_suite."""
    from qwengine_mlx import server

    root = Path(sys.argv[2])
    require(
        Path(server.__file__).resolve() == root / "qwengine_mlx/server.py",
        "wrong engine",
    )
    command = [
        sys.argv[0],
        *sys.argv[3:],
        "--max-running",
        "32",
        "--prefill-step-size",
        "256",
    ]
    with patch.object(sys, "argv", command):
        server.main()


def measure(args, profile):
    conf = copy(args)
    kind = "matching"
    observer = None
    if profile != "matching":
        # The two batched workers run ordinary generation with no draft.
        kind = "original"
        conf.original = args.original if profile == "original" else args.candidate
        observer = (__file__,)
    groups = []
    with worker(conf, kind, cache_entries=32, cache_mib=16384, observer=observer) as (
        url,
        engine,
    ):
        expected = ORIGINAL if profile == "original" else fingerprint(args.candidate)
        require(expected == engine, "wrong worker fingerprint")
        client = Code(SimpleNamespace(model="qwen4", url=url, output=args.output))
        for n in CLIENTS:
            rows = client.batch(prompts(n), 0, LIMIT)
            require(
                max(r["start_us"] for r in rows) < min(r["elapsed_us"] for r in rows),
                "no overlap",
            )
            for r in rows:
                require(
                    r["tokens"] == LIMIT
                    and r["finish"] == "length"
                    and not r["reasoning_chars"]
                    and r["answer_chars"] > 0,
                    "incomplete answer",
                )
            groups.append(rows)
            seconds = max(r["elapsed_us"] for r in rows) / 1e6
            print(
                profile,
                n,
                "clients",
                round(LIMIT * n / seconds, 2),
                "tok/s",
                sum(r["cached"] for r in rows),
                "cached",
                flush=True,
            )
    return dict(profile=profile, worker=engine, groups=groups)


def main():
    if sys.argv[1:2] == ["--worker"]:
        serve()
        return
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("original", "candidate", "checkpoint", "draft", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--trial", type=int, choices=range(1, 7), required=True)
    args = p.parse_args()
    os.environ.pop("OPENAI_API_KEY", None)
    require(not args.output.exists(), "output exists")
    before = driver()
    rows = [measure(args, name) for name in ORDERS[args.trial - 1]]
    require(driver() == before, "driver changed while running")
    with args.output.open("x") as file:
        print(
            json.dumps(
                dict(driver=before, trial=args.trial, runs=rows),
                allow_nan=False,
                separators=(",", ":"),
            ),
            file=file,
        )


if __name__ == "__main__":
    main()
