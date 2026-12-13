"""Time the proposed ordered shared input fusion on real HTTP requests.

Each pair uses two fresh, cache-disabled workers. Only one wraps the
shared expert of the matching verifier. The ordinary model, prefill,
draft, sampling and client are identical. The wrapper keeps the original
call on a single position and above 32, including the long file checks.
"""

import argparse
import gzip
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_restarts import expected_jobs, rates, require, signature, verify_streams  # noqa: E402
from edit_suite import edit_case  # noqa: E402
from restart_suite import (  # noqa: E402
    Client,
    fingerprint,
    msg,
    open_requests,
    record,
    worker,
)
from summarize import sign_test  # noqa: E402


def alternative(witness):
    from check_shared_gate import Joint
    from qwengine_mlx.verify import Verifier

    class Small(Joint):
        def __init__(self, layer):
            super().__init__(layer)
            self.original = layer

        def __call__(self, x):
            if 2 <= x.shape[1] <= 32:
                return super().__call__(x)
            return self.original(x)

    class First(Small):
        def __call__(self, x):
            out = super().__call__(x)
            if 2 <= x.shape[1] <= 32:
                witness.write_text(str(x.shape[1]))
                First.__call__ = Small.__call__
            return out

    first = True

    class JointVerifier(Verifier):
        def __init__(self, model, *, match_greedy=False):
            nonlocal first
            super().__init__(model, match_greedy=match_greedy)
            if not match_greedy or len(self.model.layers) != 40:
                raise RuntimeError("expected matching Q4 model")
            for layer, base in zip(self.model.layers, model.layers, strict=True):
                if layer.mlp is base.mlp:
                    raise RuntimeError("cannot patch ordinary model")
                cls = First if first else Small
                layer.mlp.shared_expert = cls(layer.mlp.shared_expert)
                first = False

    return JointVerifier


def serve(root, witness):
    from qwengine_mlx import server, speculative

    require(
        Path(server.__file__).resolve() == root / "qwengine_mlx/server.py",
        "wrong model",
    )
    with (
        patch.object(speculative, "Verifier", alternative(witness)),
        patch.object(sys, "argv", [sys.argv[0], *sys.argv[4:]]),
    ):
        server.main()


def jobs(trial):
    rows = list(open_requests())[:6]
    start = (trial - 1) % 6
    yield from rows[start:] + rows[:start]
    for n in (64, 192):
        messages, target = edit_case(n, 93, "update")
        yield f"edits/update/{n}/0", messages, n * 32 + 256, "off", target


def order(trial):
    return ("plain", "joint") if trial % 2 else ("joint", "plain")


def run(args, witness):
    os.environ.pop("OPENAI_API_KEY", None)
    if args.output.exists():
        raise FileExistsError(args.output)
    results = []
    for mode in order(args.trial):
        observer = (__file__, witness) if mode == "joint" else None
        rows = []
        with worker(args, "matching", observer=observer) as (url, engine):
            client = Client(SimpleNamespace(model="qwen4", url=url, output=args.output))
            client.chat("warmup", msg("List integers one through twenty."), 64)
            if observer is not None:
                require(2 <= int(witness.read_text()) <= 32, "joint kernel unused")
            for case, messages, limit, effort, target in jobs(args.trial):
                response = client.chat(case, messages, limit, effort=effort)
                if target is not None:
                    require(response["text"] == target, "wrong file")
                rows.append(record(response, messages))
                print(mode, case, rows[-1]["tokens"], flush=True)
        results.append(dict(profile=mode, worker=engine, rows=rows))
    with args.output.open("x") as output:
        print(
            json.dumps(
                dict(trial=args.trial, runs=results),
                allow_nan=False,
                separators=(",", ":"),
            ),
            file=output,
        )


def stats(rows):
    sums = []
    for subset in rows:
        elapsed = sum(r["us"][-1] - r["us"][1] for r in subset)
        clock = sum(r["us"][-1] - r["us"][0] for r in subset)
        n = sum(r["tokens"] - 1 for r in subset)
        sums.append((n, elapsed, clock))
    count, timed, wall = map(sum, zip(*sums, strict=True))
    speeds, walls = rates([r for group in rows for r in group])
    return dict(
        tokens=count + sum(map(len, rows)),
        median_tps=median(speeds),
        pooled_tps=count * 1e6 / timed,
        total_s=wall / 1e6,
        median_s=median(walls),
    ), sums


def check(trials, engine, *, count=8, tokenizer=None):
    runs = {"joint": [], "plain": []}
    reference = {}
    for number, data in zip(range(1, count + 1), trials, strict=True):
        require(set(data) == {"trial", "runs"} and data["trial"] == number, "trial")
        cases = list(expected_jobs(jobs(number), tokenizer))
        for mode, result in zip(order(number), data["runs"], strict=True):
            require(
                set(result) == {"profile", "worker", "rows"}
                and result["profile"] == mode
                and result["worker"] == engine,
                "worker/order",
            )
            verify_streams(result["rows"], cases)
            for row, job in zip(result["rows"], cases, strict=True):
                answer = job[4]
                if answer is None:
                    require(
                        row["tokens"] == row["limit"] and row["finish"] == "length",
                        "short stream",
                    )
                else:
                    require(
                        row["answer_sha256"] == answer
                        and not row["reasoning_chars"]
                        and row["finish"] == "stop",
                        "wrong file",
                    )
                key = (row["prompt"], row["reasoning_chars"], signature(row))
                require(reference.setdefault(row["case"], key) == key, "reply mismatch")
            runs[mode].append(result["rows"])
    out = {}
    for label, take in [
        ("open", slice(0, 6)),
        ("files", slice(6, None)),
        ("all", slice(None)),
    ]:
        section = {}
        totals = {}
        for mode in ("plain", "joint"):
            section[mode], totals[mode] = stats([group[take] for group in runs[mode]])
        for i, name in [(1, "decode"), (2, "wall")]:
            pairs = [
                (a[i], b[i])
                for a, b in zip(totals["plain"], totals["joint"], strict=True)
            ]
            wins = sum(a > b for a, b in pairs)
            losses = sum(a < b for a, b in pairs)
            section[name] = dict(
                wins=wins,
                losses=losses,
                p=sign_test(wins, losses),
                paired=median(a / b for a, b in pairs),
                pooled=sum(a for a, b in pairs) / sum(b for a, b in pairs),
            )
        out[label] = section
    return out


def main():
    if sys.argv[1:2] == ["--worker"]:
        serve(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--check", type=Path)
    for arg in ("checkpoint", "draft", "output"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--trial", type=int, choices=range(1, 9))
    args = p.parse_args()
    if args.check:
        tokenizer = None
        if args.checkpoint:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                args.checkpoint, local_files_only=True
            )
        with gzip.open(args.check, "rt") as stream:
            print(
                json.dumps(
                    check(
                        map(json.loads, stream),
                        fingerprint(args.candidate),
                        tokenizer=tokenizer,
                    ),
                    indent=2,
                )
            )
    elif args.checkpoint and args.draft and args.output and args.trial:
        with TemporaryDirectory() as folder:
            run(args, Path(folder) / "first")
    else:
        p.error("choose --check or provide --checkpoint --draft --output --trial")


if __name__ == "__main__":
    main()
