"""Run or verify the four Mac Studio progress checks on one engine revision.

With 'run', give the original and current MLX trees, a checkpoint and a draft.
Each completed launch order is saved independently. With 'report', Python
3.11 and the full Git history suffice. Add --checkpoint to retokenize inputs.
"""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import answer_suite as answers  # noqa: E402
import compare_code_waves as waves  # noqa: E402
import compare_restarts as cold  # noqa: E402
import overlap_text as overlap  # noqa: E402
from restart_suite import fingerprint  # noqa: E402
from compare_restarts import require  # noqa: E402

SUITES = {
    "restarts": "restart_suite.py",
    "code-waves": "code_waves.py",
    "answers": "answer_suite.py",
    "overlap-text": "overlap_text.py",
}


def path(directory, suite):
    return directory / (suite + ".jsonl.gz")


def evaluate(suite, records, engine, tok):
    if suite == "restarts":
        return cold.compare(records, list(cold.expected(ROOT, tok)), engine)
    if suite == "answers":
        return answers.report(answers.verify(records, engine, tok))
    if suite == "code-waves":
        return waves.compare(records, engine, tok)
    if suite == "overlap-text":
        return overlap.verify(records, engine, tok)
    raise ValueError("unknown suite")


def collect(folder, engine=None, tok=None):
    result = {}
    for task in SUITES:
        records = cold.load([path(folder, task)])
        if engine is None:
            # For a saved comparison, the user may no longer have the
            # earlier worker checked out. All recordings must still agree.
            engine = next(
                r["worker"] for r in records[0]["runs"] if r["profile"] == "matching"
            )
        result[task] = evaluate(task, records, engine, tok)
    return dict(engine=engine, results=result)


def files_key(folder):
    """Detect a changed model path, input inventory or modification time."""
    key = sha256(str(folder.resolve(strict=True)).encode())
    files = sorted(f for f in folder.iterdir() if f.suffix in (".json", ".safetensors"))
    require(
        any(f.suffix == ".safetensors" for f in files), "missing local model weights"
    )
    for file in files:
        stat = file.stat()
        key.update(repr((file.name, stat.st_size, stat.st_mtime_ns)).encode())
    return key.hexdigest()


def pin(cfg, engine):
    """Prevent a resumed run from combining different engines or drivers."""
    require(
        fingerprint(cfg.original) == cold.ORIGINAL, "use the 06a7e62 original worker"
    )
    driver = sha256()
    for name in sorted(
        set(SUITES.values())
        | {
            "session_suite.py",
            "suite.py",
            "edit_suite.py",
            "stream_checks.py",
            "summarize.py",
        }
    ):
        f = HERE / name
        driver.update(name.encode())
        driver.update(f.read_bytes())
    ident = dict(
        engine=engine,
        driver=driver.hexdigest(),
        checkpoint=files_key(cfg.checkpoint),
        draft=files_key(cfg.draft),
    )
    stamp = cfg.directory / "run.json"
    if stamp.exists():
        require(
            json.loads(stamp.read_bytes()) == ident,
            "different configuration, choose a fresh directory",
        )
    else:
        require(not any(cfg.directory.iterdir()), "choose an empty run directory")
        with stamp.open("x") as f:
            json.dump(ident, f, sort_keys=True)


def run(cfg, engine, tok):
    cfg.directory.mkdir(exist_ok=True, parents=True)
    pin(cfg, engine)
    for task, script in SUITES.items():
        target = path(cfg.directory, task)
        if target.exists():
            evaluate(task, cold.load([target]), engine, tok)
            continue
        folder = cfg.directory / task
        folder.mkdir(exist_ok=True)
        files = []
        for trial in range(1, 7):
            dest = folder / f"trial-{trial}.json"
            if not dest.exists():
                print(task, "order", trial, "of 6", file=sys.stderr, flush=True)
                with TemporaryDirectory(dir=folder) as tmp:
                    output = Path(tmp) / "records.json"
                    subprocess.run(
                        [
                            sys.executable,
                            str(HERE / script),
                            "--trial",
                            str(trial),
                            "--candidate",
                            str(cfg.candidate),
                            "--original",
                            str(cfg.original),
                            "--draft",
                            str(cfg.draft),
                            "--checkpoint",
                            str(cfg.checkpoint),
                            "--output",
                            str(output),
                        ],
                        stdout=sys.stderr,
                        check=True,
                    )
                    check_trial(output, trial, engine)
                    output.rename(dest)
            else:
                check_trial(dest, trial, engine)
            files.append(dest)
        records = cold.load(files)
        evaluate(task, records, engine, tok)
        raw = "".join(
            json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n"
            for r in records
        )
        with TemporaryDirectory(dir=folder) as tmp:
            out = Path(tmp) / target.name
            out.write_bytes(gzip.compress(raw.encode(), mtime=0))
            require(cold.load([out]) == records, "archive check failed")
            out.rename(target)


def check_trial(file, trial, engine):
    (record,) = cold.load([file])
    require(record["trial"] == trial and len(record["runs"]) == 3, "incomplete trial")
    for r in record["runs"]:
        require(
            r["worker"] == (cold.ORIGINAL if r["profile"] == "original" else engine),
            "mixed worker versions",
        )


def metrics(data):
    """Only compare like units and workloads. Each section keeps its own clock."""
    results = data["results"]
    for name, label in (("file", "Cold edit"), ("new_text", "New text")):
        section = results["restarts"][name]
        for mode in ("matching", "fast"):
            for key, unit, higher in (
                ("median_tps", "decode tok/s", True),
                ("median_wall", "total s", False),
            ):
                yield (
                    f"{label} {unit}",
                    mode,
                    higher,
                    section["original"][key],
                    section[mode][key],
                )
            metric = "exact" if name == "file" else "same"
            desc = "correct" if name == "file" else "matching original"
            yield (
                f"{label} {desc} / 108",
                mode,
                True,
                section["original"][metric],
                section[mode][metric],
            )
    quality = results["answers"]
    for mode in ("matching", "fast"):
        for key, label in (
            ("correct", "Correct / 144"),
            ("correct_per_minute", "Correct / min"),
        ):
            yield (
                label,
                mode,
                True,
                quality["original"]["all"][key],
                quality[mode]["all"][key],
            )
    for size, name in (("all", "All waves"), (32, "32 clients")):
        stats = results["code-waves"][size]
        for key, unit, higher in (
            ("pooled", "combined tok/s", True),
            ("first_p95_ms", "p95 first ms", False),
            ("gap_p95_ms", "p95 worst gap ms", False),
        ):
            yield (
                f"{name} {unit}",
                "batch",
                higher,
                stats["original"][key],
                stats["batch"][key],
            )
    pairs = {(r["mode"], r["size"], r["first"]): r for r in results["overlap-text"]}
    yield (
        "Correct document lookups / 24",
        "batch",
        True,
        sum(pairs["original", *case]["correct"] for case in overlap.CASES),
        sum(pairs["batch", *case]["correct"] for case in overlap.CASES),
    )
    for size, first in overlap.CASES:
        key = "code_gap_ms" if first == "code" else "code_first_ms"
        unit = "max gap" if first == "code" else "first event"
        yield (
            f"{size:,} input, code {unit} ms",
            "batch",
            False,
            pairs["original", size, first][key],
            pairs["batch", size, first][key],
        )


def render(data, previous=None):
    if previous:
        lines = [
            "| Measurement | Profile | Prior | Current | Gain | Control gain |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    else:
        lines = [
            "| Measurement | Profile | Original | Current | Gain |",
            "| --- | --- | ---: | ---: | ---: |",
        ]

    def fmt(x):
        return f"{x:,}" if type(x) is int else f"{x:,.3f}"

    def gain(before, after, higher):
        if before <= 0 or after <= 0:
            return "—"
        ratio = after / before if higher else before / after
        return f"{ratio:.3f}×"

    for a, b in zip(metrics(data), metrics(previous or data), strict=True):
        require(a[:3] == b[:3], "different measurements")
        name, mode, higher, original, current = a
        before = b[4] if previous else original
        control = f" {gain(b[3], original, higher)} |" if previous else ""
        lines.append(
            f"| {name} | {mode} | {fmt(before)} | {fmt(current)} | "
            f"{gain(before, current, higher)} |{control}"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("report", "run"))
    p.add_argument("directory", type=Path)
    p.add_argument("--candidate", type=Path, default=ROOT / "metal")
    p.add_argument(
        "--previous", type=Path, help="compare with another complete results directory"
    )
    p.add_argument("--json", action="store_true", help="emit all measurements")
    for item in ("original", "checkpoint", "draft"):
        p.add_argument("--" + item, type=Path)
    args = p.parse_args()
    if args.action == "run" and not all((args.original, args.checkpoint, args.draft)):
        p.error("run needs --original, --checkpoint and --draft")
    engine = fingerprint(args.candidate)
    tok = None
    if args.checkpoint:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if args.action == "run":
        run(args, engine, tok)
    today = collect(args.directory, engine, tok)
    previous = collect(args.previous, None, tok) if args.previous else None
    if args.json:
        print(
            json.dumps(
                dict(current=today, previous=previous), indent=2, allow_nan=False
            )
        )
        return
    print("Current engine", engine)
    if previous:
        print("Prior engine", previous["engine"])
        print("Control gain compares the unchanged original in the same two runs.")
    print()
    print(render(today, previous))
    print(
        "\nHigher gains are better. Time gains divide the prior time by the current time."
    )
    print(
        "The batch baseline also has 32 slots. New text agreement includes reasoning."
    )
    print(
        "Overlap reports median worst code gaps with code first and median waits with the document first."
    )


if __name__ == "__main__":
    main()
