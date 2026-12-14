"""Recompute the mlx-serve comparison from Git history and saved measurements."""

import argparse
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from subprocess import check_output
import sys
from tarfile import open as archive
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import check_submissions as s  # noqa: E402
import check_pacing as pacing  # noqa: E402
import check_submission_streams as streams  # noqa: E402
import check_rerank as rerank  # noqa: E402
import check_mtp as mtp  # noqa: E402
import check_draft_cost as policy  # noqa: E402
import check_standby as standby  # noqa: E402
from compare_restarts import compare, expected, load, require  # noqa: E402

BASE = "3498ace61be4989335f51aea68bdfe7110862b0e"
SCHEDULED = "6c2bb99b1758162bddaa8f2077000081c053d3be"


def source(out, rev):
    """Only write regular Python and Metal source files at a known depth."""
    root = out / rev
    target = root / "qwengine_mlx"
    target.mkdir(parents=True)
    prefix = Path("metal/qwengine_mlx")
    data = check_output(["git", "archive", rev, "--", str(prefix)], cwd=ROOT)
    with archive(fileobj=BytesIO(data)) as tar:
        for item in tar:
            p = Path(item.name)
            if item.isfile() and p.parent == prefix and p.suffix in {".metal", ".py"}:
                (target / p.name).write_bytes(tar.extractfile(item).read())
    require(len(list(target.iterdir())) == 47, "wrong bundle size")
    return root


def blocks():
    cases = (
        (55, 9, 9),
        (61, 16, 16),
        (384, 33, 32),
        (511, 24, 24),
        (1016, 32, 32),
        (1023, 64, 63),
        (2016, 128, 102),
        (2600, 128, 128),
        (8191, 64, 43),
        (16416, 32, 9),
    )
    rows = load([HERE / "submitted-blocks.jsonl"])
    for r, (offset, width, keep) in zip(rows, cases, strict=True):
        require(
            r
            == dict(
                offset=offset,
                width=width,
                keep=keep,
                logits=248320 * keep,
                different=0,
                identical_state_arrays=102,
            ),
            "block or cache mismatch",
        )
    return sum(r["logits"] for r in rows)


def timings(base, group):
    batch = group == "batch"
    path = HERE / ("pacing.jsonl" if group == "pacing" else f"submission-{group}.jsonl")
    args = SimpleNamespace(
        group="batch" if batch else "serial", candidate=base, input=path
    )
    for row in map(json.loads, path.read_text().splitlines()):
        require(row["arrays"] == (142 if batch else 102), "wrong state count")
    buf = StringIO()
    with redirect_stdout(buf):
        s.summarize(args)
    return buf.getvalue().strip()


def recoveries(rows):
    """Count actual return calls separately from the planned pause lengths."""
    retired = 0
    empty = 0
    spares = 0
    for row in rows:
        for group in row["groups"]:
            for name, sample in group["readings"].items():
                calls = [
                    i
                    for k, (i, _, _) in zip(
                        sample["source"], sample["trace"], strict=True
                    )
                    if k == "dflash"
                ]
                for start, end, active, stop in sample["windows"]:
                    require(any(i >= end for i in calls), "no retry after a pause")
                    require(not any(start <= i < end for i in calls), "premature retry")
                    retired += stop is not None
                    empty += name == "retry"
                    spares += name.startswith("spare")
    require((retired, empty, spares) == (72, 30, 120), "unexpected retry counts")


def tables(out, tok):
    base = source(out, BASE)
    before = s.fingerprint(base)
    after = s.fingerprint(source(out, SCHEDULED))
    require(before == streams.BEFORE and after != before, "wrong comparison")
    old = load([HERE / "restarts.jsonl.gz"])
    compare(old, list(expected(ROOT, tok)), before)
    yield timings(base, "serial")
    with pacing.experiment():
        speeds = timings(base, "pacing")
    yield speeds
    yield timings(base, "batch")
    data = load([HERE / "submission-streams.jsonl.gz"])
    yield streams.table(streams.compare(data, after, tokenizer=tok))
    for module, name, engine in (
        (rerank, "rerank", before),
        (mtp, "mtp", before),
        (policy, "draft-cost", after),
        (standby, "standby", after),
    ):
        raw = load([HERE / (name + ".jsonl.gz")])
        table = module.table(module.compare(raw, engine, tokenizer=tok, restarts=old))
        if module is standby:
            recoveries(raw)
        yield table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    print(blocks(), "matching logits in ten block checks")
    report = (HERE / "MLXSERVE.md").read_text() if not args.show else ""
    with TemporaryDirectory() as temp:
        for n, table in enumerate(tables(Path(temp), tok), 1):
            if args.show:
                print(table)
            else:
                require(report.count(table.strip()) == 1, f"table {n} changed")
    print(n, "verified comparisons")


if __name__ == "__main__":
    main()
