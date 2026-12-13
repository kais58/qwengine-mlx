"""Repeat the one-token comparison on one build with the optional checkpoint off and on."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_restarts import ORIGINAL, load, require  # noqa: E402
from compare_turns import validate  # noqa: E402
from restart_suite import fingerprint, worker  # noqa: E402
import turn_suite  # noqa: E402


def order(trial):
    modes = ("default", "history")
    return modes if trial % 2 else modes[::-1]


def measure(args):
    args.candidate = args.measure
    args.original = args.measure
    for mode in order(args.trial):
        target = args.output / f"{mode}-{args.trial}.json"
        if target.exists():
            saved = json.loads(target.read_bytes())
            validate(
                saved, args.trial, mode, fingerprint(args.measure), check_driver=True
            )
            continue
        observer = [turn_suite.__file__]
        if mode == "history":
            observer.append("--cache-chat-history")
        with worker(
            args, "matching", cache_entries=32, cache_mib=16384, observer=observer
        ) as (url, engine):
            data = turn_suite.run(url.removesuffix("/v1"), args.trial)
        data.update(
            trial=args.trial, profile=mode, driver=turn_suite.driver(), worker=engine
        )
        counts, _, _, _ = validate(data, args.trial, mode, engine, check_driver=True)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
        temp.rename(target)
        print(args.trial, mode, counts, flush=True)


def compare(baseline, runs, candidate, trials=8):
    require(
        len(baseline) == 4 * trials and len(runs) == 2 * trials, "incomplete trials"
    )
    serial = iter(baseline)
    tested = iter(runs)
    stats = {mode: Counter() for mode in order(1)}
    totals = {mode: [] for mode in order(1)}
    for trial in range(1, trials + 1):
        reference = {}
        for profile in turn_suite.order(trial):
            run = next(serial)
            source = ORIGINAL if profile == "original" else run["worker"]
            reference[profile] = validate(
                run, trial, profile, source, check_driver=True
            )
        for mode in order(trial):
            run = next(tested)
            work, answers, clocks, hits = validate(
                run, trial, mode, candidate, check_driver=True
            )
            ref = reference["original"][1]
            prior = reference["render" if mode == "default" else "history"]
            require(hits == prior[3], f"{mode} checkpoint positions changed")
            stats[mode].update(work)
            for owner, expected in (("same_original", ref), ("same_prior", prior[1])):
                stats[mode][owner] += sum(
                    x == y for x, y in zip(answers, expected, strict=True)
                )
            ns = sum(
                sum(v) for (_, group), v in clocks.items() if group == "all_replies"
            )
            totals[mode].append(ns)
    for mode in stats:
        stats[mode]["median_50_replies_ms"] = median(totals[mode]) / 1e6
    return {k: dict(v) for k, v in stats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path, help="source tree to verify")
    parser.add_argument(
        "--measure", type=Path, help="run both server modes on this build"
    )
    parser.add_argument("--trial", type=int, choices=range(1, 9))
    for name in ("checkpoint", "draft", "output"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.measure:
        if not all((args.checkpoint, args.draft, args.trial, args.output)):
            parser.error("measure needs checkpoint, draft, trial and output directory")
        args.output.mkdir(parents=True, exist_ok=True)
        measure(args)
    else:
        if not args.baseline or not args.inputs:
            parser.error("supply the four-build comparison and both-mode runs")
        data = load(args.inputs)
        source = fingerprint(args.candidate) if args.candidate else data[0]["worker"]
        result = compare(load([args.baseline]), data, source)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
