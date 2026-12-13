"""Verify and summarize six balanced cold restarts using only the stream records."""

import argparse
from fractions import Fraction
import gzip
from itertools import combinations, pairwise
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from restart_suite import ORDERS, digest, fingerprint, requests  # noqa: E402
from summarize import sign_test  # noqa: E402

ROW = set(
    "case limit effort prompt_sha256 answer_sha256 reasoning_sha256 reasoning_chars finish prompt cached tokens us".split()
)
ORIGINAL = "bfdab9971cdb7d604b8ebc335a7ec6f89c7a98a0163c670510b4fa9cbf1474c6"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def expected(repo, tokenizer=None):
    yield from expected_jobs(requests(repo), tokenizer)


def expected_jobs(jobs, tokenizer=None):
    for name, messages, limit, effort, target in jobs:
        prompt = tokens = None
        if tokenizer is not None:
            ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                reasoning_effort=effort,
                enable_thinking=None,
                return_dict=False,
            )
            prompt = len(ids)
            if target is not None:
                tokens = 1 + len(tokenizer.encode(target, add_special_tokens=False))
        yield (
            name,
            limit,
            effort,
            digest(json.dumps(messages, sort_keys=True)),
            digest(target) if target is not None else None,
            prompt,
            tokens,
        )


def signature(r):
    return (r["answer_sha256"], r["reasoning_sha256"], r["tokens"], r["finish"])


def verify_streams(rows, cases):
    end = 0
    for row, (name, limit, effort, prompt_hash, answer, prompt, tokens) in zip(
        rows, cases, strict=True
    ):
        require(set(row) == ROW, "unexpected record fields")
        require(
            (row["case"], row["limit"], row["effort"], row["prompt_sha256"])
            == (name, limit, effort, prompt_hash),
            "changed prompt or order",
        )
        require(
            all(
                type(row[k]) is int
                for k in ("limit", "cached", "tokens", "prompt", "reasoning_chars")
            ),
            "bad count",
        )
        require(
            row["cached"] == 0 and row["prompt"] > 0 and 1 < row["tokens"] <= limit,
            "inconsistent token accounting",
        )
        if prompt is not None:
            require(prompt == row["prompt"], "different prompt length")
        times = row["us"]
        require(
            isinstance(times, list)
            and len(times) >= 4
            and all(type(t) is int for t in times)
            and times == sorted(times)
            and times[0] >= end
            and times[-1] > times[1],
            "invalid stream timestamps",
        )
        end = times[-1]
        for k in ("answer_sha256", "reasoning_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", row[k]), "invalid response digest")
        require(
            row["reasoning_chars"] >= 0
            and (
                (row["reasoning_chars"] == 0) == (row["reasoning_sha256"] == digest(""))
            ),
            "invalid reasoning length",
        )
        require(row["finish"] in ("stop", "length"), "unfinished response")
        if answer is not None and answer == row["answer_sha256"] and tokens is not None:
            require(tokens == row["tokens"], "incorrect accounting for an exact file")


def verify_rows(rows, cases):
    require(len(rows) == len(cases) == 36, "expected 36 measured streams")
    verify_streams(rows, cases)
    require(sum(r["prompt"] for r in rows[:18]) == 51014, "different input files")
    require(sum(r["prompt"] for r in rows[18:]) == 921, "different new-text inputs")


def rates(rows):
    speeds = [(r["tokens"] - 1) * 1e6 / (r["us"][-1] - r["us"][1]) for r in rows]
    wall = [(r["us"][-1] - r["us"][0]) / 1e6 for r in rows]
    return speeds, wall


def across_orders(rows, baseline, targets):
    """Cross every measured restart with every original restart for each task."""
    launches, extra = divmod(len(rows), 18)
    require(
        1 <= launches <= len(ORDERS)
        and not extra
        and len(rows) == len(baseline) == len(targets),
        "incomplete launch",
    )

    # The client rounds each event to the nearest microsecond. Shorten every
    # original interval by 1 us and lengthen each candidate interval by 1 us.
    # Work in us/token so an original interval of 1 us gives a zero bound.
    def duration(r, adjustment):
        return Fraction(r["us"][-1] - r["us"][1] + adjustment, r["tokens"] - 1)

    worst = []
    identical = correct = 0
    for i in range(18):
        before, after = baseline[i::18], rows[i::18]
        require(
            all(r["case"] == before[0]["case"] for r in before + after),
            "unpaired positions",
        )

        fastest, a = min((duration(r, -1), n) for n, r in enumerate(before, 1))
        slowest, b = max((duration(r, 1), n) for n, r in enumerate(after, 1))
        gain = fastest / slowest
        worst.append((gain, before[0]["case"], a, b))
        if gain >= 10 and len({signature(r) for r in before + after}) == 1:
            identical += 1
            if (
                targets[i]
                and before[0]["answer_sha256"] == targets[i]
                and before[0]["finish"] == "stop"
                and before[0]["reasoning_chars"] == 0
            ):
                correct += 1
    gain, case, original, candidate = min(worst)
    summary = dict(
        comparisons=18 * launches**2,
        minimum_gain=float(gain),
        minimum_fraction=str(gain),
        case=case,
        original_trial=original,
        candidate_trial=candidate,
        tasks_above_10=sum(g >= 10 for g, *_ in worst),
        identical_tasks_above_10=identical,
    )
    if all(targets):
        summary["correct_tasks_above_10"] = correct
    return summary


def paired_launches(rows, baseline):
    """Count each worker order once, using unrounded ratios of medians."""

    def medians(group):
        decode, wall = [], []
        for r in group:
            times = r["us"]
            decode.append(Fraction(r["tokens"] - 1, times[-1] - times[1]))
            wall.append(Fraction(times[-1] - times[0]))
        return median(decode), median(wall)

    def signs(values):
        wins = sum(g > 10 for g in values)
        losses = sum(g < 10 for g in values)
        return dict(
            wins=wins,
            losses=losses,
            ties=len(values) - wins - losses,
            sign_test_p=sign_test(wins, losses),
        )

    speed, wall = [], []
    for i in range(0, len(rows), 18):
        a, b = medians(baseline[i : i + 18])
        c, d = medians(rows[i : i + 18])
        speed.append(c / a)
        wall.append(b / d)
    return dict(
        per_launch=list(map(float, speed)),
        wall_per_launch=list(map(float, wall)),
        decode_vs_10=signs(speed),
        wall_vs_10=signs(wall),
    )


def middle_sum(times):
    """Twice the median, in integer clock units."""
    s = sorted(times)
    return s[(len(s) - 1) // 2] + s[len(s) // 2]


def minimum_phase_gain(fixed, variable, budget):
    """Least common speedup of the variable phase for a 10x median wall gain.

    The budget is twice the original median in microseconds. As a function
    of the reciprocal gain, each request time is a line. The median is
    continuous and monotone. At its first feasible gain a middle line
    (two lines for an even count) must attain the target from above.
    """
    pairs = list(zip(fixed, variable, strict=True))
    require(
        pairs and budget > 0 and min(fixed) >= 0 and min(variable) >= 0,
        "invalid phase durations or budget",
    )

    def feasible(gain):
        n, d = gain.numerator, gain.denominator
        return 10 * middle_sum(n * a + d * b for a, b in pairs) <= n * budget

    if feasible(Fraction(1)):
        return Fraction(1)
    if 10 * middle_sum(fixed) > budget:
        return None
    choices = ((r, r) for r in pairs) if len(pairs) % 2 else combinations(pairs, 2)
    roots = sorted(
        {
            Fraction(10 * (b + d), budget - 10 * (a + c))
            for (a, b), (c, d) in choices
            if 0 < budget - 10 * (a + c) < 10 * (b + d)
        }
    )
    lo, hi = 0, len(roots)
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(roots[mid]):
            hi = mid
        else:
            lo = mid + 1
    return roots[lo] if lo < len(roots) else None


def median_budget(rows, baseline):
    budget = middle_sum(r["us"][-1] - r["us"][0] for r in baseline)
    first = [r["us"][1] - r["us"][0] for r in rows]
    rest = [r["us"][-1] - r["us"][1] for r in rows]

    def required(fixed, variable):
        value = minimum_phase_gain(fixed, variable, budget)
        return None if value is None else str(value)

    return dict(
        target_us=str(Fraction(budget, 20)),
        first_only=required(rest, first),
        after_first_only=required(first, rest),
    )


def wall_budget(rows, baseline):
    """Find the phase speedup needed for a 10x reduction in total time.

    Assume one phase keeps its measured times. If the fixed phase alone
    exhausts the budget, no finite speedup of the other phase can suffice.
    """
    original = sum(r["us"][-1] - r["us"][0] for r in baseline)
    first = sum(r["us"][1] - r["us"][0] for r in rows)
    rest = sum(r["us"][-1] - r["us"][1] for r in rows)

    def required(fixed, variable):
        if 10 * (fixed + variable) <= original:
            return 1.0
        if 10 * fixed >= original:
            return None
        return 10 * variable / (original - 10 * fixed)

    return dict(
        original_us=original,
        through_first_us=first,
        after_first_us=rest,
        pooled_wall_gain=original / (first + rest),
        required_first_phase_gain=required(rest, first),
        required_after_first_gain=required(first, rest),
    )


def summarize(rows, baseline, targets):
    speeds, wall = rates(rows)
    old, old_wall = rates(baseline)
    gains = [x / y for x, y in zip(speeds, old, strict=True)]
    same = [signature(a) == signature(b) for a, b in zip(rows, baseline, strict=True)]
    result = dict(
        count=len(rows),
        across_orders=across_orders(rows, baseline, targets),
        same=sum(same),
        same_answer=sum(
            r["answer_sha256"] == b["answer_sha256"]
            for r, b in zip(rows, baseline, strict=True)
        ),
        same_reasoning=sum(
            r["reasoning_sha256"] == b["reasoning_sha256"]
            for r, b in zip(rows, baseline, strict=True)
        ),
        tokens=sum(r["tokens"] for r in rows),
        median_tps=median(speeds),
        pooled_tps=sum(r["tokens"] - 1 for r in rows)
        * 1e6
        / sum(r["us"][-1] - r["us"][1] for r in rows),
        median_wall=median(wall),
        median_ttft=median((r["us"][1] - r["us"][0]) / 1e6 for r in rows),
        max_pause_ms=max(b - a for r in rows for a, b in pairwise(r["us"][1:])) / 1000,
        gain=median(speeds) / median(old),
        median_pair=median(gains),
        min_pair=min(gains),
        wall_gain=median(old_wall) / median(wall),
        wall_budget=wall_budget(rows, baseline),
        median_budget=median_budget(rows, baseline),
        **paired_launches(rows, baseline),
        above_10=sum(x >= 10 for x in gains),
        matching_above_10=sum(x >= 10 and m for x, m in zip(gains, same, strict=True)),
        wall_above_10=sum(b >= 10 * a for a, b in zip(wall, old_wall, strict=True)),
    )
    if all(targets):
        result["exact"] = sum(
            r["answer_sha256"] == target
            and r["finish"] == "stop"
            and r["reasoning_chars"] == 0
            for r, target in zip(rows, targets, strict=True)
        )
    else:
        result["full_length"] = sum(
            r["finish"] == "length" and r["tokens"] == 384 for r in rows
        )
    return result


def compare(data, cases, candidate=None, *, trials=6):
    require(1 <= trials <= 6 and len(data) == trials, "missing trials")
    groups = {k: [] for k in ORDERS[0]}
    for trial, item in enumerate(data, 1):
        require(
            set(item) == {"trial", "runs"} and item["trial"] == trial, "trial number"
        )
        runs = item["runs"]
        require(
            tuple(r["profile"] for r in runs) == ORDERS[trial - 1],
            "unexpected restart order",
        )
        for run in runs:
            profile = run["profile"]
            require(
                set(run) == {"profile", "worker", "override", "rows"},
                "unexpected worker fields",
            )
            if profile != "original" and candidate is None:
                candidate = run["worker"]
            require(
                re.fullmatch("[a-f0-9]{64}", run["worker"])
                and run["worker"] == (ORIGINAL if profile == "original" else candidate),
                "wrong engine",
            )
            should_override = profile == "fast"
            require(
                (
                    run["override"] == {"match_greedy": False}
                    and run["override"]["match_greedy"] is False
                )
                if should_override
                else run["override"] == {},
                "wrong override",
            )
            verify_rows(run["rows"], cases)
            groups[profile].append(run["rows"])
        require(
            [r["prompt"] for r in runs[0]["rows"]]
            == [r["prompt"] for r in runs[1]["rows"]]
            == [r["prompt"] for r in runs[2]["rows"]],
            "unpaired prompts",
        )
    require(candidate != ORIGINAL, "identical builds")
    result = {}
    for name, start in (("file", 0), ("new_text", 18)):
        rows = {
            k: [r for trial in records for r in trial[start : start + 18]]
            for k, records in groups.items()
        }
        targets = [c[4] for c in cases[start : start + 18]] * trials
        result[name] = {
            k: summarize(rs, rows["original"], targets) for k, rs in rows.items()
        }
    return result


def table(result):
    """Format the balanced comparison. Round lower bounds down for display."""
    lines = [
        "| Workload | Worker | Matched | Files correct | Decode tok/s | Decode gain | Total s | Wall gain | Minimum gain across orders |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, workload in (("file", "Cold edits"), ("new_text", "New text")):
        for profile in ORDERS[0]:
            r = result[name][profile]
            exact = f"{r['exact']}/{r['count']}" if name == "file" else "—"
            bound = Fraction(r["across_orders"]["minimum_fraction"])
            whole, cents = divmod(bound.numerator * 100 // bound.denominator, 100)
            gain = f"{r['gain']:.2f}×"
            wall = f"{r['wall_gain']:.2f}×"
            lower = f"{whole}.{cents:02d}×"
            if profile == "original":
                gain = wall = lower = "—"
            lines.append(
                f"| {workload} | {profile.title()} | {r['same']}/{r['count']} | {exact} | "
                f"{r['median_tps']:,.2f} | {gain} | {r['median_wall']:.3f} | {wall} | {lower} |"
            )
    return "\n".join(lines)


def load(paths):
    data = []
    for path in paths:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
            data.extend(map(json.loads, stream))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument(
        "--table", action="store_true", help="print the Markdown summary"
    )
    parser.add_argument(
        "--candidate", type=Path, help="also verify the tested package source"
    )
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    cases = list(expected(Path(__file__).resolve().parents[2], tokenizer))
    result = compare(
        load(args.inputs),
        cases,
        fingerprint(args.candidate) if args.candidate else None,
    )
    print(
        table(result) if args.table else json.dumps(result, indent=2, allow_nan=False)
    )
