"""Check usage, exact input order and digit agreement over the history trials."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from compare_restarts import ORIGINAL, load, require
from restart_suite import fingerprint
from turn_suite import CASES, PROFILES, WAVES, driver, order, tasks

LENGTHS = dict(short=50, five=114, chat=754, handover=3635, calls=382, shortagain=51)
HISTORY = dict(five=89, chat=729, handover=3610)


def validate(run, trial, profile, source, *, check_driver=False):
    require(
        set(run)
        == set("trial profile worker driver inputs_sha256 answers_sha256 rows".split()),
        "unexpected fields",
    )
    require(
        run["trial"] == trial and run["profile"] == profile and run["worker"] == source,
        "wrong build or order",
    )
    require(
        all(
            re.fullmatch("[a-f0-9]{64}", run[k])
            for k in ("worker", "driver", "inputs_sha256", "answers_sha256")
        ),
        "bad digest",
    )
    if check_driver:
        require(run["driver"] == driver(), "driver changed")
    inputs = sha256()
    expected_answers = sha256()
    answers = []
    times = defaultdict(list)
    counts = Counter()
    hits = defaultdict(list)
    for row, (case, kind, index, bodies) in zip(run["rows"], tasks(trial), strict=True):
        fields = set("case kind index ns prompt".split())
        if kind == "reply":
            fields.update(("cached", "correct", "answer_sha256"))
        require(
            set(row) == fields
            and (row["case"], row["kind"], row["index"]) == (case, kind, index),
            "wrong wave",
        )
        require(type(row["ns"]) is int and row["ns"] > 0, "invalid makespan")
        require(
            row["prompt"] == [LENGTHS[case]] * len(bodies)
            and all(type(n) is int for n in row["prompt"]),
            "wrong token count",
        )
        for body, _ in bodies:
            inputs.update(json.dumps(body, sort_keys=True).encode())
        if index:
            times[case, kind].append(row["ns"] / 1e6)
        if kind != "reply":
            continue

        h = row["answer_sha256"]
        raw = json.dumps(bodies[0][1]).encode()
        expected_answers.update(raw)
        expected = sha256(raw).hexdigest()
        require(
            re.fullmatch("[a-f0-9]{64}", h) and row["correct"] is (h == expected),
            "wrong digit grade",
        )
        answers.append(h)
        n = LENGTHS[case]
        hit = row["cached"]
        require(
            type(hit) is int and 0 <= hit < n and (index > 0 or hit == 0),
            "invalid cache count",
        )
        if profile == "history" and index:
            require(hit == HISTORY.get(case, 0), f"unexpected {case} history hit {hit}")
        hits[case].append(hit)
        counts.update(
            requests=1,
            correct=int(row["correct"]),
            prompt=n,
            cached=hit,
            computed=n - hit,
        )
    require(inputs.hexdigest() == run["inputs_sha256"], "changed HTTP inputs")
    require(counts["requests"] == 50 and counts["prompt"] == 46040, "missing work")
    require(
        (expected_answers.hexdigest() == run["answers_sha256"])
        == (counts["correct"] == counts["requests"]),
        "whole answer digest disagrees with individual grades",
    )
    return counts, answers, times, hits


def compare(data, candidate=None, *, check_driver=False, trials=8):
    require(
        len(data) == 4 * trials and len({r["driver"] for r in data}) == 1,
        "incomplete trials or inconsistent driver",
    )
    workers = {"original": ORIGINAL}
    if candidate is not None:
        workers["history"] = candidate
    counts = defaultdict(Counter)
    times = defaultdict(list)
    hits = defaultdict(Counter)
    replies = defaultdict(list)
    i = 0
    for trial in range(1, trials + 1):
        groups = {}
        answer_sets = {}
        for profile in order(trial):
            run = data[i]
            i += 1
            source = workers.setdefault(profile, run["worker"])
            work, ans, clocks, reuse = validate(
                run, trial, profile, source, check_driver=check_driver
            )
            counts[profile].update(work)
            replies[profile].extend(ans)
            digest = run["answers_sha256"]
            require(
                groups.setdefault(digest, ans) == ans
                and answer_sets.setdefault(tuple(ans), digest) == digest,
                "inconsistent answer digests",
            )
            for key, values in clocks.items():
                times[profile, *key].append(median(values))
            for name, v in reuse.items():
                hits[profile, name].update(v[1:])
    require(len(set(workers.values())) == 4, "duplicate builds")
    summary = {}
    for profile in PROFILES:
        stats = dict(counts[profile])
        for base in ("original", "previous", "render"):
            stats["same_" + base] = sum(
                a == b for a, b in zip(replies[base], replies[profile], strict=True)
            )
        cases = {}
        for name, _ in CASES:
            case = {}
            for kind, _, _ in WAVES:
                if kind == "reply" and name == "calls":
                    continue
                ns = times[profile, name, kind]
                require(len(ns) == trials, "missing history waves")
                case[kind] = dict(ms=median(ns), trial_ms=ns)
                for base in ("original", "previous", "render"):
                    ref = times[base, name, kind]
                    case[kind][base] = dict(
                        gain=median(ref) / median(ns),
                        paired=median(x / y for x, y in zip(ref, ns, strict=True)),
                        faster=sum(x > y for x, y in zip(ref, ns, strict=True)),
                    )
            if name != "calls":
                case["warm_cache"] = dict(hits[profile, name])
            cases[name] = case
        summary[profile] = dict(worker=workers[profile], work=stats, cases=cases)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--check-driver", action="store_true")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    source = fingerprint(args.candidate) if args.candidate else None
    print(
        json.dumps(
            compare(load(args.inputs), source, check_driver=args.check_driver),
            indent=2,
            allow_nan=False,
        )
    )
