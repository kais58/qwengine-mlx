"""Compare groups of equal-length DFlash2 and alternative proposals."""

from collections import Counter
from statistics import median

import check_rerank as r
from compare_restarts import require


def aggregate(data, engine, methods, validate, *, tokenizer=None, restarts=None):
    require(len(data) == 6, "missing trial")
    base = {tuple(g["task"]): g["readings"]["dflash"] for g in data[0]["groups"]}
    r.references([base[t] for t in r.TASKS], tokenizer, restarts)
    ns = {k: [] for k in methods}
    costs = {k: Counter() for k in methods}
    stats = {k: Counter() for k in methods}
    for n, trial in enumerate(data, 1):
        validate(trial, n, engine)
        elapsed = Counter()
        for group in trial["groups"]:
            task = tuple(group["task"])
            for name, sample in group["readings"].items():
                r.inspect_request(sample, task, base[task])
                events = sample["trace"]
                elapsed[name] += sample["ns"]
                costs[name][task] += sample["ns"]
                stats[name].update(
                    calls=len(events),
                    selected=sample["select_calls"],
                    offered=sum(w - 1 for i, c, w in events),
                    accepted=sum(c - 1 for i, c, w in events),
                    last=events[-1][0],
                    first=sum(c > 1 for i, c, w in events),
                )
        for name, amount in elapsed.items():
            ns[name].append(amount)
    out = {}
    for name in methods:
        wins = [a / b for a, b in zip(ns["dflash"], ns[name], strict=True)]
        out[name] = dict(
            **stats[name],
            rate=36 * r.LIMIT * 1e9 / sum(ns[name]),
            median=median(wins),
            wins=sum(x > 1 for x in wins),
            rates=[6 * r.LIMIT * 1e9 / costs[name][t] for t in r.TASKS],
        )
    return out


def table(data):
    rows = [
        "| Draft | Draft calls | First token right | Accepted guesses | Mean last draft position | Total tok/s | Paired gain | Wins |",
        "| --- |" + " ---: |" * 7,
    ]
    for k, x in data.items():
        rows.append(
            f"| {k} | {x['calls']} | {x['first'] / x['calls']:.1%} | "
            f"{x['accepted']}/{x['offered']} | {x['last'] / 36:.1f} | "
            f"{x['rate']:.2f} | {x['median']:.3f}× | {x['wins']}/6 |"
        )
    return "\n".join(rows)
