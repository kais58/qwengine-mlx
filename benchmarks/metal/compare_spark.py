"""Check eight paired restarts of the public client and summarize MLX rates."""

import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import re
from statistics import median

from compare_restarts import ORIGINAL, load
from restart_suite import fingerprint
from spark_suite import CASES, CLIENT, invoke, order
from stream_checks import require

REQUESTS = "46b2c2d05925b0a6d7cba5e1e9eff592099bf233e163f626a39ab5c9ffcbf7d3"
COUNTS = (46, 73, 73, 72, 72, *([71] * 6), 43135, 43174, 43222, 172)
LIMITS = (32, *([512] * 10), 384, 256, 256, 128)
SAME = ("answer", "reasoning", "tools", "finish", "tokens")
EXTRA = {
    "cold": {"numbers"},
    "followup": {"numbers"},
    "wrapper": {"placeholder", "mentions_lock"},
    "weather": {"seattle"},
}


def check_rows(rows):
    for r, name, count, limit in zip(rows, CASES, COUNTS, LIMITS, strict=True):
        extra = EXTRA.get(name, set())
        require(
            set(r)
            == {
                "case",
                "request",
                "answer",
                "reasoning",
                "tools",
                "reasoning_chars",
                "visible_chars",
                "finish",
                "prompt",
                "cached",
                "tokens",
            }
            | extra
            and all(type(r[k]) is bool for k in extra)
            and r["case"] == name
            and r["prompt"] == count
            and 0 <= r["cached"] < count
            and 0 < r["tokens"] <= limit
            and r["finish"] in ("stop", "length", "tool_calls")
            and (r["finish"] != "length" or r["tokens"] == limit)
            and r["visible_chars"] >= 0
            and r["reasoning_chars"] >= 0
            and all(
                re.fullmatch("[0-9a-f]{64}", r[k])
                for k in ("request", "answer", "reasoning", "tools")
            ),
            "unexpected stream " + name,
        )
        if limit == 512:
            require(
                r["tokens"] == 512 and r["finish"] == "length",
                "incomplete short request",
            )
            require(
                (r["reasoning_chars"] > 0) == name.startswith("low-"),
                "reasoning mismatch",
            )
        if name == "cold":
            require(r["cached"] == 0, "retrieval was warm")


def metrics(run):
    s = run["summary"]
    rates = []
    for k in ("c1_nothink", "c1_think"):
        m = s[k]
        require(
            len(m["runs"]) == 2
            and min(m["runs"]) > 0
            and round(median(m["runs"]), 2) == m["median_tps"],
            "client median",
        )
        rates.append(m["median_tps"])
    for n in (2, 4):
        m = s[f"c{n}_nothink"]
        rate = m["agg_tps"]
        wall = m["wall_s"]
        # The public script rounds rates to hundredths and seconds to milliseconds.
        require(
            m["n"] == len(m["per_stream"]) == n
            and m["total_tokens"] == n * 512
            and wall > 0
            and (rate - 0.005) * (wall - 0.0005)
            <= m["total_tokens"]
            <= (rate + 0.005) * (wall + 0.0005),
            "aggregate throughput",
        )
        rates.append(rate)
    cold = s["long_cold"]
    require(cold["prompt_tokens"] == 43135, "cold size")
    rates.extend([cold["ttft_s"], *(r["ttft_s"] for r in s["long_warm"])])
    require(
        len(rates) == 7 and all(math.isfinite(x) and x > 0 for x in rates),
        "invalid rates",
    )
    return rates


def check(data, candidate=None, client=None):
    require(len(data) == 8, "need eight trials")
    builds = {
        "original": ORIGINAL,
        "matching": fingerprint(candidate) if candidate else None,
    }
    queries = sha256()
    stats, grades, same = [], {}, Counter()
    for i, pair in enumerate(data, 1):
        a, b = pair["runs"]
        require(
            pair["trial"] == i
            and pair["client"] == CLIENT
            and (a["profile"], b["profile"]) == order(i),
            "client or order",
        )
        if i % 2 == 0:
            a, b = b, a
        if builds["matching"] is None:
            builds["matching"] = b["worker"]
        for run in (a, b):
            key = run["profile"]
            require(
                run["worker"] == builds[key]
                and re.fullmatch("[0-9a-f]{64}", run["worker"]),
                "worker changed",
            )
            check_rows(run["rows"])
            cold, follow, wrapper, tool = run["rows"][-4:]
            g = grades.setdefault(key, Counter())
            for name, row in (("cold", cold), ("followup", follow)):
                g[name] += int(row["numbers"])
            g["placeholder"] += int(wrapper["placeholder"])
            g["lock"] += int(wrapper["mentions_lock"])
            g["wrapper limit"] += int(wrapper["finish"] == "length")
            g["weather"] += int(tool["seattle"])
        stats.append((metrics(a), metrics(b)))
        if client:
            bodies = invoke(client, i)[1]
            require(
                [sha256(raw).hexdigest() for raw, _ in bodies]
                == [r["request"] for r in a["rows"]],
                "different client inputs",
            )
        for x, y in zip(a["rows"], b["rows"], strict=True):
            require(x["request"] == y["request"], "unpaired request")
            queries.update(bytes.fromhex(x["request"]))
            same[x["case"]] += int(all(x[k] == y[k] for k in SAME))
    require(
        builds["matching"] != ORIGINAL and queries.hexdigest() == REQUESTS,
        "engine or input mismatch",
    )
    print("same replies", sum(same.values()), "/ 120", dict(same))
    print("checks", grades)
    for j, label in enumerate(
        ("off", "low", "two", "four", "cold s", "followup s", "wrapper s")
    ):
        old, new = zip(*[(x[j], y[j]) for x, y in stats])
        delta = median((y / x - 1) * 100 for x, y in zip(old, new))
        print(
            label,
            round(median(old), 4),
            round(median(new), 4),
            f"paired {delta:+.2f}%",
            sum((b > a if j < 4 else b < a) for a, b in zip(old, new)),
            "wins",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--candidate", type=Path)
    p.add_argument(
        "--client", type=Path, help="also regenerate all 120 request bodies offline"
    )
    args = p.parse_args()
    check(load(args.inputs), args.candidate, args.client)
