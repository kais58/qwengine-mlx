"""Check eight paired restarts of the public client and summarize MLX rates."""

import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_restarts import ORIGINAL, load  # noqa: E402
from restart_suite import fingerprint  # noqa: E402
from spark_suite import CASES, CLIENT, invoke, order  # noqa: E402
from stream_checks import require  # noqa: E402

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


def check_response(row):
    for key, count in (("answer", "visible_chars"), ("reasoning", "reasoning_chars")):
        n = row[count]
        require(
            type(n) is int
            and n >= 0
            and (n == 0) == (row[key] == sha256(b"").hexdigest()),
            "text length or digest",
        )
    if row["finish"] == "tool_calls":
        require(row["tools"] != sha256(b"[]").hexdigest(), "missing function")
    if row.get("seattle"):
        require(row["finish"] == "tool_calls", "missing weather call")


def check_summary(run):
    s = run["summary"]
    rows = run["rows"]
    require(
        s["c1_think"]["reasoning_len"] == rows[3]["reasoning_chars"]
        and s["long_cold"]["prompt_tokens"] == rows[-4]["prompt"]
        and (not rows[-4]["numbers"] or s["long_cold"]["needle_ok"])
        and (not rows[-1]["seattle"] or s["tool_call_ok"]),
        "client summary disagrees with stream",
    )
    for n in (2, 4):
        group = s[f"c{n}_nothink"]
        require(
            round(median(group["per_stream"]), 2) == group["per_stream_median"],
            "concurrent stream median",
        )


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
            and all(
                re.fullmatch("[0-9a-f]{64}", r[k])
                for k in ("request", "answer", "reasoning", "tools")
            ),
            "unexpected stream " + name,
        )
        check_response(r)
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
    cache = Counter()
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
            check_summary(run)
            cold, follow, wrapper, tool = run["rows"][-4:]
            g = grades.setdefault(key, Counter())
            for name, row in (("cold", cold), ("followup", follow)):
                g[name] += int(row["numbers"])
            g["placeholder"] += int(wrapper["placeholder"])
            g["lock"] += int(wrapper["mentions_lock"])
            g["wrapper limit"] += int(wrapper["finish"] == "length")
            g["weather"] += int(tool["seattle"])
            g["cold limit"] += int(cold["finish"] == "length")
            g["followup limit"] += int(follow["finish"] == "length")
            g["substring"] += int(run["summary"]["long_cold"]["needle_ok"])
            for name, row in (("followup", follow), ("wrapper", wrapper)):
                cache[(key, name, row["cached"])] += 1
            for row in run["rows"]:
                if row["case"] not in ("followup", "wrapper"):
                    g["other cache hits"] += int(row["cached"] != 0)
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
    print("cached tokens", dict(cache))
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
