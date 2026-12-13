"""Compare the forced-prefix experiment in both orders, including task accuracy."""

import json
from statistics import median

from verify import read
from equivalents import CITIES


def response(row):
    return (
        row["status"],
        row.get("text"),
        row.get("finish"),
        row.get("usage"),
        row.get("json_target"),
        row.get("json_match"),
        row.get("tool_calls"),
    )


def load(name):
    entries = read(name)
    data = {r["case"]: r for r in entries}
    assert len(entries) == len(data) == 98
    assert {k for k, r in data.items() if r["status"] == 400} == {
        *(f"schema/invalid/{i}" for i in range(5)),
        "tools/control/undeclared",
    }
    assert sum(r["status"] == 200 for r in entries) == 92
    assert all(r["end"] > r["start"] for r in entries if r["status"] == 200)
    for i, city in enumerate(CITIES):
        for j, function in enumerate(
            (
                "get_weather",
                "lookup_city_local_time",
                "get_hourly_weather_forecast_by_city",
            )
        ):
            r = data[f"prefix/{i}/{j}"]
            assert r["finish"] == "tool_calls"
            (call,) = r["tool_calls"]
            assert call["type"] == "function"
            assert call["function"]["name"] == function
            assert json.loads(call["function"]["arguments"]) == {"city": city}
    return data


def compare():
    rows = [
        load("forced-" + label)
        for label in ("before-1", "after-1", "after-2", "before-2")
    ]
    for run in rows[1:]:
        assert run.keys() == rows[0].keys()
        for k, r in run.items():
            assert response(r) == response(rows[0][k]), k
    print("98 matching responses in each run, 18 correct single-client calls")
    for prefix in (
        "prefix/",
        "tools/forced/named/",
        "tools/forced/required/",
        "tiles/",
        "schema/shape/",
        "schema/semantic/off/",
        "schema/semantic/high/",
    ):
        groups = [
            [
                1000 * (r["end"] - r["start"])
                for k, r in g.items()
                if k.startswith(prefix) and r["status"] == 200
            ]
            for g in rows
        ]
        before, after = groups[0] + groups[3], groups[1] + groups[2]
        print(
            prefix,
            len(groups[0]),
            "ms",
            [round(median(g), 2) for g in groups],
            "combined",
            round(median(before), 2),
            round(median(after), 2),
            "gain",
            round(median(before) / median(after), 4),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    compare()
