"""Recheck normal service responses and the separate constrained benchmark."""

import argparse
import json
from pathlib import Path

from verify import HERE, read

from compare_speed import check_edits, read as streams, report
from summarize import summarize

ORIGINAL = HERE.parent / "2026-12-12-studio"


def service(checkpoint):
    base = streams([ORIGINAL / "live-before.jsonl.gz"], require_checked=True)
    assert len(base) == 4
    for name in ("proxy-matching", "proxy-override"):
        data = read(name)
        assert len(data) == len({r["case"] for r in data}) == 24
        assert all(r["status"] == 200 for r in data)
        aliases = [r for r in data if r["case"].startswith("smoke/")]
        assert {r["case"] for r in aliases} == {"smoke/qwen4", "smoke/fast"}
        assert all(
            r["stream_checked"] and r["finish"] == "stop" and r["text"].strip() == "12"
            for r in aliases
        )
        calls = [r for r in data if r["case"].startswith(("paired-tools/", "tools/"))]
        assert (
            len(calls) == 18 and sum(bool(r.get("stream_checked")) for r in calls) == 9
        )
        tools = summarize(calls)
        for city in ("tokyo", "weather"):
            group = tools["paired_tools"][city]
            assert group["checked_streams"] == 3
            assert group["total"] == group["correct"] == 6
        trial = tools["tools"][6]
        assert trial["total"] == 6
        print(name, "12/12 explicit tools,", trial["correct"], "/6 trial calls")
        current = streams([HERE / f"{name}.jsonl.gz"], require_checked=True)
        if checkpoint:
            check_edits(current, checkpoint)
        result = report(base, current)
        assert result["groups"]["cold_edits"]["identical"] == 1
        if name == "proxy-matching":
            assert not result["changed"]
        for kind in ("cold_edits", "open"):
            r = result["groups"][kind]
            print(
                name,
                kind,
                r["identical"],
                "identical",
                r["after"],
                "decode gain",
                round(r["decode_speedup"], 2),
                "wall gain",
                round(r["request_speedup"], 2),
            )
    restored = streams([HERE / "proxy-restored.jsonl.gz"], require_checked=True)
    assert set(restored) == {"decode/code/off/0", "decode/json/off/0"}
    assert not report({k: base[k] for k in restored}, restored)["changed"]
    print("Both following requests matched the original replies")


def constrained():
    previous = {}
    for label in ("schema-before", "schema-after"):
        rows = read(label)
        assert len(rows) == len({r["case"] for r in rows}) == 80
        rejected = {r["case"] for r in rows if r["status"] == 400}
        assert rejected == {
            *(f"schema/invalid/{i}" for i in range(5)),
            "tools/control/undeclared",
        }
        ok = [r for r in rows if r["status"] == 200]
        assert len(ok) == 74
        failures = set()
        for r in ok:
            name = r["case"]
            fields = ("text", "finish", "usage", "tool_calls", "json_target")
            identity = [r.get(k) for k in fields]
            assert previous.setdefault(name, identity) == identity
            if r["finish"] == "tool_calls":
                assert len(r["tool_calls"]) == 1
                json.loads(r["tool_calls"][0]["function"]["arguments"])
                continue
            assert r["finish"] == "stop" and r["stream_checked"]
            value = json.loads(r["text"])
            if name.startswith("tiles/"):
                assert len(value) == 64 and set(value) <= {1, 2, 3, 4}
            if "json_target" in r:
                assert r["json_match"] == (value == r["json_target"])
                if not r["json_match"]:
                    failures.add(name)
        assert len(previous) == 74
        assert sum(r["finish"] == "tool_calls" for r in ok) == 13
        assert sum("json_target" in r for r in ok) == 28
        assert failures == {"schema/semantic/off/10", "schema/semantic/high/10"}
        print(label, "74 complete, 6 expected rejections, 26/28 expected values")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-edits", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    constrained()
    service(args.check_edits)
