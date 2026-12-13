"""Recompute the paired request metrics, trace checks and certified byte bounds."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from check_bound import check  # noqa: E402
from check_blocks import CASES  # noqa: E402
import check_greedy  # noqa: E402
import verify_schedule  # noqa: E402
from compare_speed import check_edits, decode, metrics, read, report, wall  # noqa: E402
from edit_suite import digest, edit_case  # noqa: E402
from summarize import budget_check, cached, summarize, ttft  # noqa: E402
from traffic import analyze  # noqa: E402


def path(name):
    return HERE / (name + ".jsonl.gz")


def load(name):
    with gzip.open(path(name), "rt") as f:
        rows = list(map(json.loads, f))
    assert all(row["status"] == 200 and not row.get("error") for row in rows)
    for r in rows:
        case = r["case"]
        usage = r["usage"]
        assert (
            usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        )
        assert 0 < usage["completion_tokens"] <= r["limit"]
        times = [r["start"], *r["events"], r["end"]]
        assert times == sorted(times) and wall(r) > 0
        stream = not case.startswith("smoke/tools/")
        if case.startswith(("tools/", "paired-tools/", "parallel/")):
            stream = int(case.split("/")[-1]) % 2 == 1
        assert r.get("stream_checked", False) is stream, (name, case)
    result = {row["case"]: row for row in rows}
    assert len(result) == len(rows)
    return result


def data(name):
    return json.loads((HERE / (name + ".json")).read_text())


def speed(title, before, after, group):
    result = report(before, after)["groups"][group]
    a, b = result["before"], result["after"]
    print(
        f"{title:22s} n={result['requests']:2d}  equal={result['identical']:2d}  "
        f"{a['median_decode_tps']:7.2f} -> {b['median_decode_tps']:7.2f} tok/s  "
        f"{result['decode_speedup']:5.2f}x decode  {result['request_speedup']:5.2f}x wall"
    )
    return result


def audit(tag, rows):
    records = data(tag + "-audit")
    audits = {r["audit"]: r for r in records if "audit" in r}
    trace = {r["case"]: r for r in records if "case" in r}
    assert trace.keys() == audits.keys() and len(trace) == 6
    with np.load(HERE / (tag + "-routes.npz"), allow_pickle=False) as routes:
        for name, record in trace.items():
            assert routes[name].shape == (record["rows"], 40, 8)
            for i in range(3):
                row = rows["decode/" + name.replace("_", "/") + f"/{i}"]
                assert (
                    hashlib.sha256(row["text"].encode()).hexdigest()
                    == record["text_sha256"]
                )
                assert row["reasoning_sha256"] == record["reasoning_sha256"]
                assert row["finish"] == record["finish"]
                assert (
                    row["usage"]["completion_tokens"]
                    == record["completion_tokens"]
                    == 384
                )
            score = audits[name]
            assert score["identical"] == 384 - len(score["differences"])
            assert score["ties"] == sum(n == 0 for _, _, n in score["differences"])
            if tag in ("verified", "precision"):
                rounds = routes[name + "_rounds"]
                assert rounds.shape == (record["rounds"], 2)
                assert tuple(rounds.sum(axis=0)) == (record["rows"], 384)
                (replay,) = (r for r in records if r.get("replay") == name)
                assert (
                    replay["discarded"] == record["rows"] - 384
                    and replay["identical"] == 384
                )
    matches = sum(r["identical"] for r in audits.values())
    ties = sum(r["ties"] for r in audits.values())
    if tag in ("ordinary", "precision"):
        assert matches == 2304
    print(f"{tag} single-row choices {matches}/2304, {ties} ties among disagreements")


def neural_charge(prefix, routes, agreements, head):
    # Read each source weight once for a fresh dense forecast. The five
    # decoder blocks include Q/K/V, O, two conv projections and gate/up/down.
    q8_params = 2048 * (10240 + 5 * (2560 + 2048 + 2 * 512 + 3 * 6144))
    q8 = (q8_params // 64) * (64 + 4)
    assert head == (2048 * 248320 // 64) * (32 + 4)
    label = "precision" if prefix else "verified"
    entries = [x for x in data(label + "-audit") if "case" in x]
    assert len(entries) == 6
    with (
        np.load(routes, allow_pickle=False) as trace,
        np.load(agreements, allow_pickle=False) as caps,
    ):
        assert {e["case"] for e in entries} == set(caps)
        for entry in entries:
            key = entry["case"]
            assert entry["draft_weights"] == {"q8": q8, "q4": head}
            # Every observed prompt lookup must be available at zero cost.
            allowed = caps[key][:, -1]
            known = dict(entry["lookups"])
            assert len(known) == len(entry["lookups"])
            i = 0
            for width, kept in trace[key + "_rounds"].tolist():
                if i in known:
                    assert known.pop(i) == kept <= allowed[i]
                else:
                    assert width <= 8
                i += kept
            assert i == 384 and not known
    return q8 + head


def bounds(prefix=""):
    inventory = data("weights")
    routes = HERE / (prefix + "routes.npz" if prefix else "verified-routes.npz")
    agreements = HERE / (prefix + "agreement.npz")
    byte_counts = {}
    payload = neural_charge(prefix, routes, agreements, inventory["dense"]["lm_head"])
    for name, limits in (
        ("unrestricted", None),
        ("predictions", agreements),
        ("streaming", agreements),
        ("drafter", agreements),
    ):
        proof = data(prefix + name)
        costs = check(
            proof,
            inventory,
            routes,
            limits,
            draft_bytes=payload if name == "drafter" else 0,
        )
        streaming = name in ("streaming", "drafter")
        assert proof["free_start"] == (8 if streaming else 0)
        n = 383 if streaming else 384
        assert set(costs) == (
            {(384, c) for c in (0, 128, 256)}
            if limits
            else {(w, c) for w in (1, 4, 5, 6, 8, 16) for c in (0, 128)}
        )
        for (width, credit), sizes in sorted(costs.items()):
            assert len(sizes) == 6
            total = sum(sizes.values())
            if credit == 0 and (name, width) in (
                ("unrestricted", 1),
                ("predictions", 384),
            ):
                key = "serial" if width == 1 else "oracle"
                blocks = sum(
                    len(p["witness"])
                    for p in proof["bounds"]
                    if p["width"] == width and p["credit_mib"] == credit
                )
                byte_counts[key] = blocks, total
            pooled = 546e9 * n * len(sizes) / total
            typical = median(546e9 * n / s for s in sizes.values())
            print(
                f"{name:12s} W={width:3d} credit={credit:3d} MiB  {total:16,d} bytes  {pooled:8.3f} pooled  {typical:8.3f} median"
            )
            if streaming and credit == 256:
                optimistic = median(600e9 * n / s for s in sizes.values())
                print(
                    "At 600 GB/s with separate 256 MiB credits",
                    round(optimistic, 3),
                    "median",
                )
    with np.load(routes, allow_pickle=False) as z:
        replay = analyze(inventory, z, 546, [0], [1])
    actual = replay["credit_MiB_per_block"][0]["observed_schedule"]
    assert sum(s["kept"] for s in actual["cases"].values()) == 2304
    print(
        "Recorded schedule including rejected rows", actual["pooled_upper_tps"], "tok/s"
    )
    byte_counts["recorded"] = (
        sum(s["rounds"] for s in actual["cases"].values()),
        sum(s["all_bytes"] for s in actual["cases"].values()),
    )
    if prefix:
        return
    readings = data("traffic-read")
    assert readings["routes_sha256"] == hashlib.sha256(routes.read_bytes()).hexdigest()
    assert (
        readings["certificate_sha256"]
        == hashlib.sha256((HERE / "predictions.json").read_bytes()).hexdigest()
    )
    assert readings["measurements"].keys() == byte_counts.keys()
    for tag, row in readings["measurements"].items():
        assert (row["passes"], row["bytes"]) == byte_counts[tag]
        elapsed = row["seconds"]
        assert len(elapsed) == 3 and all(0 < t < 60 for t in elapsed)
        rate = median(2304 / t for t in elapsed)
        assert rate == row["median_synthetic_rows_s"]
        assert row["median_GB_s"] == median(row["bytes"] / t / 1e9 for t in elapsed)
        print(f"{tag} read only {row['median_GB_s']:.3f} GB/s, {rate:.3f} rows/s")


def supplementary(before, verified):
    switches = load("switch")
    assert len(switches) == 18
    for name, row in switches.items():
        mode, key = name.split("/", 1)
        ref = before if mode == "off" else verified
        assert mode in ("auto", "off", "again")
        target = ref[f"decode/{key}/0"]
        for field in ("text", "reasoning_sha256", "finish", "limit", "effort"):
            assert row[field] == target[field]
        assert row["usage"]["completion_tokens"] == 384
    a, b = load("checks-before"), load("checks-verified")
    assert len(a) == 72 and a.keys() == b.keys()
    for label, rows in (("before", a), ("after", b)):
        branches = [r for k, r in rows.items() if k.startswith("branches/")]
        sessions = [r for k, r in rows.items() if k.startswith("sessions/")]
        assert len(branches) == len(sessions) == 16
        for r in branches + sessions:
            assert all(key.lower() in r["text"].lower() for key in r["expected"])
        reused = [r for r in branches if int(r["case"].split("/")[-1]) >= 2]
        formatting = sum(
            r["text"].strip().splitlines() == r["expected"] for r in branches
        )
        semantic = sum(r.get("json_match", False) for r in rows.values())
        assert len([r for r in rows if r.startswith("plain-json/")]) == 13
        assert len(reused) == 12 and formatting == 5 and semantic == 9
        for i in range(4):
            (call,) = rows[f"smoke/tools/{i}"]["tool_calls"]
            function = call["function"]
            assert function["name"] == "get_weather"
            assert json.loads(function["arguments"]) == {"city": "Oslo"}
        for limit in (0, 1, 9, 27):
            row = rows[f"budget/exit/{limit}"]
            assert (
                row["reasoning_tokens_reencoded"] <= limit
                and row["text"].strip() == "42"
            )
        for limit in (1, 2, 7):
            row = rows[f"budget/tiny/{limit}"]
            assert row["text"] and 0 < row["usage"]["completion_tokens"] <= limit
        _, expected = edit_case(64, 71, "rename")
        assert rows["smoke/afterCancel"]["text"].strip() == expected
        assert (
            rows["smoke/stop"]["text"].rstrip() == expected.split('"R0025"')[0].rstrip()
        )
        for temp in (0.2, 0.7):
            _, expected = edit_case(64, 97, "rename")
            assert rows[f"sampling/edits/{temp}"]["text"].strip() == expected
        print(
            label,
            "12 branch follow-ups",
            round(median(map(wall, reused)), 3),
            "s wall,",
            round(median(map(ttft, reused)), 3),
            "s to first output,",
            median(map(cached, reused)),
            "cached tokens,",
            formatting,
            "/16 exact format,",
            semantic,
            "/13 plain JSON",
        )
    assert all(a[k]["text"] == b[k]["text"] for k in a if k.startswith("branches/"))
    paragraph_misses = {}
    original = {}
    for name in ("complete-before", "complete-verified", "complete-precision"):
        rows = load(name)
        assert len(rows) == 6
        extended = load(name.replace("complete-", "extended-"))["extended/code/high"]
        assert extended["finish"] == "stop" and extended["limit"] == 16384
        assert extended["text"].startswith(rows["complete/code/high"]["text"])
        assert (
            extended["reasoning_sha256"]
            == rows["complete/code/high"]["reasoning_sha256"]
        )
        assert (
            extended["reasoning_chars"] == rows["complete/code/high"]["reasoning_chars"]
        )
        rows["extended/code/high"] = extended
        if name == "complete-before":
            original = rows
        assert rows.keys() == original.keys()
        if name == "complete-precision":
            for key, row in rows.items():
                ref = original[key]
                for field in (
                    "finish",
                    "limit",
                    "effort",
                    "text",
                    "reasoning_chars",
                    "reasoning_sha256",
                ):
                    assert row[field] == ref[field], (key, field)
                for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    assert row["usage"][field] == ref["usage"][field], (key, field)
        print(
            name,
            "n =",
            len(rows),
            "tokens",
            sum(r["usage"]["completion_tokens"] for r in rows.values()),
            "total seconds",
            round(sum(map(wall, rows.values())), 2),
            "median tok/s",
            round(median(map(decode, rows.values())), 3),
        )
        for k, r in rows.items():
            truncated = k == "complete/code/high"
            assert r["finish"] == ("length" if truncated else "stop")
            quality = budget_check(k.split("/")[1], r["text"])
            if "/code/" in k:
                assert quality["syntax_ok"] and quality["test_functions"] > 0
            if "/prose/" in k:
                n = quality["prose_paragraphs_20plus_words"]
                if n != 8:
                    paragraph_misses[name, k] = n
            if "/json/" in k:
                assert quality["valid_after_removing_fence"]
            print(
                name,
                k,
                r["usage"]["completion_tokens"],
                r["finish"],
                round(wall(r), 2),
                quality,
            )

    assert paragraph_misses == {("complete-verified", "complete/prose/high"): 16}
    print("Missed eight-paragraph instruction", paragraph_misses)


def tools(tag):
    rows = load(tag)
    assert len(rows) == 18
    result = summarize(list(rows.values()))
    for name in ("weather", "tokyo"):
        group = result["paired_tools"][name]
        assert group["total"] == group["correct"] == 6 and group["checked_streams"] == 3
    older = result["tools"][6]
    assert older["total"] == 6
    print(
        f"{tag:22s} explicit weather 12/12, trial prompts {older['correct']}/6, 9 checked streams"
    )


def parallel_calls():
    rows = load("parallel")
    expected = {
        "weather": [
            ("get_weather", {"city": "Lima"}),
            ("get_weather", {"city": "Oslo"}),
        ],
        "mixed": [
            ("get_weather", {"city": "Lima"}),
            ("get_schedule", {"station_id": 175}),
        ],
        "pair": [
            ("get_schedule", {"station_id": 175}),
            ("get_schedule", {"station_id": 92}),
        ],
    }
    assert len(rows) == 6
    for label, calls in expected.items():
        for stream in range(2):
            record = rows[f"parallel/{label}/{stream}"]
            assert record["finish"] == "tool_calls"
            actual = [tc["function"] for tc in record["tool_calls"]]
            assert [(tc["name"], json.loads(tc["arguments"])) for tc in actual] == calls
    print("Parallel functions 12/12, with 3 complete streams")


def precision_checks(before):
    rows = read([path("precision")], require_checked=True)
    assert len(rows) == 18
    assert (
        speed("precision", {k: before[k] for k in rows}, rows, "open")["identical"]
        == 18
    )
    audit("precision", rows)
    blocks = data("blocks")
    for row, (offset, width), keep in zip(
        blocks, CASES * 2, [w for _, w in CASES] + [1, 4, 2, 3, 5, 7], strict=True
    ):
        assert row == dict(
            offset=offset,
            width=width,
            keep=keep,
            logits=keep * 248320,
            different=0,
            identical_state_arrays=102,
        )
    print("Block logits", sum(row["logits"] for row in blocks), "all matched")
    with (
        np.load(HERE / "ordinary-routes.npz", allow_pickle=False) as ref,
        np.load(HERE / "precision-routes.npz", allow_pickle=False) as actual,
    ):
        for name in ref.files:
            start = 0
            used = []
            for width, keep in actual[name + "_rounds"]:
                used.append(actual[name][start : start + int(keep)])
                start += int(width)
            assert start == len(actual[name])
            assert np.array_equal(np.concatenate(used), ref[name])
    print(
        "Precision routes match the original single-row routes at all 2,304 positions"
    )
    greedy_answers("greedy", (1, 2), ("ordinary", "verified", "precision"))
    greedy_answers("hold", (3, 4), ("ordinary", "fixed", "adaptive"))


def greedy_answers(group, trials, modes):
    answers = {}
    for name in modes:
        with gzip.open(path(group + "-" + name), "rt") as handle:
            runs = list(map(json.loads, handle))
        for trial in trials:
            subset = [r for r in runs if r["trial"] == trial]
            check_greedy.validate(
                subset, trial, speculative=name != "ordinary", legacy=True
            )
            if name == "ordinary":
                answers[trial] = subset
            elif name != "verified":
                check_greedy.compare(answers[trial], subset, trial, legacy=True)
            rate = median(
                (r["tokens"] - 1) / (r["elapsed_s"] - r["first_s"]) for r in subset
            )
            matches = sum(
                a["text"] == b["text"]
                for a, b in zip(answers[trial], subset, strict=True)
            )
            print(
                f"Greedy trial {trial} {name}: {matches}/9 identical, {rate:.2f} tok/s"
            )
        assert len(runs) == 18
        blocked = sum(r["work"]["draft_rows"] for r in runs)
        hits = sum(r["work"]["draft_accepted"] for r in runs)
        elapsed = sum(r["elapsed_s"] - r["first_s"] for r in runs)
        tokens = sum(r["tokens"] - 1 for r in runs)
        print(
            f"{group} {name}: {hits}/{blocked} draft hits, {tokens / elapsed:.2f} pooled tok/s"
        )


def sampled(tag):
    rows = load(tag)
    assert set(rows) == {
        f"sampling/{edit}/128/{seed}"
        for edit in ("rename", "update")
        for seed in (126, 127)
    }
    hits = 0
    for key, row in rows.items():
        _, edit, n, seed = key.split("/")
        _, expected = edit_case(int(n), int(seed), edit)
        assert (row["temperature"], row["top_p"]) == (0.7, 0.95)
        assert row["expected_sha256"] == digest(expected)
        assert row["actual_sha256"] == digest(row["text"].strip())
        assert row["correct"] == (row["text"].strip() == expected)
        assert cached(row) == 0 and row["limit"] == 4352
        hits += row["correct"] and row["finish"] == "stop"
    stats = metrics(list(rows.values()))
    print(
        f"{tag:22s} {hits}/4 correct  {stats['median_decode_tps']:7.2f} tok/s  {stats['median_seconds']:.3f} s"
    )
    return rows


def multi_user():
    state = data("batch")
    assert state["before"] == state["after"]
    cases = [(2, 47), (5, 83), (8, 127), (32, 61), (3, 2050)]
    for (size, context), item in zip(cases, state["after"], strict=True):
        assert item["batch"] == size and item["length"] == context
        rows = 4 * size - 2 * (size > 2)
        assert item["logits"] == rows * 248320
        assert item["state_arrays"] > 0
        for name in ["state_sha256", "logits_sha256"]:
            assert len(bytes.fromhex(item[name])) == 32
    print("Matched merged batches", sum(x["logits"] for x in state["after"]), "logits")
    before, after = load("distinct-before"), load("distinct-after")
    sizes = (1, 8, 32, 64, 96)
    keys = {f"distinct/{size}/{i}" for size in sizes for i in range(size)}
    assert before.keys() == after.keys() == keys
    for key in keys:
        x, y = before[key], after[key]
        assert x["usage"]["prompt_tokens"] == y["usage"]["prompt_tokens"]
        for row in (x, y):
            assert row["usage"]["completion_tokens"] == row["limit"] == 128
            assert row["text"] and row["finish"] == "length" and cached(row) == 0
    for size in sizes:
        for mode, rows in (("before", before), ("after", after)):
            wave = [rows[f"distinct/{size}/{i}"] for i in range(size)]
            assert max(x["start"] for x in wave) < min(x["end"] for x in wave)
            span = max(x["end"] for x in wave) - min(x["start"] for x in wave)
            unique = len({x["text"] for x in wave})
            print(
                "Concurrent",
                size,
                mode,
                unique,
                "distinct answers",
                round(size * 128 / span, 2),
                "tokens/s including queueing",
                round(median(map(decode, wave)), 2),
                "median per stream",
            )


def additional_runs(checkpoint):
    for tag in ("before", "ordinary", "verified", "precision"):
        tools("tools-" + tag)
    parallel_calls()
    for tag in (
        "sampled-before",
        "sampled-verified",
        "nucleus-plain",
        "nucleus-full",
        "nucleus-smart",
        "nucleus-audit",
    ):
        sampled(tag)
    sizes = data("nucleus-audit")["block_rows_and_native_rows"]
    assert all(size >= 32 and 0 <= ambiguous <= size for size, ambiguous in sizes)
    assert list(map(sum, zip(*sizes))) == [12306, 13]
    first, combined, serial = [
        read([path(name)])
        for name in ("control-first", "combined-first", "ordinary-first")
    ]
    assert len(first) == len(combined) == 66 and len(serial) == 24
    for group in ("cold_edits", "revision", "open", "context"):
        speed("first " + group, first, combined, group)
    original = {k: first[k] for k in serial}
    assert speed("first ordinary", original, serial, "open")["identical"] == 18
    live = []
    for tag in ("before", "precision", "after"):
        aliases = load("live-alias-" + tag)
        assert set(aliases) == {"smoke/qwen4", "smoke/fast"}
        assert all(
            r["text"].strip() == "12" and r["finish"] == "stop"
            for r in aliases.values()
        )
        tools("live-tools-" + tag)
        live.append(read([path("live-" + tag)], require_checked=True))
    for name, rows in zip(("default", "fast override"), live[1:], strict=True):
        assert (
            speed("service edit " + name, live[0], rows, "cold_edits")["identical"] == 1
        )
        new_text = speed("service new text " + name, live[0], rows, "open")
        assert new_text["requests"] == 3
        if name == "default":
            assert new_text["identical"] == 3
    restored = read([path("live-restored")], require_checked=True)
    original = {k: live[0][k] for k in restored}
    assert speed("default after override", original, restored, "open")["identical"] == 2
    if checkpoint:
        for rows in [first, combined, *live]:
            check_edits(rows, checkpoint)


def main(checkpoint):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    original, ordinary, verified = [
        read([path(s)], require_checked=True)
        for s in ("before", "ordinary", "verified")
    ]
    assert len(original) == 24
    for tag, candidate in (("ordinary", ordinary), ("verified", verified)):
        result = speed(tag, original, candidate, "open")
        assert result["requests"] == 18 and result["identical"] == (
            18 if tag == "ordinary" else 0
        )
        assert speed(tag + " context", original, candidate, "context")["identical"] == 6
        audit(tag, candidate)
    a, b = [
        read([path("edits-" + s)], require_checked=True) for s in ("before", "verified")
    ]
    assert len(a) == 42
    cold = speed("cold edits", a, b, "cold_edits")
    assert cold["decode_at_least_10x"] == cold["identical"] == 18
    for group in (
        "source",
        "generated",
        "source_repeats",
        "revision",
        "revision_followup",
    ):
        result = speed(group, a, b, group)
        assert result["requests"] == result["identical"]
    for name, prefix in (("backend", 1493), ("download_model", 2337)):
        for i in range(6):
            key = f"revision/{name}/{i}"
            assert cached(a[key]) == 0
            assert cached(b[key]) == (prefix if i >= 2 else 0)
            if i >= 2:
                assert 0.98 <= prefix / b[key]["usage"]["prompt_tokens"] < 1
    matching = read([path("edits-precision")], require_checked=True)
    assert len(matching) == 30
    reference = {k: a[k] for k in matching}
    for group, n in (("cold_edits", 18), ("revision", 12), ("revision_followup", 8)):
        assert speed("matching " + group, reference, matching, group)["identical"] == n
    if checkpoint:
        check_edits(matching, checkpoint)
    for tag in ("lookup-only", "small-blocks"):
        observed = read([path(tag)])
        reference = {**original, **a}
        speed(tag, {k: reference[k] for k in observed}, observed, "cold_edits")
        if checkpoint:
            check_edits(observed, checkpoint)
    if checkpoint:
        for rows in (a, b):
            check_edits(rows, checkpoint)
    precision_checks(original)
    supplementary(original, verified)
    additional_runs(checkpoint)
    multi_user()
    bounds()
    print("Same-answer bounds")
    bounds("precision-")
    verify_schedule.check(HERE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-edits", type=Path, metavar="CHECKPOINT")
    main(parser.parse_args().check_edits)
