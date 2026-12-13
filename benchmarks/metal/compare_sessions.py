"""Audit cold and repeated archive requests across paired MLX worker restarts."""

import argparse
from fractions import Fraction
import gzip
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from session_suite import WIDTHS, digest, driver_hash, prompts, sampling  # noqa: E402
from summarize import pct, sign_test  # noqa: E402


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fingerprint(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def check_stream(row, tokens, cold, aligned, *, allow_stop=False):
    events = row["events_us"]
    answer = row["answer_us"]
    n = row["tokens"]
    prompt = row["prompt"]
    cache = row["cached"]
    require(
        all(
            type(row[k]) is int and row[k] >= 0
            for k in (
                "tokens",
                "prompt",
                "cached",
                "total",
                "answer_chars",
                "reasoning_chars",
            )
        )
        and 20500 < prompt < 22000
        and cache < prompt
        and row["total"] == prompt + n
        and (
            (n == tokens and row["finish"] == "length")
            or (
                allow_stop
                and 1 < n <= tokens
                and row["finish"] == "stop"
                and row["answer_chars"] > 0
            )
        ),
        "invalid token counts or incomplete generation",
    )
    # MLX can retain a nonaligned recurrent prefix, or miss entirely.
    # Only the first wave is necessarily cold on every build.
    if cold:
        require(cache == 0, "first wave needs a fresh server")
    elif aligned:
        require(cache >= 20480 and cache % 1024 == 0, "expected a full chunk hit")
    require(
        fingerprint(row["text_sha256"]) and fingerprint(row["reasoning_sha256"]),
        "invalid response hash",
    )
    clocks = [row["start_us"], *events, row["elapsed_us"]]
    require(
        len(events) >= 2
        and all(type(t) is int and t >= 0 for t in clocks)
        and clocks == sorted(clocks)
        and events[0] > 0
        and events[0] < clocks[-1]
        and (answer is None or type(answer) is int and answer in events)
        and bool(row["answer_chars"]) == (answer is not None),
        "inconsistent stream clocks or answer coverage",
    )


def check(
    data, trials, tokens, *, aligned=False, tokenizer=None, allow_sampled_stops=False
):
    require(
        type(trials) is int and trials >= 1 and type(tokens) is int and tokens >= 16,
        "invalid limits",
    )
    require(len(data) == trials * len(WIDTHS), "incomplete trials")
    model = data[0]["model"]
    driver = data[0]["driver_sha256"]
    require(
        isinstance(model, str) and model.strip() and fingerprint(driver),
        "missing identifiers",
    )
    hashes = set()
    for trial in range(1, trials + 1):
        previous = {}
        for wave, (task, temperature, texts) in enumerate(prompts(trial)):
            record = data[(trial - 1) * len(WIDTHS) + wave]
            rows = record["requests"]
            require(
                record["model"] == model
                and record["driver_sha256"] == driver
                and all(type(record[k]) is int for k in ("trial", "wave", "limit"))
                and (record["trial"], record["wave"], record["limit"])
                == (trial, wave, tokens)
                and record["effort"] == "low"
                and record["task"] == task
                and type(record["temperature"]) in (int, float)
                and record["temperature"] == temperature
                and record["filters"] == sampling(temperature)
                and len(texts) == len(rows) == WIDTHS[wave],
                "changed benchmark layout or client",
            )
            encoded = []
            for text, row in zip(texts, rows, strict=True):
                check_stream(
                    row,
                    tokens,
                    wave == 0,
                    aligned,
                    allow_stop=allow_sampled_stops and temperature > 0,
                )
                h = row["input_sha256"]
                require(
                    h == digest(text) and h not in hashes, "changed or duplicate input"
                )
                hashes.add(h)
                if tokenizer is not None:
                    ids = tokenizer.apply_chat_template(
                        [{"role": "user", "content": text}],
                        enable_thinking=None,
                        reasoning_effort="low",
                        add_generation_prompt=True,
                        return_dict=False,
                    )
                    require(len(ids) == row["prompt"], "prompt length mismatch")
                    encoded.append((row, text.partition(".")[0], ids))
            # ThreadPoolExecutor.map returns input order. The worker may have
            # finished a later-numbered request first. A sibling is eligible
            # only if it finished before this stream's first event, allowing
            # a microsecond for timestamp rounding. Clocks reset at each wave.
            for row, key, ids in sorted(
                encoded, key=lambda item: item[0]["elapsed_us"]
            ):
                n = row["cached"]
                if n:
                    require(
                        any(
                            (index < wave or end + 1 < row["events_us"][0])
                            and last[:n] == ids[:n]
                            for index, end, last in previous.get(key, ())
                        ),
                        "unseen prefix",
                    )
                previous.setdefault(key, []).append((wave, row["elapsed_us"], ids))
    return driver


def totals(waves):
    tokens = sum(r["tokens"] for wave in waves for r in wave["requests"])
    elapsed = sum(max(r["elapsed_us"] for r in wave["requests"]) for wave in waves)
    return tokens, elapsed


def summarize(waves):
    rows = [r for wave in waves for r in wave["requests"]]
    tokens, elapsed = totals(waves)
    answers = [r["answer_us"] for r in rows if r["answer_us"] is not None]
    gaps = [
        max(b - a for a, b in zip(r["events_us"], r["events_us"][1:])) for r in rows
    ]
    return dict(
        requests=len(rows),
        natural_stops=sum(r["finish"] == "stop" for r in rows),
        tokens=tokens,
        seconds=elapsed / 1e6,
        aggregate_tps=tokens * 1e6 / elapsed,
        median_decode_tps=median(
            (r["tokens"] - 1) * 1e6 / (r["elapsed_us"] - r["events_us"][0])
            for r in rows
        ),
        hits=sum(r["cached"] > 0 for r in rows),
        reuse=sum(r["cached"] for r in rows) / sum(r["prompt"] for r in rows),
        first_p95_s=pct([r["events_us"][0] for r in rows], 0.95) / 1e6,
        max_gap_p95_s=pct(gaps, 0.95) / 1e6,
        answer_starts=len(answers),
        answer_p95_s=pct(answers, 0.95) / 1e6 if answers else None,
    )


def paired(left, right, trials):
    changes = [
        sum(
            x["cached"] != y["cached"]
            for x, y in zip(a["requests"], b["requests"], strict=True)
        )
        for a, b in zip(left, right, strict=True)
    ]
    gains = []
    for i in range(1, trials + 1):
        # Keep exact counts until after classifying ties. A sampled reply
        # that ends naturally may give the two builds different token totals.
        a, b = [
            Fraction(*totals([r for r in group if r["trial"] == i]))
            for group in (left, right)
        ]
        gains.append(b / a)
    wins = sum(g > 1 for g in gains)
    losses = sum(g < 1 for g in gains)
    return dict(
        baseline=summarize(left),
        candidate=summarize(right),
        cache_changes=sum(changes),
        matched_waves=changes.count(0),
        waves=len(changes),
        ratios=list(map(float, gains)),
        median_ratio=float(median(gains)),
        wins=wins,
        losses=losses,
        ties=trials - wins - losses,
        sign_test_p=sign_test(wins, losses),
    )


def compare(
    left,
    right,
    trials,
    tokens,
    *,
    aligned=False,
    tokenizer=None,
    allow_sampled_stops=False,
    allow_cache_change=False,
):
    a = check(
        left,
        trials,
        tokens,
        tokenizer=tokenizer,
        allow_sampled_stops=allow_sampled_stops,
    )
    b = check(
        right,
        trials,
        tokens,
        aligned=aligned,
        tokenizer=tokenizer,
        allow_sampled_stops=allow_sampled_stops,
    )
    require(a == b, "different benchmark clients")
    greedy = hits = 0
    for u, v in zip(left, right, strict=True):
        for base, new in zip(u["requests"], v["requests"], strict=True):
            require(base["prompt"] == new["prompt"], "different prompt lengths")
            require(
                allow_cache_change or base["cached"] == new["cached"],
                "different cache reuse for matched prompts",
            )
            if u["temperature"] == 0:
                greedy += 1
                hits += all(
                    base[k] == new[k] for k in ("text_sha256", "reasoning_sha256")
                )
    result = dict(
        driver_sha256=a, greedy=greedy, identical=hits, all=paired(left, right, trials)
    )
    for label, warm in (("cold", False), ("followup", True)):
        groups = [
            [w for w in records if bool(w["wave"]) == warm] for records in (left, right)
        ]
        result[label] = paired(*groups, trials)
    return result


def load(paths):
    records = []
    for path in paths:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
            records.extend(json.loads(line) for line in stream)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", nargs="+", type=Path, required=True)
    p.add_argument("--after", nargs="+", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=672)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--require-aligned-hits", action="store_true")
    p.add_argument("--check-driver", action="store_true")
    p.add_argument(
        "--allow-cache-change",
        action="store_true",
        help="compare cache policies end to end even when reused token counts differ",
    )
    p.add_argument(
        "--allow-sampled-stops",
        action="store_true",
        help="secondary analysis only, keep sampled replies which ended naturally and count actual tokens",
    )
    p.add_argument("--check-prompts", type=Path)
    args = p.parse_args()
    tok = None
    if args.check_prompts:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.check_prompts, local_files_only=True)
    result = compare(
        load(args.before),
        load(args.after),
        args.trials,
        args.tokens,
        aligned=args.require_aligned_hits,
        allow_cache_change=args.allow_cache_change,
        tokenizer=tok,
        allow_sampled_stops=args.allow_sampled_stops,
    )
    if args.check_driver:
        require(result["driver_sha256"] == driver_hash(), "client source changed")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
