"""Compare four ways to answer 32 questions on one synthetic inventory.

Each run loads the same model once, warms every strategy and uses a fresh
cache per measurement. Raw records retain hashes and counts, never model text.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import branch_decode as b  # noqa: E402
from check_shared_prefix import driver as base_driver  # noqa: E402
from compare_restarts import fingerprint, load, require  # noqa: E402
from inventory_cases import digest, inventory  # noqa: E402

MODES = ("independent", "cached", "copy", "shared")
EXPECTED = dict(independent=0, cached=8192, copy=8199, shared=8199)
TRIALS = 4
MAX_NEW = 16
ROWS = 32
LENGTH = 8210


def driver():
    h = sha256(base_driver().encode())
    for name in (
        HERE.name,
        "inventory_cases.py",
        "parallel_decode.py",
        "branch_decode.py",
    ):
        h.update(HERE.with_name(name).read_bytes())
    return h.hexdigest()


def order(trial):
    require(type(trial) is int and 1 <= trial <= TRIALS, "unexpected trial")
    return [MODES[(trial - 1 + i) % 4] for i in (0, 1, 3, 2)]


def inputs(tok, pairs):
    ids = [b.encode(tok, p) for p, _ in pairs]
    require(
        b.split(ids, MAX_NEW) == EXPECTED["shared"]
        and len(ids[0]) == LENGTH
        and len({tuple(row) for row in ids}) == ROWS,
        "unexpected prompt",
    )
    return ids


def text_hash(text):
    return sha256(text.encode()).hexdigest()


def measure(checkpoint, trial):
    import mlx.core as mx
    import qwengine_mlx

    model, view, tok = b.load(checkpoint)
    engine = fingerprint(Path(qwengine_mlx.__file__).resolve().parents[1])
    pairs = list(inventory(trial))
    ids = inputs(tok, pairs)
    eos = frozenset(tok.eos_token_ids)
    require(bool(eos), "unknown termination tokens")
    warmup = inputs(tok, list(inventory(0)))
    for method in MODES:
        # Compile both batch views. The scalar worker needs only one pair.
        selected = warmup[:2] if method in ("cached", "independent") else warmup
        b.decode(model, view, selected, eos, MAX_NEW, method)
    mx.synchronize()
    readings = {}
    for mode in order(trial):
        print(f"measuring {trial} {mode}", file=sys.stderr, flush=True)
        outputs, stats = b.decode(model, view, ids, eos, MAX_NEW, mode)
        answers = []
        for row in outputs:
            answers.append(
                dict(
                    tokens=len(row),
                    ids=digest([row]),
                    text=text_hash(tok.decode(row)),
                    finish="stop" if len(row) < MAX_NEW else "length",
                )
            )
        readings[mode] = dict(answers=answers, **stats)
        print(
            trial,
            mode,
            stats["elapsed_ns"] / 1e9,
            "s",
            stats["peak"] / 2**30,
            "GiB",
            file=sys.stderr,
            flush=True,
        )
    return dict(
        trial=trial,
        driver=driver(),
        engine=engine,
        prompts=digest([p for p, _ in pairs]),
        ids=digest(ids),
        length=LENGTH,
        max_new=MAX_NEW,
        readings=readings,
    )


def checked(sample, engine, trial, tok=None):
    pairs = list(inventory(trial))
    require(
        sample["driver"] == driver()
        and sample["engine"] == engine
        and sample["trial"] == trial
        and sample["prompts"] == digest([p for p, _ in pairs])
        and len(bytes.fromhex(sample["ids"])) == 32
        and sample["length"] == LENGTH
        and sample["max_new"] == MAX_NEW
        and list(sample["readings"]) == order(trial),
        "bad source, trial or order",
    )
    if tok is not None:
        require(sample["ids"] == digest(inputs(tok, pairs)), "wrong prompt IDs")
    out = {}
    for mode in MODES:
        s = sample["readings"][mode]
        require(
            s["shared"] == EXPECTED[mode]
            and all(type(s[f]) is int for f in ("elapsed_ns", "prefill_ns", "peak"))
            and 0 <= s["prefill_ns"] < s["elapsed_ns"]
            and (s["prefill_ns"] == 0) == (mode == "independent")
            and 0 < s["peak"] <= 47.5 * 2**30,
            "bad split, duration or peak",
        )
        good = tokens = 0
        for (_, target), row in zip(pairs, s["answers"], strict=True):
            count = row["tokens"]
            require(
                type(count) is int
                and 0 <= count <= MAX_NEW
                and row["finish"] == ("stop" if count < MAX_NEW else "length")
                and all(len(bytes.fromhex(row[f])) == 32 for f in ("text", "ids")),
                "bad completion",
            )
            tokens += count
            if row["text"] == text_hash(target) and row["finish"] == "stop":
                good += 1
                if tok is not None:
                    ids = tok.encode(target, add_special_tokens=False)
                    require(
                        count == len(ids) and digest([ids]) == row["ids"],
                        "wrong answer IDs",
                    )
        out[mode] = dict(
            correct=good,
            count=tokens,
            ns=s["elapsed_ns"],
            peak=s["peak"],
            same=sum(
                a == c
                for a, c in zip(
                    s["answers"],
                    sample["readings"]["independent"]["answers"],
                    strict=True,
                )
            ),
        )
    require(
        sample["readings"]["copy"]["answers"]
        == sample["readings"]["shared"]["answers"],
        "segmented batch changed an answer",
    )
    require(
        sample["readings"]["cached"]["answers"]
        == sample["readings"]["independent"]["answers"],
        "scalar reuse changed an answer",
    )
    return out


def compare(data, engine, tok=None):
    trials = [
        checked(sample, engine, i, tok)
        for i, sample in zip(range(1, TRIALS + 1), data, strict=True)
    ]
    report = {}
    for k in MODES:
        elapsed = [r[k]["ns"] for r in trials]
        count = sum(r[k]["count"] for r in trials)
        gains = {j: [r[j]["ns"] / r[k]["ns"] for r in trials] for j in MODES}
        report[k] = dict(
            correct=sum(r[k]["correct"] for r in trials),
            same=sum(r[k]["same"] for r in trials),
            count=count,
            seconds=median(elapsed) / 1e9,
            tok_s=count * 1e9 / sum(elapsed),
            peak=max(r[k]["peak"] for r in trials) / 2**30,
            vs_independent=median(gains["independent"]),
            gains=gains,
        )
    return report


def table(out):
    lines = [
        "| Policy | Correct | Same as independent | Tokens | Total s | Combined tok/s | Gain | Peak GiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, r in out.items():
        lines.append(
            f"| {k} | {r['correct']}/128 | {r['same']}/128 | {r['count']} | {r['seconds']:.3f} | {r['tok_s']:.2f} | {r['vs_independent']:.3f}× | {r['peak']:.2f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path, nargs="*")
    p.add_argument("--trial", type=int, choices=range(1, TRIALS + 1))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    if args.trial is not None:
        if args.records or not args.checkpoint:
            p.error("supply a trial and a checkpoint to measure")
        row = measure(args.checkpoint, args.trial)
        checked(row, row["engine"], args.trial)
        print(json.dumps(row, separators=(",", ":"), allow_nan=False))
    else:
        if not args.records:
            p.error("provide the four trials in order")
        tok = None
        if args.tokenizer:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        print(table(compare(load(args.records), fingerprint(args.candidate), tok)))
