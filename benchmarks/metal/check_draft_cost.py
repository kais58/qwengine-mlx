"""Measure the draft length and pause rules again after the M4 Max scheduling change.

The six policies affect speculative proposals only. Every target token must
match in every trial. The process owns one decoder with prompt caching off.
"""

import argparse
import asyncio
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import check_rerank as r  # noqa: E402
from compare_restarts import load, require  # noqa: E402
from draft_trials import aggregate, table  # noqa: E402

POLICIES = ("dflash", "early", "budget", "wider", "tighter", "rate")
CUTOFF = {"wider": 0.35, "tighter": 0.70}


def driver():
    return sha256(
        HERE.read_bytes()
        + HERE.with_name("draft_trials.py").read_bytes()
        + r.driver().encode()
    ).hexdigest()


def groups(n):
    for trial, task, labels in r.schedule():
        if n == trial:
            yield task, [POLICIES[tuple(r.TESTS).index(k)] for k in labels]


def cost(width):
    # Widths two and eight now take about 11 ms and 20 ms on the target.
    # Include about 2 ms for the proposal. This is a heuristic only.
    return 10 + 1.5 * width


def choose(probabilities, name):
    if not 1 <= len(probabilities) <= 7:
        raise ValueError("bad number of proposals")
    mass = 1.0
    expected = 1.0
    best = 0.0
    size = 1
    for k, p in enumerate(probabilities, 1):
        mass *= p
        if name == "rate":
            expected += mass
            score = expected / cost(k + 1)
            if k != 6 and score > best:
                best = score
                size = k
        else:
            if mass < CUTOFF.get(name, 0.55):
                break
            size = k
    if size == 6:
        return 7 if len(probabilities) == 7 else 5
    return size


def observe(row, i, count, width):
    # Keep the original window, grace period and retry rules.
    row.recent.append(cost(width) - 8 * count)
    if len(row.recent) < 8:
        return
    excess = sum(row.recent)
    if len(row.recent) == row.recent.maxlen and excess <= 0:
        row.draft_helped = True
    if excess >= 64 and (row.budget is None or i > row.budget or i + 64 < row.budget):
        row._pause(i)


@contextmanager
def policy(drafter, name):
    import mlx.core as mx
    import qwengine_mlx.draft as draft
    from qwengine_mlx.speculative import VerifiedRow

    layers = {id(layer["mlp_conv.base_kernel"]) for layer in drafter.blocks}
    original = draft._proposal_length
    conv = draft._conv
    events = dict(positions=[], queued=0)

    def select(probs):
        n = choose(probs, name) if name in (*CUTOFF, "rate") else original(probs)
        events["positions"].append([probs, n])
        return n

    def early(h, projection, base, side):
        result = conv(h, projection, base, side)
        if side and name == "early" and id(base) in layers:
            mx.async_eval(result)
            events["queued"] += 1
        return result

    pause = VerifiedRow._observe_draft if name in ("dflash", "early") else observe
    with (
        patch.object(VerifiedRow, "_observe_draft", pause),
        patch.multiple(draft, _conv=early, _proposal_length=select),
    ):
        yield events


async def run(args):
    import mlx.core as mx
    from mlx_lm.server_v2.settings import EngineConfig
    import qwengine_mlx
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.chat import QwenEngine
    from qwengine_mlx.draft import Drafter

    if args.output.exists():
        raise FileExistsError(args.output)
    mx.set_cache_limit(1024**3)
    model, tok, ctx = load_engine(args.checkpoint, "gpu")
    require(model.model.submit_layers, "use the scheduling update on the M4 Max")
    d = Drafter(model, args.draft)
    engine = QwenEngine(
        model,
        tok,
        config=EngineConfig(
            context_length=min(131072, ctx),
            max_tokens=512,
            decode_concurrency=1,
            prefill_step_size=1024,
            prompt_cache_size=0,
            prompt_cache_bytes=0,
        ),
        gpu_ple=True,
        drafter=d,
        lookup_width=768,
    )
    await engine.start()
    samples = []
    try:
        for name in POLICIES:
            with policy(d, name):
                await r.request(engine, tok, d, d._select, r.TASKS[0], limit=64)
        for task, labels in groups(args.trial):
            readings = {}
            for name in labels:
                with policy(d, name) as events:
                    sample, _, _ = await r.request(engine, tok, d, d._select, task)
                sample.update(**events, select_calls=len(events["positions"]))
                readings[name] = sample
                print(*task, name, sample["ns"], sample["select_calls"], flush=True)
            samples.append(dict(task=task, order=labels, readings=readings))
    finally:
        await engine.close()
    worker = r.fingerprint(Path(qwengine_mlx.__file__).resolve().parents[1])
    data = dict(
        trial=args.trial,
        driver=driver(),
        engine=worker,
        groups=samples,
        peak=mx.get_peak_memory(),
    )
    validate(data, args.trial, worker)
    with args.output.open("x") as f:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=f)


def validate(data, n, engine):
    require(
        data["trial"] == n
        and data["driver"] == driver()
        and data["engine"] == engine
        and 0 < data["peak"] <= 47.5 * 1024**3,
        "different order, source or allocation",
    )
    for row, (task, labels) in zip(data["groups"], groups(n), strict=True):
        readings = row["readings"]
        require(
            tuple(row["task"]) == task and list(readings) == row["order"] == labels,
            "different task or order",
        )
        for name, v in readings.items():
            r.inspect_request(v, task, readings["dflash"])
            calls = len(v["trace"])
            require(
                v["select_calls"] == calls
                and v["queued"] == (5 * calls if name == "early" else 0),
                "missing submission",
            )
            for (probs, count), (i, kept, width) in zip(
                v["positions"], v["trace"], strict=True
            ):
                require(
                    all(0 <= p <= 1 for p in probs)
                    and len(probs) <= min(7, r.LIMIT - i - 1)
                    and choose(probs, name) == count,
                    "bad confidence decision",
                )
                require(
                    width == count + 1 or (count == 7 and width > 8),
                    "inconsistent extension",
                )
        a, b = readings["dflash"], readings["early"]
        require(
            a["positions"] == b["positions"] and a["trace"] == b["trace"],
            "draft changed after early submission",
        )


def compare(data, engine, *, tokenizer=None, restarts=None):
    return aggregate(
        data, engine, POLICIES, validate, tokenizer=tokenizer, restarts=restarts
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="*", type=Path)
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--trial", type=int, choices=range(1, 7))
    p.add_argument("--output", type=Path)
    p.add_argument("--restarts", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if a.inputs:
        tok = None
        if a.tokenizer:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
        result = compare(
            load(a.inputs),
            r.fingerprint(a.candidate),
            tokenizer=tok,
            restarts=load([a.restarts]) if a.restarts else None,
        )
        print(json.dumps(result, indent=2) if a.json else table(result))
    else:
        if not all((a.checkpoint, a.draft, a.trial, a.output)):
            p.error("pass --checkpoint, --draft, --trial and --output")
        asyncio.run(run(a))
