"""Evaluate a low-bit draft shortlist on the matching Qwen4 worker.

The target always uses the original 4-bit weights. A separate untimed
pass supplies the exact same draft features to every test of the selector.
The timed generation trials let each selector choose its own draft and
measure the work to produce a complete answer, including rejected guesses.
"""

import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from check_submissions import MB, OPS, fingerprint, identity, order  # noqa: E402
from compare_restarts import load, require, signature  # noqa: E402
from suite import PROMPTS, msg  # noqa: E402

# Bits and number of equal contiguous shards. Zero shards requests the
# global top 32. Otherwise keep 16 per shard, then rescore the union.
TESTS = {
    "full": (4, 0),
    "2g32": (2, 0),
    "2s64": (2, 4),
    "2s256": (2, 16),
    "2s1024": (2, 64),
    "3s64": (3, 4),
}
TASKS = tuple((k, e) for e in ("off", "high") for k in ("code", "prose", "json"))
LIMIT = 384
SEED = 1587


def driver():
    return sha256(HERE.read_bytes() + identity().encode()).hexdigest()


def digest(text):
    return sha256(text.encode()).hexdigest()


def shortlist(coarse, shards):
    import mlx.core as mx
    from qwengine_mlx.draft import _top_keys

    n, vocab = coarse.shape
    if not shards:
        group = mx.argpartition(-coarse, 31, axis=1)[:, :32]
    else:
        width, rem = divmod(vocab, shards)
        if rem or not 16 <= width <= 65535:
            raise ValueError("invalid shard dimensions")
        keys = _top_keys(coarse.reshape(n * shards, width)).reshape(n, shards, 16)
        starts = mx.arange(shards, dtype=mx.uint32)[:, None] * width
        group = (starts + (0xFFFF - (keys & 0xFFFF))).reshape(n, -1)
    # Preserve the original token order for ties in the rescored logits.
    return mx.sort(group, axis=1)


def rescore(hidden, weights, ids):
    import mlx.core as mx

    return mx.quantized_matmul(
        hidden[:, None, :],
        *(part[ids] for part in weights),
        bits=4,
        group_size=64,
        transpose=True,
    )[:, 0]


def rerank(hidden, coarse, weights, shards):
    import mlx.core as mx
    from qwengine_mlx.draft import _proj, _top_keys

    ids = shortlist(_proj(hidden, coarse), shards)
    scores = rescore(hidden, weights, ids)
    n, k = ids.shape
    if n * k > 65535:
        raise ValueError("flat map exceeds 16 bits")
    keys = _top_keys(scores)
    offsets = mx.arange(n, dtype=mx.uint32)[:, None] * k
    return keys - offsets, ids.reshape(-1), scores


def prepare(drafter):
    import mlx.core as mx
    from qwengine_mlx.draft import _proj, _select_chain

    if drafter.vocab != 248320 or not drafter.fused_selection or drafter.head[1] != 4:
        raise ValueError("requires the full Q4 head and M4 Max selector")
    heads, meta = {}, {}
    for bits in (2, 3):
        mx.synchronize()
        before = perf_counter_ns()
        weights = mx.dequantize(*drafter.full_head, bits=4, group_size=64)
        packed = tuple(mx.quantize(weights, bits=bits, group_size=64))
        mx.eval(packed)
        meta[str(bits)] = dict(
            ns=perf_counter_ns() - before, bytes=sum(t.nbytes for t in packed)
        )
        heads[bits] = (packed, bits)
        del weights

    def make(bits, shards):
        def select(hidden, anchor, supplement, *, adaptive=False):
            if supplement is not None or not adaptive or not 1 <= len(hidden) <= 7:
                raise ValueError("wrong speculation profile")
            keys, mapping, _ = rerank(hidden, heads[bits], drafter.full_head, shards)
            return _select_chain(
                keys,
                mapping,
                drafter.pred,
                drafter.succ,
                _proj(hidden, drafter.project),
                anchor,
                adaptive=True,
            )

        return select

    selectors = {
        name: drafter._select if bits == 4 else make(bits, shards)
        for name, (bits, shards) in TESTS.items()
    }
    return selectors, heads, meta


def matched(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


@contextmanager
def recording(drafter, select, capture):
    from qwengine_mlx.speculative import VerifiedRow

    observe = VerifiedRow._observe_draft
    trace, bank = [], []

    def track(self, i, count, width):
        trace.append((i, count, width))
        return observe(self, i, count, width)

    def collect(hidden, anchor, supplement, *, adaptive):
        ids = select(hidden, anchor, supplement, adaptive=adaptive)
        bank.append((hidden, anchor, ids.tolist()))
        return ids

    with (
        patch.object(drafter, "_select", collect if capture else select),
        patch.object(VerifiedRow, "_observe_draft", track),
    ):
        yield trace, bank


async def request(engine, tok, drafter, select, task, *, capture=False, limit=LIMIT):
    from mlx_lm.server_v2.chat.rendering import from_messages
    from qwengine_mlx.chat import GenerationParams

    kind, effort = task
    req = from_messages(
        tok,
        msg(PROMPTS[kind]),
        params=GenerationParams(temperature=0.0, max_tokens=limit, match_greedy=True),
        template_kwargs={"enable_thinking": None, "reasoning_effort": effort},
        parse_tool_calls=False,
    )
    ids, answer, reasoning = [], [], []
    with recording(drafter, select, capture) as (trace, bank):
        start = perf_counter_ns()
        handle = engine.submit(req)
        async for update in engine.updates(handle):
            for event in update.events:
                ids.extend(event.token_ids)
                answer.append(event.delta.content)
                reasoning.append(event.delta.reasoning)
        elapsed = perf_counter_ns() - start
    finish = update.end
    if (
        finish is None
        or finish.reason.value != "length"
        or finish.usage.cached_tokens
        or finish.usage.completion_tokens != len(ids)
        or len(ids) != limit
        or finish.usage.prompt_tokens != len(req.tokens)
        or not trace
    ):
        raise ValueError("unexpected length, cache use or termination")
    record = dict(
        task=task,
        ns=elapsed,
        prompt=len(req.tokens),
        cached=finish.usage.cached_tokens,
        input_sha256=digest(str(tuple(req.tokens))),
        answer_sha256=digest("".join(answer)),
        reasoning_sha256=digest("".join(reasoning)),
        ids=digest(str(tuple(ids))),
        tokens=len(ids),
        finish=finish.reason.value,
        trace=trace,
    )
    if capture:
        for (i, count, width), (hidden, anchor, proposal) in zip(
            trace, bank, strict=True
        ):
            if (
                ids[i - 1] != anchor
                or len(proposal) >= width
                or matched(proposal, ids[i:]) != min(count - 1, len(proposal))
            ):
                raise ValueError("capture disagrees with accepted prefix")
    return record, bank, ids


def audit(drafter, selectors, heads, bank):
    """Check rescored logits and proposals at identical target positions."""
    import mlx.core as mx
    from qwengine_mlx.draft import _proj

    results = {label: Counter() for label in selectors}
    inputs = []
    with mx.config.scoped_update(**{OPS: 220, MB: 320}):
        for hidden, anchor, base, target in bank:
            logits = _proj(hidden, drafter.head)
            if len(hidden) == 7:
                inputs.append((hidden, anchor))
            for label, select in selectors.items():
                pred = select(hidden, anchor, None, adaptive=True).tolist()
                counters = results[label]
                counters.update(
                    positions=1,
                    offered=len(pred),
                    accepted=matched(pred, target),
                    first=int(pred[0] == base[0]),
                    same=int(pred == base),
                )
                if label == "full":
                    if base != pred:
                        raise ValueError("baseline selector changed")
                else:
                    bits, shards = TESTS[label]
                    _, ids, y = rerank(hidden, heads[bits], drafter.full_head, shards)
                    full = mx.take_along_axis(logits, ids.reshape(y.shape), axis=1)
                    diff = mx.sum(y.view(mx.uint16) != full.view(mx.uint16)).item()
                    counters.update(scores=y.size, different=diff)
    if len(inputs) < 24:
        raise ValueError("too few seven-row drafts")
    # Reuse identical full-width projections at 96 evenly spaced positions.
    inputs = [
        inputs[i * len(inputs) // min(96, len(inputs))]
        for i in range(min(96, len(inputs)))
    ]
    samples = []
    for k, labels in enumerate(order(TESTS, SEED)):
        ns = {}
        with mx.config.scoped_update(**{OPS: 220, MB: 320}):
            for label in labels:
                select = selectors[label]
                mx.synchronize()
                start = perf_counter_ns()
                for hidden, anchor in inputs:
                    select(hidden, anchor, None, adaptive=True)
                mx.synchronize()
                ns[label] = perf_counter_ns() - start
        if k:
            samples.append(dict(order=labels, ns=ns))
    return dict(
        results=results,
        count=len(inputs),
        widths=Counter(str(len(x)) for x, *_ in bank),
        samples=samples,
    )


def schedule():
    """Rotate tests within a task and tasks across rounds."""
    orders = [list(order(TESTS, SEED + i + 1))[1:] for i in range(6)]
    for r in range(6):
        for j in range(6):
            i = (r + j) % 6
            yield r + 1, TASKS[i], orders[i][r]


async def run(args):
    import mlx.core as mx
    import qwengine_mlx
    from mlx_lm.server_v2.settings import EngineConfig
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.chat import QwenEngine
    from qwengine_mlx.draft import Drafter

    mx.set_cache_limit(1024**3)
    model, tok, ctx = load_engine(args.checkpoint, "gpu")
    drafter = Drafter(model, args.draft)
    selectors, heads, cost = prepare(drafter)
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
        drafter=drafter,
        lookup_width=768,
    )
    await engine.start()
    try:
        if args.step == 0:
            bank = []
            baseline = []
            for task in TASKS:
                sample, items, ids = await request(
                    engine, tok, drafter, selectors["full"], task, capture=True
                )
                baseline.append(sample)
                for (i, _, _), (x, t, q) in zip(sample["trace"], items, strict=True):
                    bank.append((x, t, q, ids[i : i + len(x)]))
            data = dict(baseline=baseline, audit=audit(drafter, selectors, heads, bank))
        else:
            for name in selectors:
                await request(engine, tok, drafter, selectors[name], TASKS[0], limit=64)
            trials = []
            for number, task, labels in schedule():
                if number != args.step:
                    continue
                group = {}
                for name in labels:
                    sample, _, _ = await request(
                        engine, tok, drafter, selectors[name], task
                    )
                    group[name] = sample
                    print(
                        number,
                        *task,
                        name,
                        sample["ns"],
                        len(sample["trace"]),
                        flush=True,
                    )
                trials.append(dict(task=task, order=labels, readings=group))
            data = dict(trials=trials)
    finally:
        await engine.close()
    data.update(
        driver=driver(),
        engine=fingerprint(Path(qwengine_mlx.__file__).resolve().parents[1]),
        cost=cost,
        step=args.step,
        peak=mx.get_peak_memory(),
    )
    with args.output.open("x") as f:
        print(json.dumps(data, separators=(",", ":")), file=f)


def inspect_request(sample, task, reference=None):
    require(
        tuple(sample["task"]) == task
        and sample["tokens"] == LIMIT
        and sample["finish"] == "length"
        and sample["cached"] == 0
        and type(sample["ns"]) is int
        and sample["ns"] > 0
        and sample["prompt"] > 0
        and sample["trace"]
        and all(
            len(bytes.fromhex(sample[k])) == 32
            for k in ("input_sha256", "ids", "answer_sha256", "reasoning_sha256")
        ),
        "wrong termination, prompt or clock",
    )
    if reference is not None:
        require(
            all(sample[k] == reference[k] for k in ("input_sha256", "prompt", "ids"))
            and signature(sample) == signature(reference),
            "output or input changed",
        )
    end = 1
    for pos, count, width in sample["trace"]:
        require(
            all(type(x) is int for x in (pos, count, width))
            and pos >= end
            and 1 <= count <= width
            and 2 <= width <= LIMIT - pos,
            "bad draft event",
        )
        end = pos + count


def references(baseline, tokenizer=None, restarts=None):
    reference = {}
    for task, sample in zip(TASKS, baseline, strict=True):
        inspect_request(sample, task)
        reference[task] = sample
        k, e = task
        if tokenizer is not None:
            ids = tokenizer.apply_chat_template(
                msg(PROMPTS[k]),
                reasoning_effort=e,
                enable_thinking=None,
                add_generation_prompt=True,
                return_dict=False,
            )
            require(
                len(ids) == sample["prompt"]
                and digest(str(tuple(ids))) == sample["input_sha256"],
                "wrong input ids",
            )
        if restarts is not None:
            rows = [
                r
                for trial in restarts
                for run in trial["runs"]
                if run["profile"] in ("original", "matching")
                for r in run["rows"]
                if r["case"].startswith(f"decode/{k}/{e}/")
            ]
            require(
                len(rows) == 36
                and all(
                    signature(r) == signature(sample)
                    and r["prompt"] == sample["prompt"]
                    for r in rows
                ),
                "different from HTTP",
            )
    return reference


def compare(data, engine, *, restarts=None, tokenizer=None):
    first, *workers = data
    require(len(workers) == 6, "missing worker")
    for i, worker in enumerate(data):
        require(
            worker["driver"] == driver()
            and worker["engine"] == engine
            and worker["step"] == i
            and 0 < worker["peak"] <= 47.5 * 1024**3,
            "wrong driver, engine, order or peak",
        )
        for bits in (2, 3):
            v = worker["cost"][str(bits)]
            require(
                v["ns"] > 0 and v["bytes"] == 248320 * 2048 * (2 * bits + 1) // 16,
                "wrong head storage",
            )
    reference = references(first["baseline"], tokenizer, restarts)
    audit = first["audit"]
    size = audit["count"]
    require(24 <= size <= 96, "wrong microbenchmark size")
    waves = list(order(TESTS, SEED))[1:]
    for row, labels in zip(audit["samples"], waves, strict=True):
        require(
            row["order"] == labels
            and set(row["ns"]) == set(TESTS)
            and all(type(t) is int and t > 0 for t in row["ns"].values()),
            "invalid timing",
        )
    expected = sum(len(v["trace"]) for v in reference.values())
    width_counts = audit["widths"]
    require(
        set(width_counts) <= set(map(str, range(1, 8)))
        and all(type(n) is int and n > 0 for n in width_counts.values())
        and sum(width_counts.values()) == expected
        and size == min(96, width_counts.get("7", 0)),
        "wrong replay widths",
    )
    checked = sum(int(w) * n for w, n in width_counts.items())
    count = Counter()
    scores = Counter()
    effort = Counter()
    delays = {k: [] for k in TESTS}
    split = {k: Counter() for k in TESTS}
    for worker in workers:
        spans = {k: 0 for k in TESTS}
        expected_schedule = [
            (task, labels) for r, task, labels in schedule() if r == worker["step"]
        ]
        for group, (task, labels) in zip(
            worker["trials"], expected_schedule, strict=True
        ):
            require(
                tuple(group["task"]) == task
                and group["order"] == labels
                and list(group["readings"]) == labels,
                "wrong trial order",
            )
            for label, row in group["readings"].items():
                inspect_request(row, task, reference[task])
                count[label] += len(row["trace"])
                scores[label] += sum(c - 1 for _, c, w in row["trace"])
                effort[label] += sum(w - 1 for _, c, w in row["trace"])
                spans[label] += row["ns"]
                split[label][task] += row["ns"]
        for label, value in spans.items():
            delays[label].append(value)
    summary = {}
    for name, (bits, shards) in TESTS.items():
        record = audit["results"][name]
        require(
            record["positions"] == expected
            and expected <= record["offered"] <= checked
            and 0 <= record["accepted"] <= record["offered"]
            and 0 <= record["same"] <= record["first"] <= expected,
            "bad agreement counts",
        )
        if bits == 4:
            require(record["same"] == expected, "baseline replay mismatch")
        else:
            shortlist_size = 16 * shards or 32
            require(
                0 <= record["different"] <= record["scores"]
                and record["scores"] % shortlist_size == 0
                and record["scores"] == shortlist_size * checked,
                "bad score counts",
            )
        times = delays[name]
        rate = LIMIT * 36 * 1e9 / sum(times)
        pairs = [a / b for a, b in zip(delays["full"], times, strict=True)]
        ns = median(s["ns"][name] for s in audit["samples"]) / size
        summary[name] = dict(
            selector_us=ns / 1000,
            fixed=record,
            calls=count[name],
            accepted=scores[name],
            offered=effort[name],
            tps=rate,
            median=median(pairs),
            wins=sum(x > 1 for x in pairs),
            task_gains=[split["full"][t] / split[name][t] for t in TASKS],
        )
    return summary


def table(summary):
    lines = [
        "| Draft | Selector µs | Same first | Same proposal | Matched on replay | Draft calls | Accepted in generation | Total tok/s | Paired gain | Wins |",
        "| --- |" + " ---: |" * 9,
    ]
    for name, stats in summary.items():
        r = stats["fixed"]
        lines.append(
            f"| {name} | {stats['selector_us']:.1f} | {r['first']}/{r['positions']} | "
            f"{r['same']}/{r['positions']} | {r['accepted']}/{r['offered']} | "
            f"{stats['calls']} | {stats['accepted']}/{stats['offered']} | {stats['tps']:.2f} | "
            f"{stats['median']:.3f}× | {stats['wins']}/6 |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="*", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--restarts", type=Path)
    p.add_argument("--json", action="store_true")
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--step", type=int, choices=range(7))
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.inputs:
        tok = None
        if a.tokenizer:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
        result = compare(
            load(a.inputs),
            fingerprint(a.candidate),
            restarts=load([a.restarts]) if a.restarts else None,
            tokenizer=tok,
        )
        print(json.dumps(result, indent=2) if a.json else table(result))
    else:
        if not a.draft or not a.checkpoint or a.step is None or not a.output:
            p.error("specify --checkpoint, --draft, --step and --output to measure")
        asyncio.run(run(a))
