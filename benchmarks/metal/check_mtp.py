"""Compare DFlash2 with the isolated Qwen4 MTP tensor file on six replies.

Use one fresh process per trial. The model, device, matching policy, cache
settings and requests are the same across all six proposal strategies.
No network access is needed or attempted by this program.
"""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import check_rerank as r  # noqa: E402
from check_submissions import compare as same_bytes  # noqa: E402
from compare_restarts import load, require  # noqa: E402

from draft_trials import aggregate, table  # noqa: E402

DEPTHS = {"dflash": 0, "mtp1": 1, "mtp2": 2, "mtp3": 3, "mtp4": 4, "mtp7": 7}
HEAD = "9f37796b522c1724de1778fd99307f2864665e27019e69c694eac212e36dae6d"
SPANS = (12, 1, 3, 4, 8, 1, 1, 6)


def driver():
    return sha256(
        HERE.read_bytes()
        + HERE.with_name("mtp_head.py").read_bytes()
        + HERE.with_name("draft_trials.py").read_bytes()
        + r.driver().encode()
    ).hexdigest()


def groups(trial):
    for n, task, labels in r.schedule():
        if n == trial:
            yield task, [tuple(DEPTHS)[tuple(r.TESTS).index(k)] for k in labels]


def audit(drafter):
    """Check that tentative states disappear even after partial acceptance."""
    import mlx.core as mx

    mx.random.seed(7753)
    matrix = mx.random.normal((sum(SPANS), 8192), dtype=mx.bfloat16)
    tokens = mx.random.randint(0, 32000, shape=(199 + sum(SPANS) + 1,)).tolist()

    def play(depth, origin):
        drafter.depth = depth
        history = [None] * 5
        chosen = []
        offset = 0
        for count in SPANS:
            upto = offset + count
            ids = drafter.propose(
                history,
                tokens[origin + upto],
                matrix[offset:upto],
                origin + upto,
                8,
                tokens[: origin + upto + 1],
                adaptive=True,
            )
            require(len(ids) == depth, "wrong draft length")
            chosen.append(ids.tolist()[0])
            offset = upto
        cache = history[0]
        require(history[1] == origin, "wrong prefix origin")
        require(
            history[2].layers[0].self_attn.rope.first == origin + 1, "wrong position"
        )
        require(drafter.head.layers[0].self_attn.rope.first == 1, "shared head changed")
        if depth > 1:
            require(cache.trim(depth - 1) == depth - 1, "wrong final trim")
        require(all(z.offset == offset for z in cache.caches), "wrong final offset")
        mx.eval(cache.state)
        return chosen, [part for z in cache.caches for part in z.keys_and_values()]

    results = {k: dict(anchors=0, arrays=0) for k, d in DEPTHS.items() if d > 1}
    for origin in (0, 199):
        reference, state = play(1, origin)
        for k, counts in results.items():
            chosen, actual = play(DEPTHS[k], origin)
            require(chosen == reference, "tentative tokens changed the next prediction")
            counts["anchors"] += len(chosen)
            counts["arrays"] += same_bytes(state, actual)
    return results


class Switch:
    """Only swap after a request finishes. Active taps stay out of the other path."""

    def __init__(self, model, dflash, head):
        from mtp_head import MultiToken

        self.model = model
        self.neural = dflash
        self.mixer = model.model.hyper_connection_mixer
        self.alternate = MultiToken(model, head, 1)
        self.active = dflash

    def set(self, label):
        from qwengine_mlx.draft import TAPS

        depth = DEPTHS[label]
        self.active = self.alternate if depth else self.neural
        if depth:
            self.alternate.depth = depth
        for tap, idx in zip(self.neural.taps, TAPS, strict=True):
            self.model.layers[idx].attn_hyper_connection = tap.mixer if depth else tap
        self.model.model.hyper_connection_mixer = (
            self.alternate.raw if depth else self.mixer
        )
        return self.active

    def __getattr__(self, name):
        return getattr(self.active, name)


async def run(args):
    import mlx.core as mx
    from mlx_lm.server_v2.settings import EngineConfig
    import mtp_head
    import qwengine_mlx
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.chat import QwenEngine
    from qwengine_mlx.draft import Drafter

    if args.output.exists():
        raise FileExistsError(args.output)
    mx.set_cache_limit(1024**3)
    model, tok, ctx = load_engine(args.checkpoint, "gpu")
    require(mtp_head.SHA256 == HEAD, "incorrect MTP source")
    head = mtp_head.load(model.args.text, args.head)
    swap = Switch(model, Drafter(model, args.draft), head)
    checks = audit(swap.alternate)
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
        drafter=swap,
        lookup_width=768,
    )
    await engine.start()
    samples = []
    try:
        for name in DEPTHS:
            d = swap.set(name)
            await r.request(engine, tok, d, d._select, r.TASKS[0], limit=64)
        for task, labels in groups(args.trial):
            readings = {}
            for name in labels:
                d = swap.set(name)
                calls = []
                select = d._select

                def observed(*args, **kwargs):
                    calls.append(1)
                    return select(*args, **kwargs)

                sample, _, _ = await r.request(engine, tok, d, observed, task)
                sample["select_calls"] = len(calls)
                readings[name] = sample
                print(
                    *task,
                    name,
                    sample["ns"],
                    len(sample["trace"]),
                    len(calls),
                    flush=True,
                )
            samples.append(dict(task=task, order=labels, readings=readings))
    finally:
        await engine.close()
        swap.set("dflash")
    engine_hash = r.fingerprint(Path(qwengine_mlx.__file__).resolve().parents[1])
    data = dict(
        trial=args.trial,
        driver=driver(),
        engine=engine_hash,
        head=HEAD,
        checks=checks,
        groups=samples,
        peak=mx.get_peak_memory(),
    )
    validate(data, args.trial, engine_hash)
    with args.output.open("x") as f:
        print(json.dumps(data, separators=(",", ":")), file=f)


def validate(data, n, engine):
    require(
        data["trial"] == n
        and data["driver"] == driver()
        and data["engine"] == engine
        and data["head"] == HEAD
        and 0 < data["peak"] <= 47.5 * 1024**3,
        "wrong build, order or memory",
    )
    check = {
        name: dict(anchors=2 * len(SPANS), arrays=8)
        for name, d in DEPTHS.items()
        if d > 1
    }
    require(data["checks"] == check, "incorrect cache or anchor audit")
    for group, (task, labels) in zip(data["groups"], groups(n), strict=True):
        rows = group["readings"]
        require(
            tuple(group["task"]) == task
            and list(rows) == labels
            and group["order"] == labels,
            "wrong prompt or order",
        )
        for name, v in rows.items():
            r.inspect_request(v, task, rows["dflash"])
            depth = DEPTHS[name]
            calls = v["select_calls"]
            require(
                type(calls) is int
                and len(v["trace"]) <= calls <= max(1, depth) * len(v["trace"]),
                "wrong number of predictions",
            )
            if depth:
                require(
                    all(w - 1 <= depth or depth == 7 for _, _, w in v["trace"]),
                    "wrong depth",
                )
                require(
                    calls == sum(min(w - 1, depth) for _, _, w in v["trace"]),
                    "missing prediction",
                )


def compare(data, engine, *, tokenizer=None, restarts=None):
    return aggregate(
        data, engine, DEPTHS, validate, tokenizer=tokenizer, restarts=restarts
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="*", type=Path)
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--head", type=Path)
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
        if not all((a.checkpoint, a.draft, a.head, a.trial, a.output)):
            p.error("pass --checkpoint, --draft, --head, --trial and --output")
        asyncio.run(run(a))
