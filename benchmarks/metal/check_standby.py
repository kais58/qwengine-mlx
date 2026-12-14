"""A request-local test of MTP fallback while DFlash2 is on a break.

One decoder only. Roll both proposal caches back to fresh suffixes on
handoff. A low-acceptance prediction head can retire without cancelling the
next DFlash probe. The Q4 target alone commits the tokens.
"""

import argparse
import asyncio
from collections import deque
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import check_mtp as m  # noqa: E402
import check_rerank as r  # noqa: E402
from compare_restarts import load, require  # noqa: E402
from draft_trials import aggregate, table  # noqa: E402

DEPTHS = {"dflash": 0, "retry": 0, "spare1": 1, "spare2": 2, "spare3": 3, "spare4": 4}
REST = 64
TAIL = 128


def driver():
    return sha256(HERE.read_bytes() + m.driver().encode()).hexdigest()


def groups(trial):
    for n, task, labels in r.schedule():
        if n == trial:
            yield task, [tuple(DEPTHS)[tuple(r.TESTS).index(k)] for k in labels]


class Gate:
    """Allow two short rests with independent acceptance accounting."""

    def __init__(self, name):
        self.name = name
        self.retired = False
        self.active = False
        self.recent = deque(maxlen=8)
        self.windows = []

    def start(self, position, limit):
        if (
            self.name == "dflash"
            or len(self.windows) >= 2
            or position + REST + 16 > limit
        ):
            return None
        self.active = bool(DEPTHS[self.name]) and not self.retired
        self.windows.append([position, position + REST, self.active, None])
        self.recent.clear()
        return "mtp" if self.active else "plain"

    def update(self, position, accepted):
        if not self.active:
            raise ValueError("no active standby")
        window = self.windows[-1]
        self.recent.append(accepted > 0)
        if len(self.recent) == 8 and sum(self.recent) <= 4:
            self.retired = True
            window[3] = position
        end = position >= window[1]
        if end or self.retired:
            self.active = False
            return "dflash" if end else "plain"
        return None


class Standby:
    def __init__(self, neural, mtp):
        self.neural = neural
        self.mtp = mtp
        self.reset("dflash")

    def reset(self, name):
        self.gate = Gate(name)
        self.mtp.depth = max(1, DEPTHS[name])
        self.recent = {k: deque(maxlen=TAIL) for k in ("mtp", "dflash")}
        self.source = []

    def supplement(self, tokens):
        return tokens

    def features(self, count):
        neural = self.neural.features(count)
        if not DEPTHS[self.gate.name]:
            return neural
        raw = self.mtp.features(count)
        self.recent["dflash"].append(neural[-TAIL:])
        self.recent["mtp"].append(raw[-TAIL:])
        return raw if self.gate.active else neural

    def propose(self, history, anchor, features, pos, width, supplement, *, adaptive):
        standby = self.gate.active
        self.source.append("mtp" if standby else "dflash")
        provider = self.mtp if standby else self.neural
        return provider.propose(
            history,
            anchor,
            features,
            pos,
            width,
            supplement if standby else None,
            adaptive=adaptive,
        )

    def switch(self, row, to):
        import mlx.core as mx

        row.tail.clear()
        row.recent.clear()
        row.watch_at = None
        row.retry_at = None
        if to == "plain":
            row.features = row.kv = None
            row.retry_at = self.gate.windows[-1][1]
            return
        row.features = mx.concatenate(list(self.recent[to]))[-TAIL:]
        row.kv = [None] * 5

    @contextmanager
    def policy(self, name):
        from qwengine_mlx.speculative import VerifiedRow

        self.reset(name)
        observe = VerifiedRow._observe_draft
        pause = VerifiedRow._pause
        end = None

        def watch(row, i, count, width):
            nonlocal end
            end = i + count
            if self.gate.active:
                to = self.gate.update(end, count - 1)
                if to is not None:
                    self.switch(row, to)
            else:
                observe(row, i, count, width)

        def rest(row, i):
            to = self.gate.start(end, row.generation.max_tokens)
            if to is None:
                pause(row, i)
            else:
                self.switch(row, to)

        with patch.multiple(VerifiedRow, _observe_draft=watch, _pause=rest):
            yield


async def sample(proxy, engine, tok, name, task, limit=r.LIMIT):
    d = proxy.neural
    with proxy.policy(name):
        result, _, _ = await r.request(engine, tok, d, d._select, task, limit=limit)
    result.update(
        source=proxy.source,
        windows=proxy.gate.windows,
        select_calls=sum(
            1 if k == "dflash" else w - 1
            for k, (_, _, w) in zip(proxy.source, result["trace"], strict=True)
        ),
    )
    return result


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
    require(mtp_head.SHA256 == m.HEAD, "incorrect MTP source")
    head = mtp_head.load(model.args.text, args.head)
    require(model.model.submit_layers, "expected the scheduled worker")
    swap = Standby(Drafter(model, args.draft), mtp_head.MultiToken(model, head, 1))
    model.model.hyper_connection_mixer = swap.mtp.raw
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
            await sample(swap, engine, tok, name, r.TASKS[0], 64)
        for task, labels in groups(args.trial):
            readings = {}
            for name in labels:
                v = await sample(swap, engine, tok, name, task)
                check_events(v, name)
                readings[name] = v
                print(*task, name, v["ns"], v["windows"], flush=True)
            samples.append(dict(task=task, order=labels, readings=readings))
    finally:
        await engine.close()
        model.model.hyper_connection_mixer = swap.mtp.raw.mixer
    engine_hash = r.fingerprint(Path(qwengine_mlx.__file__).resolve().parents[1])
    data = dict(
        trial=args.trial,
        driver=driver(),
        engine=engine_hash,
        head=m.HEAD,
        groups=samples,
        peak=mx.get_peak_memory(),
    )
    validate(data, args.trial, engine_hash)
    with args.output.open("x") as f:
        print(json.dumps(data, separators=(",", ":")), file=f)


def check_events(v, name):
    gate = Gate(name)
    windows = deque(v["windows"])
    next_plain = 0
    selections = 0
    for k, (i, c, w) in zip(v["source"], v["trace"], strict=True):
        require(i >= next_plain, "unexpected draft in an ordinary interval")
        require(k == ("mtp" if gate.active else "dflash"), "wrong proposal source")
        if k == "mtp":
            require(1 <= w - 1 <= DEPTHS[name], "unexpected prediction depth")
            selections += w - 1
            if gate.update(i + c, c - 1) == "plain":
                next_plain = gate.windows[-1][1]
        else:
            selections += 1
            if windows and windows[0][0] == i + c:
                windows.popleft()
                if gate.start(i + c, r.LIMIT) == "plain":
                    next_plain = gate.windows[-1][1]
    require(
        not windows
        and gate.windows == v["windows"]
        and selections == v["select_calls"],
        "incorrect retirement or retry log",
    )
    if gate.retired:
        point = next(w[1] for w in gate.windows if w[3] is not None)
        require(
            any(
                k == "dflash" and i >= point
                for k, (i, c, w) in zip(v["source"], v["trace"], strict=True)
            ),
            "retirement suppressed DFlash",
        )


def validate(data, n, engine):
    require(
        data["trial"] == n
        and data["driver"] == driver()
        and data["engine"] == engine
        and data["head"] == m.HEAD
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
            check_events(v, name)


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
