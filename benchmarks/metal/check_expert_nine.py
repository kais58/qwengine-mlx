"""Compare packed shared expert work and reused affine sums on the M4 Max.

Only time output-equivalent operations. Contact no remote model service.
Each timed sample includes the target, argmax and a full commit. It excludes
copying the prefix, allocating views and preparing the supplied proposals.
"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from check_submissions import prefill, compare, identity, limits  # noqa: E402
from compare_restarts import fingerprint, require  # noqa: E402

WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128)
ROUNDS = 8
OFFSET = 4101


def driver():
    h = sha256(identity().encode())
    for name in (HERE.name, "expert_nine.py", "check_blocks.py"):
        h.update(HERE.with_name(name).read_bytes())
    return h.hexdigest()


def schedule(width, joined):
    require(width in WIDTHS, "unexpected width")
    choices = ["base"]
    if width >= 16:
        choices.append("reuse")
    if joined:
        choices.append("nine")
        if width >= 16:
            choices.append("both")
    # Each method occupies each slot equally often. For four methods
    # each ordered pair of immediate neighbors occurs twice.
    n = len(choices)
    positions = (0, 1, 3, 2) if n == 4 else tuple(range(n))
    for i in range(ROUNDS):
        yield [choices[(i + j) % n] for j in positions]


def blocks(width):
    return min(8, max(1, 64 // width))


def active(state):
    from check_blocks import active_state

    for c in state:
        yield from active_state(c)


def expert_check(standard, joined, width):
    import mlx.core as mx

    mx.random.seed(1697 + width)
    x = mx.random.normal((1, width, 2048), dtype=mx.bfloat16)
    outputs = []
    for a, b in zip(standard.model.layers, joined.model.layers, strict=True):
        source = a.mlp(x)
        actual = b.mlp(x)
        require(
            source.shape == actual.shape == x.shape
            and source.dtype == actual.dtype == mx.bfloat16,
            "changed shape",
        )
        outputs.append(mx.sum(source.view(mx.uint16) != actual.view(mx.uint16)))
    mx.eval(outputs)
    return [m.item() for m in outputs]


def time_case(model, prefix, tokens, width):
    import mlx.core as mx
    from qwengine_mlx.verify import Verifier
    from qwengine_mlx import qmv
    import expert_nine as joint

    base = Verifier(model, match_greedy=True)
    alt = Verifier(model, match_greedy=True)
    for layer in alt.model.layers:
        layer.mlp = joint.layer_view(layer.mlp)
    counts = expert_check(base, alt, width)
    n = blocks(width)
    spans = [
        mx.contiguous(tokens[:, OFFSET + i * width : OFFSET + (i + 1) * width])
        for i in range(n)
    ]
    mx.eval(spans)
    settings = limits("match" if width > 1 else "single", 0, 0, 0)

    def run(label):
        state = deepcopy(prefix)
        y = []
        memo = joint.Prepared(qmv._activation_sums)
        context = (
            patch.object(qmv, "_activation_sums", memo)
            if label in ("reuse", "both")
            else nullcontext()
        )
        view = alt if label in ("nine", "both") else base
        mx.eval([c.state for c in state])
        mx.synchronize()
        mx.reset_peak_memory()
        with context, mx.config.scoped_update(**settings):
            start = perf_counter_ns()
            for piece in spans:
                raw = view(piece, state)
                y.append(raw)
                ids = mx.argmax(
                    raw - mx.logsumexp(raw, axis=-1, keepdims=True), axis=-1
                )
                mx.eval(ids)
                view.commit(width)
                memo.clear()
            mx.eval([c.state for c in state])
            elapsed = perf_counter_ns() - start
        return (y, state), dict(
            ns=elapsed, peak=mx.get_peak_memory(), calls=memo.calls, hits=memo.hits
        )

    # A small arithmetic difference invalidates this alternative for the
    # matching decoder. Keep the layer counts even for such rejections.
    target, _ = run("base")
    labels = next(schedule(width, not any(counts)))
    rows = []
    for order in [labels, *schedule(width, not any(counts))]:
        trial = {}
        for key in order:
            (scores, state), result = run(key)
            require(compare(target[0], scores) == n, "wrong score count")
            require(
                compare(active(target[1]), active(state)) == 102, "wrong state count"
            )
            del state, scores
            trial[key] = result
        rows.append(trial)
    return dict(
        width=width,
        blocks=n,
        logits=sum(x.size for x in target[0]),
        arrays=102,
        layers=counts,
        records=rows[1:],
    )


def measure(checkpoint):
    import mlx.core as mx
    import qwengine_mlx
    from qwengine_mlx.backend import load_engine

    mx.set_cache_limit(1024**3)
    require(mx.device_info()["device_name"] == "Apple M4 Max", "expected M4 Max")
    model, _, _ = load_engine(checkpoint, "gpu")
    require(model.model.submit_layers, "use updated worker")
    mx.eval(model.parameters())
    engine = fingerprint(Path(qwengine_mlx.__file__).resolve().parents[1])
    tokens = mx.array(Random(1710).choices(range(32, 32000), k=OFFSET + 128))[None]
    prefix = model.make_cache()
    prefill(model, tokens, 0, OFFSET, prefix)
    for width in WIDTHS:
        r = time_case(model, prefix, tokens, width)
        r.update(engine=engine, driver=driver())
        print(verify(r, width, engine), file=sys.stderr, flush=True)
        print(json.dumps(r, allow_nan=False, separators=(",", ":")), flush=True)


def verify(row, width, engine):
    n = blocks(width)
    require(
        row["engine"] == engine
        and row["driver"] == driver()
        and row["width"] == width
        and row["blocks"] == n
        and row["logits"] == n * width * 248320
        and row["arrays"] == 102,
        "bad source, count or shape",
    )
    diffs = row["layers"]
    require(
        len(diffs) == 40
        and all(type(u) is int and 0 <= u <= width * 2048 for u in diffs),
        "bad layer checks",
    )
    orders = list(schedule(width, not any(diffs)))
    times = {k: [] for k in orders[0]}
    counts = {}
    for labels, r in zip(orders, row["records"], strict=True):
        require(labels == list(r), "wrong timing order")
        for label, rec in r.items():
            require(
                type(rec["ns"]) is int
                and rec["ns"] > 0
                and 0 < rec["peak"] <= 47.5 * 2**30,
                "bad time or peak",
            )
            c, h = rec["calls"], rec["hits"]
            require(
                all(type(i) is int and i % n == 0 for i in (c, h)), "bad sum counts"
            )
            if label in ("reuse", "both"):
                require(0 < h < c, "missed reuse")
            else:
                require(c == h == 0, "unexpected sum count")
            require(
                counts.setdefault(label, (h // n, c // n)) == (h // n, c // n),
                "nonrepeatable sum count",
            )
            times[label].append(rec["ns"])
    out = dict(
        width=width,
        changed=sum(diffs),
        ms=median(times["base"]) / n / 1e6,
        counts=counts,
    )
    for label, t in times.items():
        gains = [a / b for a, b in zip(times["base"], t, strict=True)]
        out[label] = [median(gains), sum(i > 1 for i in gains)]
    return out


def report(data, engine):
    rows = [
        "| Width | Different values | Base ms | Skipped sums | Reuse | Nine | Both |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for width, r in zip(WIDTHS, data, strict=True):
        out = verify(r, width, engine)

        def gain(k):
            if k not in out:
                return "—"
            g, w = out[k]
            return f"{g:.3f}× ({w}/{ROUNDS})"

        skip = "—" if width < 16 else "{}/{}".format(*out["counts"]["reuse"])
        rows.append(
            f"| {width} | {out['changed']:,} | {out['ms']:.3f} | {skip} | {gain('reuse')} | {gain('nine')} | {gain('both')} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", type=Path)
    g.add_argument("--checkpoint", type=Path)
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    args = p.parse_args()
    if args.input:
        print(
            report(
                list(map(json.loads, args.input.read_text().splitlines())),
                fingerprint(args.candidate),
            )
        )
    else:
        measure(args.checkpoint)
