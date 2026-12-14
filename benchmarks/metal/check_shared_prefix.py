"""Measure the cost of branching a shared document into independent continuations.

This is a model experiment. It excludes the one common prefill. Compare
the same number of rows, same initial histories and same first private IDs.
Only the final two capacity tests omit the full-copy control.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from check_submissions import MB, OPS, compare, identity, prefill  # noqa: E402
from compare_restarts import require  # noqa: E402
from restart_suite import fingerprint  # noqa: E402

SHAPES = (
    (2048, 2),
    (2051, 3),
    (4096, 32),
    (8192, 8),
    (8192, 16),
    (8192, 32),
    (32768, 4),
    (32768, 8),
    (65536, 2),
)
LARGE = ((32768, 32), (65536, 32))
STEPS = 24
ROUNDS = 6
SEED = 1692
BUDGET = 47.5 * 1024**3
BYTES = 25_600  # BF16 attention K,V and index raw and block keys across ten layers


def driver():
    return sha256(
        HERE.read_bytes()
        + HERE.with_name("shared_prefix.py").read_bytes()
        + identity().encode()
    ).hexdigest()


def plan(shape):
    if shape in LARGE:
        return ("shared",)
    require(shape in SHAPES, "unexpected shape")
    return ("copy", "shared")


def limits(shape):
    n, rows = shape
    return {MB: 512} if n + STEPS <= 131072 // rows + 256 else {}


def active(state):
    """Reconstruct active cache views only for the untimed equality check."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, CacheList

    for layer in state:
        if isinstance(layer, CacheList):
            for item in layer.caches:
                yield item.offset
                yield item.left_padding
                src = getattr(item, "shared", None)
                for key in ("keys", "values"):
                    private = getattr(item, key)[:, :, : item._idx]
                    if src is None:
                        yield private
                    else:
                        prefix = getattr(src, key)[:, :, : src.offset - 4]
                        broadcast = mx.broadcast_to(
                            prefix, (private.shape[0], *prefix.shape[1:])
                        )
                        yield mx.concatenate([broadcast, private], axis=2)
        elif isinstance(layer, ArraysCache):
            tensors, padding, lengths = layer.state
            yield from tensors
            yield padding
            yield lengths
        else:
            raise TypeError(type(layer))


def storage(state):
    from mlx_lm.models.cache import CacheList

    return sum(
        c.nbytes
        for layer in state
        if isinstance(layer, CacheList)
        for c in layer.caches
    )


def run(model, view, prefix, shape, label, audit=False):
    import mlx.core as mx
    from mlx_lm.generate import _merge_caches
    from shared_prefix import fork

    n, rows = shape
    net = view if label == "shared" else model
    ids = (mx.arange(rows, dtype=mx.int32) * 37 + 271)[:, None]
    mx.eval(ids)
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter_ns()
    state = fork(prefix, rows) if label == "shared" else _merge_caches([prefix] * rows)
    mx.eval([c.state for c in state])
    mx.synchronize()
    ready = perf_counter_ns()
    tokens = []
    raw = []
    with mx.config.scoped_update(**limits(shape)):
        for i in range(STEPS):
            scores = net(ids, cache=state)
            if audit:
                raw.append(scores)
            scores = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
            ids = mx.argmax(scores, axis=-1).astype(mx.int32)
            mx.async_eval(ids)
            if tokens:
                mx.eval(tokens[-1])
            tokens.append(ids)
        mx.eval(tokens, [c.state for c in state])
        mx.synchronize()
    end = perf_counter_ns()
    peak = mx.get_peak_memory()
    require(peak <= BUDGET, "memory guard")
    cursor = [
        c.offset for layer in state if hasattr(layer, "caches") for c in layer.caches
    ]
    require(
        len(cursor) == 20 and all(c.tolist() == [n + STEPS] * rows for c in cursor),
        "bad offsets",
    )
    result = dict(
        merge=ready - start,
        decode=end - ready,
        peak=peak,
        bytes=storage(state),
        digest=sha256(str([x.tolist() for x in tokens]).encode()).hexdigest(),
    )
    if audit:
        return result, raw, state
    return result


def case(model, view, prefix, shape):
    methods = plan(shape)
    arrays = logits = 0
    if len(methods) == 2:
        control, a, b = run(model, view, prefix, shape, "copy", True)
        alt, c, d = run(model, view, prefix, shape, "shared", True)
        require(
            control["digest"] == alt["digest"] and compare(a, c) == STEPS,
            "different decode",
        )
        logits = sum(x.size for x in a)
        arrays = compare(active(b), active(d))
        del a, b, c, d
    else:
        control = run(model, view, prefix, shape, "shared")
    timings = []
    for i in range(ROUNDS):
        order = methods[:: 1 if i % 2 == 0 else -1]
        times = {}
        for label in order:
            result = run(model, view, prefix, shape, label)
            require(control["digest"] == result.pop("digest"), "different tokens")
            times[label] = result
        timings.append(dict(order=list(order), times=times))
    return dict(
        shape=list(shape),
        limits=limits(shape),
        logits=logits,
        arrays=arrays,
        digest=control["digest"],
        rounds=timings,
    )


def measure(args):
    import mlx.core as mx
    import qwengine_mlx
    import shared_prefix
    from qwengine_mlx.backend import load_engine

    mx.set_cache_limit(1024**3)
    model, _, _ = load_engine(args.checkpoint, "gpu")
    require(
        mx.device_info()["device_name"] == "Apple M4 Max" and model.model.submit_layers,
        "expected scheduled Mac engine",
    )
    mx.eval(model.parameters())
    view = shared_prefix.decoder(model)
    engine = fingerprint(Path(qwengine_mlx.__file__).resolve().parents[1])
    require(
        all(mx.config.get(k, 50) == 50 for k in (OPS, MB)),
        "expected default MLX settings",
    )
    tokens = mx.array(Random(SEED).choices(range(32, 32000), k=65536), dtype=mx.int32)[
        None
    ]
    mx.eval(tokens)
    state = model.make_cache()
    previous = 0
    for shape in sorted(SHAPES + LARGE):
        n, rows = shape
        prefill(model, tokens, previous, n, state)
        previous = n
        record = case(model, view, state, shape)
        record.update(driver=driver(), engine=engine)
        verify(record, engine, shape)
        print(json.dumps(record, separators=(",", ":"), allow_nan=False), flush=True)


def verify(record, engine, shape):
    n, rows = shape
    methods = plan(shape)
    paired = len(methods) == 2
    require(
        record["driver"] == driver()
        and record["engine"] == engine
        and tuple(record["shape"]) == shape
        and record["limits"] == limits(shape),
        "bad source, shape or settings",
    )
    require(
        record["logits"] == (STEPS * rows * 248320 if paired else 0)
        and record["arrays"] == (142 if paired else 0)
        and len(bytes.fromhex(record["digest"])) == 32,
        "bad control",
    )
    times = {k: [] for k in methods}
    for i, entry in zip(range(ROUNDS), record["rounds"], strict=True):
        labels = list(methods[:: 1 if i % 2 == 0 else -1])
        require(entry["order"] == list(entry["times"]) == labels, "wrong worker order")
        for label, v in entry["times"].items():
            require(
                all(
                    type(v[f]) is int and v[f] > 0
                    for f in ("merge", "decode", "peak", "bytes")
                )
                and v["peak"] <= BUDGET,
                "wrong time or allocation",
            )
            expected = rows * BYTES * (256 + (n if label == "copy" else 0))
            require(v["bytes"] == expected, "bad private cache size")
            times[label].append(v)
    result = {}
    for label, records in times.items():
        result[label] = dict(
            merge_ms=median(r["merge"] for r in records) / 1e6,
            decode_tps=median(STEPS * rows * 1e9 / r["decode"] for r in records),
            private_mib=records[0]["bytes"] / 2**20,
            peak_gib=max(r["peak"] for r in records) / 2**30,
        )
    if paired:
        for field, keys in (("decode", ["decode"]), ("total", ["merge", "decode"])):
            gains = [
                sum(a[k] for k in keys) / sum(b[k] for k in keys)
                for a, b in zip(times["copy"], times["shared"], strict=True)
            ]
            result[field] = dict(gain=median(gains), wins=sum(x > 1 for x in gains))
    return result


def report(records, engine):
    data = {
        shape: verify(item, engine, shape)
        for shape, item in zip(sorted(SHAPES + LARGE), records, strict=True)
    }
    rows = [
        "| Prefix | Clients | Private MiB | Peak GiB | Prepare ms | Combined tok/s | Decode gain | Gain including setup |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for shape in SHAPES + LARGE:
        result = data[shape]

        def values(key):
            return " / ".join(f"{result[t][key]:,.2f}" for t in plan(shape))

        def gain(k):
            return (
                f"{result[k]['gain']:.3f}× ({result[k]['wins']}/6)"
                if k in result
                else "—"
            )

        rows.append(
            f"| {shape[0]:,} | {shape[1]} | {values('private_mib')} | {values('peak_gib')} | {values('merge_ms')} | {values('decode_tps')} | {gain('decode')} | {gain('total')} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--input", type=Path)
    p.add_argument("--candidate", type=Path, default=Path("metal"))
    args = p.parse_args()
    if args.checkpoint:
        measure(args)
    else:
        print(
            report(
                list(map(json.loads, args.input.read_text().splitlines())),
                fingerprint(args.candidate),
            )
        )
