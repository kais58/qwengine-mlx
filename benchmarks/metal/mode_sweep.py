"""Isolate changes to greedy decisions at identical reference prefixes.

Score the known continuation using the fast arithmetic. Compare raw and
normalized greedy choices on those same scores, including every possible
starting position. A fresh copy of the ordinary state feeds each width.
The timing column grants free proposals and full acceptance. No measured
position here counts as a token delivered to a client.
"""

import argparse
import asyncio
from collections import Counter
from copy import copy, deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

from forecast_limit import matches, prompt_runs, require, symbols
from verify_wide import (
    CASES,
    N,
    REFERENCE,
    WIDTH,
    audit,
    encode,
    fingerprint,
    fresh,
    references,
    store,
)

FAST_WIDTH = 768
PROBES = (16, 32, 64, 128, 256, N)


def allowances(case, classes):
    """Upper bounds for following one trace with either prediction policy."""
    from qwengine_mlx.history import Repetitions, continuation

    prompt, answer = classes["prompt"], classes["answer"]
    require(
        case in CASES
        and set(classes) == {"prompt", "answer"}
        and len(answer) == N
        and all(type(t) is int and t >= 0 for t in prompt + answer)
        and classes == symbols(prompt, answer, 0),
        "bad token classes",
    )
    copied, _ = prompt_runs(prompt, answer)
    history = Repetitions(0, WIDTH, None)
    history.zero = 0
    fences = (96, 97, N) if case.endswith("_high") else (N,)
    result = []
    for i in range(N):
        room = next(f - i for f in fences if f > i)
        past, future = answer[:i], answer[i : i + room]
        # Any span copied from the prompt, even without a six-token anchor.
        # Both modes can also check a seven-token neural proposal. Grant the
        # correct ID at the first wrong position, or after the whole proposal.
        neural = min(room, 8)
        bonus = history.extend(past, future[:7], room) if room >= 12 else []
        extended = neural + matches(future[7:], bonus)
        cycles = [
            1 + matches(future, continuation(past, 0, min(room, w) - 1))
            for w in (64, WIDTH, FAST_WIDTH)
        ]
        common = max(copied[i], neural, cycles[0])
        matching = min(room, WIDTH, max(common, extended, cycles[1]))
        fast = min(room, FAST_WIDTH, max(common, cycles[2]))
        result.append((room, matching, fast))
    return result


def probes(room, matching, fast):
    """Exhaust possible accepted lengths, plus several larger controls."""
    return sorted(
        set(range(1, max(matching, fast) + 1)) | {w for w in PROBES if w <= room}
    )


def mask(a, b):
    return sum(1 << i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)


def validate(record, bound):
    require(type(record) is list, "invalid widths")
    for entry, w in zip(record, probes(*bound), strict=True):
        width, ns, raw, normalized, change = entry
        require(
            all(type(v) is int for v in entry) and width == w and ns > 0,
            "invalid width or time",
        )
        require(
            all(0 <= v < 1 << w for v in (raw, normalized, change)),
            "mask outside block",
        )
        # If one choice matches the reference and the other one doesn't,
        # they differ. Two different wrong choices may also disagree.
        require(
            (raw ^ normalized) & ~change == 0 and change & ~(raw | normalized) == 0,
            "inconsistent choice masks",
        )
        require(w != 1 or normalized == 0, "ordinary decode changed")


def check(data, reference=REFERENCE):
    require(
        set(data) == {"cases", "manifest"} and set(data["cases"]) == set(CASES),
        "wrong cases",
    )
    expected = audit(reference)
    bins = {}
    times = {}
    prices = {}
    for case, record in data["cases"].items():
        require(
            set(record) == {"reference", "classes", "edges"}
            and record["reference"] == expected[case],
            "wrong reference",
        )
        bounds = allowances(case, record["classes"])
        for row, bound in zip(record["edges"], bounds, strict=True):
            validate(row, bound)
            for w, ns, raw, norm, change in row:
                count = bins.setdefault(w, Counter())
                count.update(
                    blocks=1,
                    positions=w,
                    raw=raw.bit_count(),
                    norm=norm.bit_count(),
                    change=change.bit_count(),
                    first=raw & 1,
                    normalized_first=norm & 1,
                    changed_first=change & 1,
                    rejected=int(raw != 0),
                )
                times.setdefault(w, []).append(ns)
                prices[w] = min(prices.get(w, ns), ns)
    print(
        sum(b["blocks"] for b in bins.values()),
        "blocks,",
        sum(b["positions"] for b in bins.values()),
        "positions",
    )
    for w in sorted(bins):
        if w <= 8 or w in PROBES:
            b = bins[w]
            print(w, dict(b), "median ms", round(median(times[w]) / 1e6, 3))
    return prices


def score(fast, normal, tokens, i, w):
    import mlx.core as mx

    expected = tokens[i : i + w]
    anchor = fast.tokens[-1]
    with fast._scope(w):
        start = perf_counter_ns()
        ids = mx.array([[anchor, *expected[:-1]]])
        if w == 1:
            logits = fast.model(ids, cache=fast.cache)[0]
        else:
            logits = fast.verify(ids, fast.cache)[0]
        raw = fast._choose(logits, i)
        mx.eval(raw)
        observed = raw.tolist()
        if w > 1:
            fast.verify.commit(w)
        ns = perf_counter_ns() - start
        # Both choosers apply the same mask at the reasoning boundary.
        # Only the second subtracts the BF16 log normalizer before argmax.
        normalized = normal._choose(logits, i).tolist()
    return [
        w,
        ns,
        mask(observed, expected),
        mask(normalized, expected),
        mask(observed, normalized),
    ]


def collect(case, row, tokens, classes, work):
    import mlx.core as mx
    from qwengine_mlx.verify import Verifier

    require(row.verify.match_greedy, "expected matching control")
    fast = copy(row)
    fast.verify = Verifier(row.model, match_greedy=False)
    require(fast.tokens is row.tokens, "missing shared token history")
    result = []
    for i, bound in enumerate(allowances(case, classes)):
        path = work / f"{case}-{i:03}.json"
        if path.exists():
            record = json.loads(path.read_bytes())
            require(
                record["case"] == case and record["offset"] == i, "wrong checkpoint"
            )
            entries = record["edges"]
            fast.cache = row.cache
            require(
                score(fast, row, tokens, i, 1)[2:] == entries[0][2:], "prefix changed"
            )
        else:
            todo = probes(*bound)[1:]
            Random(N * CASES.index(case) + i).shuffle(todo)
            entries = []
            for w in [*todo, 1]:
                fast.cache = deepcopy(row.cache) if w > 1 else row.cache
                mx.eval([layer.state for layer in fast.cache])
                entries.append(score(fast, row, tokens, i, w))
            entries.sort()
            validate(entries, bound)
            store(path, dict(case=case, offset=i, edges=entries))
        validate(entries, bound)
        result.append(entries)
        row.tokens.append(tokens[i])
        if i % 32 == 31:
            print(case, i + 1, "of", N, flush=True)
    return result


def measure(checkpoint, work):
    import mlx.core as mx
    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.history import digit_base
    from qwengine_mlx.options import MATCH_LOOKUP_LIMIT, decode_buffers
    from qwengine_mlx.verify import supports_ordered

    mx.set_cache_limit(1024**3)
    model, tok, _ = load_engine(checkpoint, "gpu")
    require(
        supports_ordered(model) and MATCH_LOOKUP_LIMIT == WIDTH, "unsupported profile"
    )
    zero = digit_base(tok)
    require(zero is not None, "unexpected digit tokenizer")
    examples = asyncio.run(references(model, tok))
    require(
        {k: f[2] for k, f in examples.items()} == audit(REFERENCE), "responses changed"
    )
    opts = decode_buffers(True, 1)
    manifest = fingerprint(checkpoint, opts, examples)
    manifest["probe_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    work.mkdir(exist_ok=True, parents=True)
    identity = work / "manifest.json"
    if identity.exists():
        require(manifest == json.loads(identity.read_bytes()), "inputs changed")
    else:
        require(not any(work.iterdir()), "missing manifest")
        store(identity, manifest)
    cases = {}
    for case, (request, tokens, reference) in examples.items():
        row = fresh(model, tok, opts, request)
        classes = symbols(list(request.tokens), tokens, zero)
        edges = collect(case, row, tokens, classes, work)
        cases[case] = dict(reference=reference, classes=classes, edges=edges)
    return dict(manifest=manifest, cases=cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--measure", type=Path, metavar="CHECKPOINT")
    p.add_argument("--work", type=Path, default=Path("mode-sweep"))
    args = p.parse_args()
    if args.measure:
        require(not args.file.exists(), "choose a new file")
        data = measure(args.measure, args.work)
        check(data)
        with args.file.open("xb") as f:
            f.write(gzip.compress(encode(data), mtime=0))
    else:
        check(json.loads(gzip.decompress(args.file.read_bytes())))


if __name__ == "__main__":
    main()
