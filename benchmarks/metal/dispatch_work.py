"""Prompt generator and strict grader for the two-field warehouse workload.

Adapted from scripts/bench_dispatch.py in totally-tim/qwengine-dual-sparks,
14e97a1 (Apache-2.0). Use the MLX tokenizer for calibration and keep timing
and work receipts in dispatch_suite.py. No TP2 server is required.
"""

import functools
import hashlib
import json
import random
import re


D = 20480
PAGE = 64
LIMIT = 96
TAILS = (384, 644, 933, 1745, 2140)
MIXED = ((384, 644, 933), (933, 1745, 2140))
OFFSETS = (0.25, 0.45, 0.65)
ASK = (
    "\nReturn only a JSON object with exactly three keys. "
    '"depot" is the numeric depot identifier from the archive header. '
    '"route" is the numeric route from the current dispatch. '
    '"loads" is an array of two [package, quantity] integer pairs in displayed order. '
    "Use integers, no markdown or extra text."
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(value):
    return type(value) is int and value >= 0


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(
        data if isinstance(data, bytes) else data.encode()
    ).hexdigest()


def unique(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def invalid_constant(_):
    raise ValueError("nonfinite JSON value")


def parse(data):
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid_constant)


def plan(trial):
    require(uint(trial) and trial >= 1, "positive trial required")
    waves = []
    for rev in range(10):
        waves.append(
            [
                dict(
                    root=k,
                    rev=rev,
                    tail=TAILS[(trial - 1 + k + rev // 2) % 5],
                    offset=0.0,
                )
                for k in range(3)
            ]
        )
    for index, tails in enumerate(MIXED):
        wave = [dict(root=3 + index, rev=0, tail=384, offset=0.0)]
        wave.extend(
            dict(
                root=(j + index + trial - 1) % 3,
                rev=10 + index,
                tail=tail,
                offset=OFFSETS[j],
            )
            for j, tail in enumerate(tails)
        )
        waves.append(wave)
    return waves


def expected(trial, spec):
    k, rev = spec["root"], spec["rev"]
    depot = 1000 + (5957 * trial + 1291 * k) % 9000
    route = 100 + (137 * trial + 89 * k + 137 * rev) % 900
    first = 100 + (53 * trial + 47 * k) % 300
    second = 600 + (83 * trial + 19 * k) % 300
    loads = [
        [first, 10 + (17 * trial + 11 * k) % 40],
        [second, 50 + (11 * trial + 7 * k + 13 * rev) % 50],
    ]
    return dict(depot=depot, route=route, loads=loads)


@functools.lru_cache(maxsize=32)
def ledger(trial, k, secondary, n):
    rng = random.Random((trial * 13 + k) * 2 + secondary)
    return "".join(
        f"Log {i} on {rng.choice(['Monday', 'Friday', 'Sunday'])} at "
        f"{rng.randrange(10, 24)} recorded {rng.randrange(100, 999)} inventory items "
        f"in sector {rng.choice('AXHT')} with {rng.randrange(11, 99)} crates checked.\n"
        for i in range(n)
    )


def stem(trial, spec, rows, left):
    depot = expected(trial, spec)["depot"]
    return (
        f"Depot {depot}. Warehouse archive {trial}. Remember this depot identifier.\n"
        + ledger(trial, spec["root"], 0, rows)
        + " x" * left
        + "\nCurrent dispatch. Route "
    )


def render(trial, spec, pads):
    rows, left, right = pads
    values = expected(trial, spec)
    notes = ledger(trial, spec["root"], 1, (spec["tail"] - 230) // 34)
    return (
        stem(trial, spec, rows, left)
        + str(values["route"])
        + ".\nSupplementary inventory notes.\n"
        + notes
        + " z" * right
        + "\nShipment manifest.\n"
        + "".join(f"Package {i}, quantity {q}.\n" for i, q in values["loads"])
        + ASK
    )


def chat(model, text):
    return dict(
        model=model,
        messages=[dict(role="user", content=text)],
        max_tokens=LIMIT,
        temperature=0.0,
        reasoning_effort="off",
        stream=True,
        return_progress=True,
        stream_options=dict(include_usage=True),
    )


def shared(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def anchor(client, trial, spec):
    # Estimate rows per archive from this tokenizer. Put the first changed digit
    # a few tokens beyond a full page, leaving room for the wrapper on either side.
    sample = len(client.raw(stem(trial, spec, 760, 0)))
    rows = (D - 96) * 760 // sample
    left = 0
    for _ in range(6):
        base = stem(trial, spec, rows, left)
        n = shared(client.raw(base + "130."), client.raw(base + "987."))
        if n == D + 3:
            return rows, left
        left += D + 3 - n
        if left < 0:
            rows -= 1 + (-left) * 760 // sample
            left = 0
    raise ValueError("unable to align first route token")


def calibrate(client, trial):
    roots = {}
    pads = {}
    result = []
    for wave in plan(trial):
        items = []
        for spec in wave:
            k, suffix = spec["root"], spec["tail"]
            if k not in roots:
                roots[k] = anchor(client, trial, spec)
            target = D + suffix
            right = pads.get((k, suffix), 0)
            for _ in range(5):
                pad = [*roots[k], right]
                text = render(trial, spec, pad)
                observed = client.count(text)
                require(uint(observed) and observed, "bad chat token count")
                if observed == target:
                    break
                require((k, suffix) not in pads, "matched edit changed token count")
                right += target - observed
                require(0 <= right <= suffix, "invalid suffix pad")
            else:
                raise ValueError("unable to calibrate chat length")
            pads[k, suffix] = right
            ids = client.raw(text)
            require(isinstance(ids, list) and all(map(uint, ids)), "invalid raw tokens")
            items.append(
                dict(
                    case=spec,
                    pads=pad,
                    input=sha(text),
                    prompt=observed,
                    raw=len(ids),
                    prefix=sha(encode(ids[:D])),
                    head=ids[:8],
                    page=ids[D : D + PAGE],
                    tokens_sha256=sha(encode(ids)),
                )
            )
        result.append(items)
    check_inputs(result, trial)
    return result


def check_inputs(inputs, trial):
    wanted = plan(trial)
    require(len(inputs) == len(wanted), "wrong wave count")
    seen, offsets, heads, root_info, last, fingerprints = {}, set(), {}, {}, {}, set()
    for items, wave in zip(inputs, wanted):
        require(len(items) == len(wave), "wrong request count")
        for item, spec in zip(items, wave):
            k, rev, suffix = (spec[x] for x in ("root", "rev", "tail"))
            require(
                encode(item["case"]) == encode(spec),
                "case order or arrival plan changed",
            )
            pad = item["pads"]
            require(
                type(pad) is list
                and len(pad) == 3
                and all(map(uint, pad))
                and 200 <= pad[0] <= 1800
                and pad[1] < 1024
                and pad[2] <= suffix,
                "invalid padding",
            )
            text = render(trial, spec, pad)
            require(
                item["input"] == sha(text) and item["input"] not in fingerprints,
                "input changed",
            )
            fingerprints.add(item["input"])
            require(
                uint(item["prompt"])
                and item["prompt"] == D + suffix
                and uint(item["raw"]),
                "wrong token target",
            )
            overhead = item["prompt"] - item["raw"]
            offsets.add(overhead)
            require(0 < overhead < PAGE, "unexpected chat overhead")
            for key, size in (("head", 8), ("page", PAGE)):
                require(
                    type(item[key]) is list
                    and len(item[key]) == size
                    and all(map(uint, item[key])),
                    "invalid raw prefix witness",
                )
            for key in ("prefix", "tokens_sha256"):
                require(re.fullmatch(r"[a-f0-9]{64}", item[key]), "invalid digest")
            require(item["tokens_sha256"] not in fingerprints, "duplicate tokenization")
            fingerprints.add(item["tokens_sha256"])
            if k not in heads:
                for h in heads.values():
                    n = shared(h, item["head"])
                    require(
                        n < 8 and n + overhead + 1 < PAGE,
                        "archives share a possible page",
                    )
                heads[k] = item["head"]
                root_info[k] = (pad[:2], item["prefix"])
                seen[k] = []
            require(
                (pad[:2], item["prefix"]) == root_info[k] and item["head"] == heads[k],
                "archive changed",
            )
            for page in seen[k]:
                n = shared(page, item["page"])
                require(
                    1 <= n and n + overhead + 1 < PAGE, "ambiguous or wrong shared page"
                )
            seen[k].append(item["page"])
            truth = expected(trial, spec)
            if rev % 2 and rev < 10:
                old_pad, old_text, old = last[k]
                patched = old_text.replace(
                    f"Route {old['route']}.", f"Route {truth['route']}."
                )
                before, after = old["loads"][1], truth["loads"][1]
                updated = patched.replace(
                    f"Package {before[0]}, quantity {before[1]}.",
                    f"Package {after[0]}, quantity {after[1]}.",
                )
                require(
                    old_pad == pad
                    and old_text != patched != updated
                    and text == updated,
                    "expected exactly two field edits",
                )
            last[k] = pad, text, truth
    require(len(offsets) == 1, "chat wrapper overhead changed")


def mistakes(row, truth, previous):
    errors = []
    if row["finish"] != "stop":
        errors.append(row["finish"])
    if row["thinking"] or row["hidden_events"]:
        errors.append("reasoning")
    if not row["answer"].strip():
        return errors + ["empty"]
    try:
        answer = parse(row["answer"])
    except (ValueError, RecursionError):
        return errors + ["malformed"]
    if (
        type(answer) is not dict
        or set(answer) != {"depot", "route", "loads"}
        or any(type(answer[k]) is not int for k in ("depot", "route"))
        or type(answer["loads"]) is not list
        or len(answer["loads"]) != 2
        or not all(
            type(pair) is list and len(pair) == 2 and all(type(x) is int for x in pair)
            for pair in answer["loads"]
        )
    ):
        return errors + ["schema"]
    if answer["depot"] != truth["depot"]:
        errors.append("wrong_depot")
    if answer["route"] != truth["route"]:
        stale = previous and answer["route"] == previous["route"]
        errors.append("prior_route" if stale else "wrong_route")
    loads = answer["loads"]
    if loads != truth["loads"]:
        if loads == truth["loads"][::-1]:
            errors.append("reversed")
        elif previous and loads == previous["loads"]:
            errors.append("prior_quantity")
        else:
            errors.append("wrong_loads")
    return errors
