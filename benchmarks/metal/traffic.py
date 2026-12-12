"""Exact minimum weight traffic over all bounded, contiguous verification schedules.

This is a bound in an explicit model, not a bound on all inference algorithms.
The trace fixes layer routes. A pass streams every shared tensor and each
distinct selected expert once, even when reused by multiple rows in that pass.
State, outputs, rejected suffixes and compute are free. Optionally count
one drafter weight pass when a block needs a neural forecast.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def inventory(checkpoint):
    config = json.loads((checkpoint / "config.json").read_text())
    cfg = config["text_config"]
    assert config["quantization"] == {"bits": 4, "group_size": 64, "mode": "affine"}
    assert (
        cfg["num_hidden_layers"],
        cfg["num_experts"],
        cfg["num_experts_per_tok"],
    ) == (40, 256, 8)
    expected = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    sizes, expert_sizes, free = Counter(), Counter(), Counter()
    keys = set()
    for shard in set(expected.values()):
        with (checkpoint / shard).open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        for key, info in header.items():
            if key == "__metadata__":
                continue
            assert expected[key] == shard and key not in keys
            keys.add(key)
            start, end = info["data_offsets"]
            size = end - start
            if "ngram_embedding" in key or "embed_tokens" in key:
                assert size % info["shape"][0] == 0
                free["lookup_one_row"] += size // info["shape"][0]
                continue
            elif ".self_attn.indexer." in key:
                # All keys fit in the dense context on the short runs.
                # Give even the indexer cache updates away for free.
                free["indexer"] += size
                continue
            elif ".mlp.switch_mlp." in key:
                assert (
                    info["shape"][0] == cfg["num_experts"]
                    and size % cfg["num_experts"] == 0
                )
                expert_sizes[key.split(".")[2]] += size // cfg["num_experts"]
                continue
            elif ".mlp.gate.weight" in key:
                assert info["dtype"] == "BF16"
                size *= 2  # promoted to FP32 by load_engine
                group = "router"
            else:
                group = next(
                    (
                        name
                        for name in (
                            "lm_head",
                            "hyper_connection",
                            "linear_attn",
                            "self_attn",
                            "shared_expert",
                            "ple",
                        )
                        if name in key
                    ),
                    None,
                )
                if group is None:
                    raise ValueError(key)
            sizes[group] += size
    assert (
        keys == set(expected)
        and len(expert_sizes) == cfg["num_hidden_layers"]
        and len(set(expert_sizes.values())) == 1
    )
    expert = next(iter(expert_sizes.values()))
    return dict(
        dense=dict(sorted(sizes.items())),
        excluded=dict(sorted(free.items())),
        expert=expert,
        one_row=sum(sizes.values())
        + expert * cfg["num_hidden_layers"] * cfg["num_experts_per_tok"],
    )


def optimum(
    routes,
    shared,
    expert,
    width,
    credit=0,
    *,
    certificate=None,
    caps=None,
    free_start=0,
    lookup=None,
    draft_bytes=0,
):
    """Return exact minimum bytes and one optimal partition (no padded rounds).

    routes[t] is an integer bitset of (layer,expert) IDs. For every possible
    last block [i,j), extend the optimal prefix ending at i. Induction from
    the empty prefix proves optimality since all block costs are additive.
    For streaming, any prefix of up to free_start rows may cost zero, even
    if the measured predictors couldn't have produced it in one round.
    """
    if width < 1 or min(shared, expert, credit, draft_bytes) < 0:
        raise ValueError("invalid cost model")
    if not 0 <= free_start < len(routes):
        raise ValueError("invalid free prefix length")
    if caps is not None:
        if len(caps) != len(routes) or min(caps) < 1:
            raise ValueError("missing agreement lengths")
        width = min(width, max(caps))
    if draft_bytes and (
        lookup is None or len(lookup) != len(routes) or min(lookup) < 1
    ):
        raise ValueError("missing free lookup lengths")
    # The draft and target run in succession. Allow each a full independent
    # cache credit, even for the head they share.
    fee = max(0, draft_bytes - credit)
    cost, previous = [0] * (free_start + 1), [-1] * (free_start + 1)
    for j in range(free_start + 1, len(routes) + 1):
        union = 0
        best = None
        for i in range(j - 1, max(-1, j - width - 1), -1):
            union |= routes[i]
            if caps is not None and j - i > caps[i]:
                continue
            candidate = cost[i] + max(0, shared + expert * union.bit_count() - credit)
            if fee and j - i > lookup[i]:
                candidate += fee
            if best is None or candidate < best:
                best, split = candidate, i
        cost.append(best)
        previous.append(split)
    partition = []
    j = len(routes)
    while j > free_start:
        partition.append(j - previous[j])
        j = previous[j]
    if certificate is not None:
        certificate.update(potential=cost, witness=partition[::-1])
    return cost[-1], partition[::-1]


def encode(array):
    if array.dtype != np.uint8 or array.shape[1:] != (40, 8):
        raise ValueError("expected rows-by-40-by-8 uint8 routes")
    bits = [
        sum(1 << (layer * 256 + int(v)) for layer, ids in enumerate(row) for v in ids)
        for row in array
    ]
    if any(b.bit_count() != 320 for b in bits):
        raise ValueError("duplicate experts")
    return bits


def schedule(routes, rounds, shared, expert, credit):
    """Count the actual block schedule, both with and without rejected rows."""
    i = all_bytes = prefix_bytes = 0
    accepted = []
    for width, keep in rounds:
        width, keep = int(width), int(keep)
        if not 1 <= keep <= width or i + width > len(routes):
            raise ValueError("invalid acceptance schedule")
        union = 0
        for j in range(width):
            union |= routes[i + j]
            if j + 1 == keep:
                prefix_bytes += max(0, shared + expert * union.bit_count() - credit)
        all_bytes += max(0, shared + expert * union.bit_count() - credit)
        accepted.extend(routes[i : i + keep])
        i += width
    if i != len(routes):
        raise ValueError("unaccounted target evaluations")
    return accepted, prefix_bytes, all_bytes


def proposal_caps(proposals, rounds):
    """Even an oracle needs matching proposals before its bonus token.

    Permit any shorter prefix at zero extra cost. Include the actual
    acceptance lengths too, even if the recorded draft had a different KV
    rounding history from the one-row proposal sweep.
    """
    if (
        proposals.shape != (384, 8)
        or proposals.dtype != np.uint16
        or proposals.min() < 1
        or np.any(proposals[:, :7] > np.arange(2, 9))
        or np.any(proposals.max(axis=1) > np.arange(384, 0, -1))
    ):
        raise ValueError("invalid agreement lengths")
    caps = proposals.max(axis=1).tolist()
    start = 0
    for _, keep in rounds.tolist():
        caps[start] = max(caps[start], keep)
        start += keep
    if start != len(caps):
        raise ValueError("inconsistent agreement lengths")
    return caps


def analyze(
    sizes,
    traces,
    gb_s,
    credits,
    widths,
    *,
    certificates=None,
    proposals=None,
    free_start=0,
    draft_bytes=0,
):
    shared = sum(sizes["dense"].values())
    expert = sizes["expert"]
    evaluations = {k: encode(v) for k, v in traces.items() if not k.endswith("_rounds")}
    if gb_s <= 0 or not evaluations:
        raise ValueError("need positive bandwidth and at least one trace")
    limits = {}
    if draft_bytes and proposals is None:
        raise ValueError("neural cost requires a proposal table")
    if proposals is not None:
        if set(proposals) != set(evaluations):
            raise ValueError("proposals do not cover the trace")
        for case in evaluations:
            limits[case] = proposal_caps(proposals[case], traces[case + "_rounds"])
    result = {}
    for credit in credits:
        numbers = {}
        rows, actual = {}, {}
        for k, bits in evaluations.items():
            if k + "_rounds" in traces:
                rounds = traces[k + "_rounds"]
                rows[k], prefix, total = schedule(
                    bits, rounds, shared, expert, credit * 1024**2
                )
                if not free_start and not draft_bytes:
                    actual[k] = dict(
                        rounds=len(rounds),
                        scored=len(bits),
                        kept=len(rows[k]),
                        prefix_bytes=prefix,
                        all_bytes=total,
                        upper_tps=round(gb_s * 1e9 * len(rows[k]) / total, 3),
                    )
            else:
                rows[k] = bits
            if len(rows[k]) != 384:
                raise ValueError("expected 384 accepted tokens per case")
        if actual:
            numbers["observed_schedule"] = dict(
                cases=actual,
                pooled_upper_tps=round(
                    gb_s
                    * 1e9
                    * sum(r["kept"] for r in actual.values())
                    / sum(r["all_bytes"] for r in actual.values()),
                    3,
                ),
            )
        for width in widths:
            per_case = {}
            for case, route in rows.items():
                proof = None
                if certificates is not None:
                    proof = dict(case=case, width=width, credit_mib=credit)
                    certificates.append(proof)
                total, blocks = optimum(
                    route,
                    shared,
                    expert,
                    width,
                    credit * 1024**2,
                    certificate=proof,
                    caps=limits.get(case),
                    free_start=free_start,
                    lookup=proposals[case][:, -1].tolist() if draft_bytes else None,
                    draft_bytes=draft_bytes,
                )
                count = len(route) - bool(free_start)
                per_case[case] = dict(
                    min_bytes=total,
                    rounds=len(blocks),
                    upper_tps=round(gb_s * 1e9 * count / total, 3),
                )
            count = sum(len(r) - bool(free_start) for r in rows.values())
            numbers[width] = dict(
                pooled_upper_tps=round(
                    gb_s * 1e9 * count / sum(r["min_bytes"] for r in per_case.values()),
                    3,
                ),
                cases=per_case,
            )
        result[credit] = numbers
    return {
        "weights": sizes,
        "GB_s": gb_s,
        "free_start": free_start,
        "draft_bytes": draft_bytes,
        "constrained_by_proposals": bool(limits),
        "credit_MiB_per_block": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--inventory", type=Path)
    cli.add_argument("--routes", type=Path)
    cli.add_argument(
        "--proposals", type=Path, help="limit each start by measured agreement"
    )
    cli.add_argument(
        "--certificate", type=Path, help="write independently checkable byte bounds"
    )
    cli.add_argument("--gb-s", type=float, default=546)
    cli.add_argument(
        "--draft-bytes",
        type=int,
        default=0,
        help="dense weights of a separate neural proposal pass",
    )
    cli.add_argument(
        "--free-start",
        type=int,
        default=0,
        help="grant up to this many rows before the first event and score N-1 tokens",
    )
    cli.add_argument("--credits", type=int, nargs="+", default=[0, 128])
    cli.add_argument(
        "--widths",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32, 64, 128, 384],
    )
    args = cli.parse_args()
    sizes = (
        inventory(args.checkpoint)
        if args.checkpoint
        else json.loads(args.inventory.read_text())
    )
    if args.routes:
        proofs = [] if args.certificate else None
        proposals = None
        if args.proposals:
            with np.load(args.proposals, allow_pickle=False) as data:
                proposals = dict(data)
        with np.load(args.routes, allow_pickle=False) as traces:
            results = analyze(
                sizes,
                traces,
                args.gb_s,
                args.credits,
                args.widths,
                certificates=proofs,
                proposals=proposals,
                free_start=args.free_start,
                draft_bytes=args.draft_bytes,
            )
        if args.certificate:
            proof = dict(
                routes_sha256=hashlib.sha256(args.routes.read_bytes()).hexdigest(),
                free_start=args.free_start,
                bounds=proofs,
            )
            if args.draft_bytes:
                proof["draft_bytes"] = args.draft_bytes
            if args.proposals:
                proof["proposals_sha256"] = hashlib.sha256(
                    args.proposals.read_bytes()
                ).hexdigest()
            with args.certificate.open("x") as f:
                json.dump(proof, f, separators=(",", ":"))
                f.write("\n")
        print(json.dumps(results, indent=2))
    elif args.certificate or args.proposals or args.draft_bytes:
        cli.error("--certificate, --draft-bytes and --proposals require --routes")
    else:
        print(json.dumps(sizes, indent=2))
