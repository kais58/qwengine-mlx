"""Check byte-bound certificates without running the optimizer or loading MLX."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


def certify(
    rows,
    shared,
    expert,
    width,
    credit,
    potential,
    witness,
    caps=None,
    free_start=0,
    *,
    lookup=None,
    draft_bytes=0,
):
    """Check a lower bound on every partition and a matching feasible witness."""
    if (
        width < 1
        or credit < 0
        or len(potential) != len(rows) + 1
        or potential[0] != 0
        or any(type(v) is not int for v in potential + witness)
        or type(free_start) is not int
        or not 0 <= free_start < len(rows)
        or any(value > 0 for value in potential[: free_start + 1])
        or not 0 <= len(rows) - sum(witness) <= free_start
        or any(not 1 <= w <= width for w in witness)
    ):
        raise ValueError("invalid certificate")

    if type(draft_bytes) is not int or draft_bytes < 0:
        raise ValueError("invalid draft charge")
    if draft_bytes and (lookup is None or len(lookup) != len(rows) or min(lookup) < 1):
        raise ValueError("missing lookup coverage")

    def price(ids, start, length):
        amount = max(0, shared + expert * len(ids) - credit)
        if draft_bytes and lookup[start] < length:
            amount += max(0, draft_bytes - credit)
        return amount

    limits = [width] * len(rows) if caps is None else [min(width, x) for x in caps]
    if len(limits) != len(rows) or min(limits) < 1:
        raise ValueError("invalid caps")

    # Summing these inequalities along ANY legal partition telescopes to
    # potential[n] <= its cost. Include even non-greedy short last blocks.
    for i in range(len(rows)):
        ids = set()
        for j in range(i + 1, min(len(rows), i + limits[i]) + 1):
            ids.update(rows[j - 1])
            if potential[j] - potential[i] > price(ids, i, j - i):
                raise ValueError(f"invalid lower bound on [{i}, {j})")
    offset = len(rows) - sum(witness)
    total = 0
    for w in witness:
        if w > limits[offset]:
            raise ValueError("witness exceeds measured agreement")
        total += price(set().union(*rows[offset : offset + w]), offset, w)
        offset += w
    if total != potential[-1]:
        raise ValueError("witness does not attain lower bound")
    return total


def committed(routes, rounds):
    if routes.dtype != np.uint8 or routes.shape[1:] != (40, 8):
        raise ValueError("expected one row of eight experts per layer")
    ids = routes.astype(int) + 256 * np.arange(40)[:, None]
    rows = [set(row) for row in ids.reshape(len(routes), 320).tolist()]
    if any(len(s) != 320 for s in rows):
        raise ValueError("duplicate expert")
    if rounds is None:
        return rows
    if rounds.dtype != np.uint16 or rounds.shape[1:] != (2,):
        raise ValueError("invalid schedule")
    kept = []
    start = 0
    for width, count in rounds.tolist():
        if not 1 <= count <= width:
            raise ValueError("invalid round")
        kept.extend(rows[start : start + count])
        start += width
    if start != len(rows):
        raise ValueError("missing rows")
    return kept


def check(proof, inventory, routes, proposals=None, *, draft_bytes=0):
    if proof.get("draft_bytes", 0) != draft_bytes or (draft_bytes and not proposals):
        raise ValueError("wrong drafter cost model")
    if proof["routes_sha256"] != hashlib.sha256(routes.read_bytes()).hexdigest():
        raise ValueError("wrong trace file")
    shared = sum(inventory["dense"].values())
    expert = inventory["expert"]
    if shared <= 0 or expert <= 0 or shared + 320 * expert != inventory["one_row"]:
        raise ValueError("invalid inventory")
    limits = {}
    lookup = {}
    digest = hashlib.sha256(proposals.read_bytes()).hexdigest() if proposals else None
    if digest != proof.get("proposals_sha256"):
        raise ValueError("wrong proposal file")
    with np.load(routes, allow_pickle=False) as data:
        cases = {
            k: committed(data[k], data.get(k + "_rounds"))
            for k in data.files
            if not k.endswith("_rounds")
        }
        if proposals:
            with np.load(proposals, allow_pickle=False) as lens:
                if set(lens) != set(cases):
                    raise ValueError("missing cases")
                for case, rows in cases.items():
                    p = lens[case]
                    if p.shape != (len(rows), 8) or p.dtype != np.uint16:
                        raise ValueError("invalid proposal table")
                    caps = []
                    for i, lengths in enumerate(p.tolist()):
                        widths = [2, 3, 4, 5, 6, 7, 8, len(rows)]
                        if any(
                            not 1 <= c <= min(w, len(rows) - i)
                            for c, w in zip(lengths, widths, strict=True)
                        ):
                            raise ValueError("invalid agreement")
                        caps.append(max(lengths))
                    i = 0
                    for _, n in data[case + "_rounds"].tolist():
                        caps[i] = max(n, caps[i])
                        i += n
                    limits[case] = caps
                    lookup[case] = p[:, -1].tolist()
    if not cases or any(len(rows) != 384 for rows in cases.values()):
        raise ValueError("missing tokens")
    costs = defaultdict(dict)
    seen = set()
    for p in proof["bounds"]:
        key = p["width"], p["credit_mib"]
        case = p["case"]
        if (key, case) in seen:
            raise ValueError("duplicate case")
        seen.add((key, case))
        costs[key][case] = certify(
            cases[case],
            shared,
            expert,
            key[0],
            key[1] * 1024**2,
            p["potential"],
            p["witness"],
            limits.get(case),
            proof.get("free_start", 0),
            lookup=lookup.get(case),
            draft_bytes=draft_bytes,
        )
    if not seen or len(seen) != len(costs) * len(cases):
        raise ValueError("incomplete proof")
    return costs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("certificate", type=Path)
    cli.add_argument("inventory", type=Path)
    cli.add_argument("routes", type=Path)
    cli.add_argument("--proposals", type=Path)
    cli.add_argument("--gb-s", type=float, default=546)
    cli.add_argument("--draft-bytes", type=int, default=0)
    args = cli.parse_args()
    proof = json.loads(args.certificate.read_text())
    costs = check(
        proof,
        json.loads(args.inventory.read_text()),
        args.routes,
        args.proposals,
        draft_bytes=args.draft_bytes,
    )

    def upper(count, size):
        return count * args.gb_s * 1e9 / size if size else float("inf")

    print("Certified minima and conditional throughput ceilings in tok/s")
    free_start = proof.get("free_start", 0)
    n = 383 if free_start else 384
    if free_start:
        print(f"Streaming, up to {free_start} target rows free at the first event")
    for (width, credit), per_case in sorted(costs.items()):
        total = sum(per_case.values())
        pooled = upper(n * len(per_case), total)
        typical = median(upper(n, size) for size in per_case.values())
        print(
            f"W={width:3d} credit={credit:3d} MiB  {total:16,d} B  "
            f"pooled {pooled:9.3f}  median {typical:9.3f}"
        )
