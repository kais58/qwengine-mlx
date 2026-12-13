"""Find the exact concessions needed for 10x in the frozen weight-read model.

Grant either more cache credit per pass or more completed tokens before
the first event. Both relaxations can only decrease the minimum byte count.
Verify both sides of each crossover with the independent set-based checker.
"""

from dataclasses import dataclass
from fractions import Fraction
import json
from statistics import median

import numpy as np

import check_bound
from check_serial_limit import control
import traffic
from verify_wide import CASES, N, REFERENCE


def threshold(high, allowed):
    """First feasible nonnegative integer for a monotone predicate."""
    if high < 0 or not allowed(high):
        raise ValueError("no feasible endpoint")
    low = -1
    while high - low > 1:
        i = (low + high) // 2
        if allowed(i):
            high = i
        else:
            low = i
    return high


def median_fits(sizes, target, tokens, bandwidth):
    """Test the median of the six *rates*, even if some costs vanish."""
    if len(sizes) != 6 or min(sizes) < 0 or min(target, tokens, bandwidth) <= 0:
        raise ValueError("need six byte counts and positive rates")
    a, b = sorted(sizes)[2:4]
    # A zero lower bound puts no restriction on this request's rate.
    return a == 0 or tokens * bandwidth * (a + b) >= target * 2 * a * b


@dataclass
class Trace:
    bits: list
    rows: list
    caps: list
    lookups: list

    def cost(self, shared, expert, draft, credit, free, *, verify):
        proof = {} if verify else None
        options = dict(
            caps=self.caps, lookup=self.lookups, draft_bytes=draft, free_start=free
        )
        size, _ = traffic.optimum(
            self.bits, shared, expert, N, credit, certificate=proof, **options
        )
        if verify:
            checked = check_bound.certify(
                self.rows, shared, expert, N, credit, **proof, **options
            )
            if checked != size:
                raise ValueError("different optima")
        return size


def traces(prefix, profile, weights):
    p = REFERENCE / (prefix + "agreement.npz")
    r = REFERENCE / (profile + "-routes.npz")
    proof = json.loads((REFERENCE / (prefix + "drafter.json")).read_bytes())
    draft = proof["draft_bytes"]
    # Check digests, validity of all proposal lengths and previously
    # supplied certificates before reusing the two input arrays.
    check_bound.check(proof, weights, r, p, draft_bytes=draft)
    cases = []
    with (
        np.load(p, allow_pickle=False) as proposals,
        np.load(r, allow_pickle=False) as routes,
    ):
        for name in CASES:
            data, rounds = routes[name], routes[name + "_rounds"]
            ids = check_bound.committed(data, rounds)
            bits, _, _ = traffic.schedule(traffic.encode(data), rounds, 0, 0, 0)
            caps = traffic.proposal_caps(proposals[name], rounds)
            cases.append(Trace(bits, ids, caps, proposals[name][:, -1].tolist()))
    return cases, draft


def crossovers(cases, weights, draft, bandwidth, target):
    shared, expert = sum(weights["dense"].values()), weights["expert"]

    def cost(credit, free, verify=False):
        return [
            t.cost(shared, expert, draft, credit, free, verify=verify) for t in cases
        ]

    def fits(credit, free):
        return median_fits(cost(credit, free), target, N - 1, bandwidth)

    # Enough credit to cover any single row permits splitting into
    # singletons and makes the minimum external read count zero.
    for label, maximum, settings in (
        ("credit in bytes", weights["one_row"], lambda c: (c, 8)),
        ("free initial tokens", N - 1, lambda f: (0, f)),
    ):
        first = threshold(maximum, lambda x: fits(*settings(x)))
        sides = []
        for value in (first - 1, first):
            if value < 0:
                continue
            sizes = cost(*settings(value), verify=True)
            allowed = median_fits(sizes, target, N - 1, bandwidth)
            if allowed != (value == first):
                raise ValueError("incorrect threshold")
            if min(sizes) > 0:
                rate = median(Fraction((N - 1) * bandwidth, size) for size in sizes)
                if (rate >= target) != allowed:
                    raise ValueError("different median")
                sides.append(f"{float(rate):.10f}")
            else:
                sides.append("zero cost in at least one case")
        print(
            bandwidth,
            "B/s",
            draft,
            "draft bytes",
            label,
            f"{first:,}",
            *sides,
            flush=True,
        )


def main():
    weights = json.loads((REFERENCE / "weights.json").read_bytes())
    target = 10 * control()
    print("10x target", target, f"{float(target):.10f}")
    for prefix, profile in (("precision-", "precision"), ("", "verified")):
        cases, draft = traces(prefix, profile, weights)
        print(profile)
        for bandwidth in (546 * 10**9, 600 * 10**9):
            for fee in (0, draft):
                crossovers(cases, weights, fee, bandwidth, target)


if __name__ == "__main__":
    main()
