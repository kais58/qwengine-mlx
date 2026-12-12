"""Check the analytical bound by enumerating all small partitions."""

import itertools
import random
import sys
import unittest
from functools import reduce
from operator import or_
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
from check_bound import certify  # noqa: E402
from traffic import encode, optimum, proposal_caps, schedule  # noqa: E402


def cost(routes, blocks, shared, expert, credit):
    i = total = 0
    for width in blocks:
        union = reduce(or_, routes[i : i + width])
        total += max(0, shared + expert * union.bit_count() - credit)
        i += width
    return total


def partitions(n, width):
    for cuts in itertools.product([False, True], repeat=n - 1):
        points = [0] + [i + 1 for i, c in enumerate(cuts) if c] + [n]
        blocks = [b - a for a, b in zip(points, points[1:])]
        if max(blocks) <= width:
            yield blocks


class TrafficTests(unittest.TestCase):
    def test_streaming_allows_every_start_and_checks_free_edges(self):
        # Starting with two free tokens can be worse than starting with
        # just one. Only position one has a long, correct forecast.
        caps = [1, 4, 1, 1, 1]
        rows = [{i} for i in range(5)]
        proof = {}
        best, blocks = optimum(
            [1, 2, 4, 8, 16], 10, 1, 4, caps=caps, free_start=2, certificate=proof
        )
        self.assertEqual((best, blocks), (14, [4]))
        self.assertEqual(
            certify(rows, 10, 1, 4, 0, **proof, caps=caps, free_start=2), 14
        )
        for k in (0, 5):
            with self.assertRaises(ValueError):
                certify(rows, 10, 1, 4, 0, **proof, caps=caps, free_start=k)
        proof["potential"][2] += 1
        with self.assertRaises(ValueError):
            certify(rows, 10, 1, 4, 0, **proof, caps=caps, free_start=2)

    def test_each_position_gets_the_best_of_available_and_actual_proposals(self):
        proposals = np.ones((384, 8), dtype=np.uint16)
        proposals[2, 2] = 4
        proposals[6, 7] = 19
        rounds = np.array([[4, 2], [4, 4], [22, 11]] + [[1, 1]] * (384 - 17))
        caps = proposal_caps(proposals, rounds)
        self.assertEqual(caps[:7], [2, 1, 4, 1, 1, 1, 19])
        for i, j, value in ((0, 0, 3), (0, 1, 0), (383, 7, 2)):
            corrupt = proposals.copy()
            corrupt[i, j] = value
            with self.assertRaises(ValueError):
                proposal_caps(corrupt, rounds)

    def test_bounded_plans_match_enumeration_with_rejections(self):
        rng = random.Random(387)
        for n in range(1, 10):
            rows = [rng.getrandbits(12) for _ in range(n)]
            caps = [rng.randint(1, n - i) for i in range(n)]
            candidates = [
                p
                for p in partitions(n, 8)
                if all(w <= caps[sum(p[:i])] for i, w in enumerate(p))
            ]
            best = min(cost(rows, p, 15, 2, 3) for p in candidates)
            proof = {}
            result, _ = optimum(rows, 15, 2, 8, 3, certificate=proof, caps=caps)
            self.assertEqual(result, best)
            expert_sets = [{b for b in range(12) if row & 1 << b} for row in rows]
            self.assertEqual(
                certify(expert_sets, 15, 2, 8, 3, **proof, caps=caps), best
            )

    def test_separate_neural_pass_matches_enumeration(self):
        rng = random.Random(108)
        for n in range(1, 10):
            rows = [rng.getrandbits(10) for _ in range(n)]
            expert_sets = [{b for b in range(10) if row & (1 << b)} for row in rows]
            lookup = [rng.randint(1, min(n - i, 3)) for i in range(n)]
            caps = [rng.randint(low, n - i) for i, low in enumerate(lookup)]
            for credit in (0, 3, 11, 50):
                trials = []
                for partition in partitions(n, 6):
                    start, extra = 0, 0
                    for width in partition:
                        if width > caps[start]:
                            break
                        if width > lookup[start]:
                            extra += max(0, 11 - credit)
                        start += width
                    else:
                        trials.append(cost(rows, partition, 15, 2, credit) + extra)
                options = dict(caps=caps, lookup=lookup, draft_bytes=11)
                proof = {}
                amount, _ = optimum(
                    rows, 15, 2, 6, credit, certificate=proof, **options
                )
                self.assertEqual(amount, min(trials))
                self.assertEqual(
                    certify(expert_sets, 15, 2, 6, credit, **proof, **options), amount
                )

    def test_neural_cost_cannot_be_added_to_a_free_lookup(self):
        proof = {}
        result, _ = optimum(
            [1, 2], 20, 2, 2, 3, certificate=proof, lookup=[1, 1], draft_bytes=9
        )
        self.assertEqual(result, 27)
        with self.assertRaisesRegex(ValueError, "lower bound"):
            certify([{0}, {1}], 20, 2, 2, 3, **proof, lookup=[2, 1], draft_bytes=9)
        with self.assertRaisesRegex(ValueError, "lookup"):
            optimum([1, 2], 20, 2, 2, 3, draft_bytes=9)

    def test_oracle_cannot_step_past_a_correction(self):
        rows = [{1}, {2}, {3}, {4}]
        caps = [1, 3, 1, 1]
        proof = {}
        target, blocks = optimum([1, 2, 4, 8], 12, 5, 4, caps=caps, certificate=proof)
        self.assertEqual(blocks, [1, 3])
        self.assertEqual(certify(rows, 12, 5, 4, 0, **proof, caps=caps), target)
        self.assertEqual(target, 44)
        with self.assertRaisesRegex(ValueError, "agreement"):
            certify(rows, 12, 5, 4, 0, proof["potential"], [4], caps)

    def test_independent_checker_rejects_false_bound_and_witness(self):
        proof = {}
        optimum([1, 1, 2], 12, 5, 2, certificate=proof)
        rows = [{0}, {0}, {1}]
        self.assertEqual(certify(rows, 12, 5, 2, 0, **proof), 34)
        with self.assertRaisesRegex(ValueError, "witness"):
            certify(rows, 12, 5, 2, 0, proof["potential"], [1, 2])
        proof["potential"][2] += 1
        with self.assertRaisesRegex(ValueError, "lower bound"):
            certify(rows, 12, 5, 2, 0, **proof)

    def test_optimum_matches_exhaustive(self):
        rng = random.Random(297)
        for n in range(1, 10):
            routes = [rng.getrandbits(10) for _ in range(n)]
            for width in range(1, n + 1):
                for credit in (0, 10, 30):
                    actual, blocks = optimum(routes, 9, 3, width, credit)
                    self.assertEqual(sum(blocks), n)
                    self.assertLessEqual(max(blocks), width)
                    self.assertEqual(actual, cost(routes, blocks, 9, 3, credit))
                    self.assertEqual(
                        actual,
                        min(
                            cost(routes, b, 9, 3, credit) for b in partitions(n, width)
                        ),
                    )

    def test_layer_id_matters(self):
        routes = np.tile(np.arange(8, dtype=np.uint8), (1, 40, 1))
        self.assertEqual(encode(routes)[0].bit_count(), 320)
        routes[0, 20, 2] = 4
        with self.assertRaises(ValueError):
            encode(routes)

    def test_rejected_experts(self):
        self.assertEqual(
            schedule([1, 2, 4, 3], [(3, 2), (1, 1)], 10, 2, 1), ([1, 2, 3], 26, 28)
        )
        for invalid in [[(3, 3)], [(3, 4), (1, 1)], [(5, 2)], [(3, 0), (1, 1)]]:
            with self.assertRaises(ValueError):
                schedule([1, 2, 4, 3], invalid, 10, 2, 1)


if __name__ == "__main__":
    unittest.main()
