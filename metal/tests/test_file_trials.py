"""Pin the upstream workload and check single-worker accounting."""

from contextlib import ExitStack
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from compare_lookup import compare  # noqa: E402
from lookup_suite import cases, check_work, digest, measure, payload  # noqa: E402
from lookup_worker import monitor  # noqa: E402


def counts():
    return dict(
        requests=1,
        prompt=10,
        computed=10,
        cached=0,
        steps=2,
        draft_rounds=1,
        draft_proposed=3,
        draft_accepted=1,
        lookup_rounds=1,
        lookup_proposed=5,
        lookup_accepted=4,
        committed=7,
    )


class Files(unittest.TestCase):
    def test_upstream_request_and_reference_hashes(self):
        files, bodies = sha256(), sha256()
        for trial in range(1, 9):
            rows = list(cases(trial))
            self.assertEqual(len(rows), 8)
            for _, temp, prompt, target in rows:
                for text in (prompt, target):
                    files.update(sha256(text.encode()).digest())
                body = payload("qwen4", prompt, temp)
                bodies.update(json.dumps(body, sort_keys=True).encode())
        self.assertEqual(
            files.hexdigest(),
            "c2660e1d56db2fb40f928592af7af1a3eeb0a33c6a2cddcbcb6500150159f4fd",
        )
        self.assertEqual(
            bodies.hexdigest(),
            "3924bab05b3834091ff13d8b159ac79d62d4a257ac9844c8b1bebd3750d773c4",
        )

    def test_byte_exact_and_complete(self):
        body = payload("qwen4", "prompt", 0)
        choice = dict(finish_reason="stop", message=dict(content="rows"))
        ans = dict(
            model="qwen4",
            choices=[choice],
            usage=dict(
                prompt_tokens=10,
                completion_tokens=8,
                total_tokens=18,
                prompt_tokens_details=dict(cached_tokens=0),
            ),
        )

        def result(expected=8):
            return measure(ans, body, "rows", (10, expected), counts(), "matching")

        self.assertTrue(result()["correct"])
        self.assertFalse(result(7)["correct"])
        choice["finish_reason"] = "length"
        self.assertFalse(result()["correct"])
        choice["finish_reason"] = "stop"
        choice["message"]["content"] = "rows\n"
        row = result()
        self.assertFalse(row["correct"])
        self.assertNotEqual(row["answer_sha256"], row["target_sha256"])
        choice["message"]["reasoning_content"] = "x"
        with self.assertRaises(ValueError):
            result()
        choice["message"].pop("reasoning_content")
        ans["usage"]["total_tokens"] -= 1
        with self.assertRaises(ValueError):
            result()

    def test_wrong_counts_and_wrong_mode(self):
        check_work(counts(), 10, 8, "fast", 1)
        for key, value in [
            ("requests", 2),
            ("prompt", 12),
            ("computed", 9),
            ("cached", 1),
            ("draft_accepted", 10),
            ("lookup_accepted", -1),
            ("steps", 1),
            ("committed", 8),
            ("draft_rounds", True),
            ("lookup_rounds", 0),
            ("lookup_proposed", 0),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_work(dict(counts(), **{key: value}), 10, 8, "fast", 1)
        for mode, temperature in (("original", 0), ("matching", 1)):
            with self.assertRaises(ValueError):
                check_work(counts(), 10, 8, mode, temperature)

    def test_restart_pairs_include_misses(self):
        rows = [
            dict(
                model="qwen4",
                profile="fast",
                trial=i,
                kind=kind,
                temperature=temp,
                ns=30000,
                prompt_sha256=digest(prompt),
                target_sha256=digest(target),
                answer_sha256=digest(target),
                prompt=10,
                tokens=8,
                expected=8,
                finish="stop",
                correct=True,
                work=counts(),
            )
            for i in (1, 2)
            for kind, temp, prompt, target in cases(i)
        ]
        newer = [dict(r, ns=10000 if r["trial"] == 1 else 20000) for r in rows]
        newer[5].update(answer_sha256=digest("miss"), correct=False)
        result = compare(rows, newer, 2)
        self.assertEqual(result["all"]["candidate"]["correct"], 15)
        self.assertEqual(result["all"]["wins"], 2)
        self.assertEqual(result["greedy"]["median_ratio"], 2.25)
        self.assertEqual(result["sampled"]["candidate"]["correct"], 7)
        for changed in (
            newer[1:],
            newer[::-1],
            [*newer[:5], dict(newer[5], correct=True), *newer[6:]],
        ):
            with self.assertRaises(ValueError):
                compare(rows, changed, 2)

    def test_worker_records(self):
        from qwengine_mlx.speculative import VerifiedRow

        for enabled in (False, True):
            item = SimpleNamespace(
                request=SimpleNamespace(tokens=list(range(10))),
                num_computed=9,
                num_cached=0,
                num_generated=0,
            )
            row = SimpleNamespace(verify=SimpleNamespace(width=0))

            def block(row, i, room, lookup):
                row.verify.width = 6 if lookup else 4
                return [1] * (5 if lookup else 2)

            def decode():
                tokens = [1]
                if enabled and item.num_generated:
                    proposal = [1] * 5 if item.num_generated == 3 else []
                    tokens = VerifiedRow._block(row, item.num_generated, 12, proposal)
                return ((item, t, ()) for t in tokens)

            queue = SimpleNamespace(
                add=lambda g: None, drop=lambda g: None, decode=decode
            )
            if enabled:
                queue.lookup_width = 768
            log = StringIO()
            with ExitStack() as stack:
                stack.enter_context(patch.object(VerifiedRow, "_block", block))
                monitor(queue, log, stack)
                for _ in range(2):
                    item.num_generated = 0
                    queue.add(item)
                    with self.assertRaises(RuntimeError):
                        queue.add(item)
                    while item.num_generated < 8:
                        for _ in queue.decode():
                            item.num_generated += 1
                    queue.drop(item)
            records = list(map(json.loads, log.getvalue().splitlines()))
            self.assertEqual(len(records), 2)
            for w in records:
                if enabled:
                    self.assertEqual(w, counts())
                else:
                    self.assertEqual(w["steps"], 7)
                    check_work(w, 10, 8, "original", 1)
                    check_work(w, 10, 8, "matching", 1)


if __name__ == "__main__":
    unittest.main()
