"""Verify the offline prompt reader, row ordering, padding and end handling."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
import parallel_decode as many  # noqa: E402


class Next:
    """The next token is the current ID plus one, independently in each row."""

    def __init__(self):
        self.prefix = []
        self.steps = 0

    def model(self, x, cache):
        self.prefix.append(x.tolist())

    def __call__(self, x, cache):
        self.steps += 1
        return (mx.arange(10) == x[..., None] + 1).astype(mx.bfloat16)

    def make_cache(self):
        return []


class OfflineTests(unittest.TestCase):
    def test_lines(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "rows.jsonl"
            p.write_text('"test"\n"one\\ntwo"\n"三"\n')
            self.assertEqual(many.read(p), ["test", "one\ntwo", "三"])
            for bad in ("", '"prompt"\n[]', '"prompt"\ninvalid', '"   "', "null"):
                p.write_text(bad)
                with self.assertRaises(ValueError):
                    many.read(p)

    def test_reject_overlong_prompt_before_loading_weights(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **opts):
                return range(len(messages[0]["content"]))

        self.assertEqual(many.tokenize(Tokenizer(), ["aa"], 254), [[0, 1]])
        with self.assertRaisesRegex(ValueError, "prompt 2"):
            many.tokenize(Tokenizer(), ["ab", "abc"], 254)

    def test_batch_order_and_identity(self):
        for limit in (1, 64, 128, 192, 224, 256):
            for n in (1, 127, 128, 155, 224, 225, 256, 370, 385, 421, 518, 1852):
                rows = [[0] * ((13 * i) % 97) for i in range(n)]
                partitions = list(many.batches(rows, limit))
                self.assertEqual(len(partitions), (n + limit - 1) // limit)
                self.assertTrue(all(0 < len(p) <= limit for p in partitions))
                order = [i for part in partitions for i in part]
                self.assertEqual(order, sorted(range(n), key=lambda i: len(rows[i])))
                if n >= 128 * len(partitions):
                    self.assertGreaterEqual(min(map(len, partitions)), 128)
        with self.assertRaises(ValueError):
            list(many.batches([], 257))

    def test_pad_only_before_last_token(self):
        lengths, pad, prefix, last = many.prepare([[1, 2], [3, 4, 5, 6]], 8)
        self.assertEqual(lengths, [1, 3])
        self.assertEqual(pad, [2, 0])
        self.assertEqual(prefix, [[1, 0, 0], [3, 4, 5]])
        self.assertEqual(last, [[2], [6]])
        many.prepare([[2, 3]], 254)
        for bad, n in (
            ([[2, 3]], 255),
            ([[1, 2]], 0),
            ([], 2),
            ([[1]], 8),
            ([[1, 2]] * 257, 4),
        ):
            with self.assertRaises(ValueError):
                many.prepare(bad, n)

    def test_stop_per_row_and_no_padding_credit(self):
        model = Next()
        rows, t = many.decode(model, [[4, 3, 1, 1], [5, 7, 3, 3]], {4}, 6)
        self.assertEqual(rows, [[2, 3], []])
        self.assertEqual(model.prefix, [[[4, 3], [5, 7]], [[1], [3]]])
        self.assertEqual((t["stops"], t["input_tokens"], t["padded"]), (2, 8, 0))
        self.assertEqual(len(t["clock_ns"]), 3)
        # A single queued next token can be in flight when the last row ends.
        self.assertLessEqual(model.steps, 4)
        self.assertGreaterEqual(t["end_ns"], t["clock_ns"][-1])
        rows, t = many.decode(Next(), [[4, 1], [5, 3]], {4}, 1)
        self.assertEqual(rows, [[2], []])
        self.assertEqual(t["stops"], 1)

    def test_variable_prompt_lengths(self):
        model = Next()
        rows, t = many.decode(model, [[5, 2], [1, 5, 7, 1]], {9}, 3)
        self.assertEqual(model.prefix, [[[5, 0], [1, 5]], [[0], [7]]])
        self.assertEqual(rows, [[3, 4, 5], [2, 3, 4]])
        self.assertEqual((t["stops"], t["input_tokens"], t["padded"]), (0, 6, 2))

    def test_device_budget(self):
        info = dict(device_name="Apple M4 Max", memory_size=64 * 2**30)
        many.check_device(info, 224)
        with self.assertRaises(ValueError):
            many.check_device(info, 225)
        info["max_recommended_working_set_size"] = 56 * 2**30
        many.check_device(info, 256)
        self.assertEqual(many.budget(224), 47.5 * 2**30)
        self.assertEqual(many.budget(256), 50 * 2**30)
