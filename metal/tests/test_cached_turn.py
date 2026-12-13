"""Keep MLX's ownership and cancellation rules across a cached turn."""

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from mlx_lm.models.cache import LRUPromptCache
from mlx_lm.server_v2.engine.core import _Worker
from mlx_lm.server_v2.engine.generations import Generation
from mlx_lm.server_v2.engine.protocol import FinishReason, Request

from qwengine_mlx.prefix_cache import (
    RecurrentPromptTrie,
    allow_cached_turn,
    learn_branches,
)


class DecodeSlots(set):
    @property
    def is_full(self):
        return len(self) == self.limit

    def add(self, generation, **options):
        if self.is_full:
            raise ValueError("no slots left")
        super().add(generation)

    drop = set.remove


def generation(handle, tokens, limit=32):
    return Generation(
        handle=handle,
        request=Request(tokens),
        max_tokens=limit,
        detokenizer=None,
        text_reader=None,
        stop_reader=None,
        eos_token_ids=frozenset(),
    )


def setup(step=1024, slots=1):
    w = _Worker.__new__(_Worker)
    w.rank = 0
    w._xtc_special_tokens = ()
    w._config = SimpleNamespace(prefill_step_size=step, decode_concurrency=slots)
    w._model = SimpleNamespace(make_cache=lambda: [])
    store = w._cache_store = LRUPromptCache(max_size=8)
    store._trie = RecurrentPromptTrie()
    w._store_cache = Mock()
    w._waiting = deque()
    w._events = []
    w._decoding = DecodeSlots()
    w._decoding.limit = slots
    w._prefilling = None
    w._generations = {}

    def chunk(g, n):
        size = min(len(g.request.tokens) - 1 - g.num_prefilled, n)
        g.num_prefilled += size
        return size

    w._prefill_chunk = chunk
    learn_branches(w, record=True)
    allow_cached_turn(w)
    return w


def queue(w, g):
    w._generations[g.handle] = g
    w._waiting.append(g)


class WarmTests(unittest.TestCase):
    def test_one_turn_resume_and_no_sibling_jump(self):
        w = setup()
        head = generation(0, [1] * 8193)
        # An unaligned branch is still needed after the temporary handover.
        w._cache_store.insert_cache(None, [1] * 4048 + [2], [], nbytes=1)
        w._cache_store.insert_cache(None, [3] * 4096, [], nbytes=1)
        queue(w, head)
        w._prefill_step()
        self.assertEqual(head._qw_branch_position, 4048)
        w._cache_store.insert_cache(None, [1] * 1024, [], nbytes=1)
        sibling = generation(1, [1] * 1024 + [3, 4])
        first = generation(2, [3] * 4096 + [4] * 514, 64)
        second = generation(3, [3] * 4096 + [5])
        for item in (sibling, first, second):
            queue(w, item)
        w._prefill_step()
        self.assertIs(w._prefilling, head)
        self.assertEqual(head._qw_branch_position, 4048)
        self.assertEqual((first.num_cached, first.num_computed), (4096, 513))
        self.assertEqual(w._decoding, {first})
        self.assertEqual(list(w._waiting), [sibling, second])
        w._prefill_step()
        self.assertEqual(head.num_prefilled, 1024)
        w._cancel(first.handle)
        w._prefill_step()
        self.assertEqual(head.num_prefilled, 2048)
        self.assertFalse(w._decoding)
        self.assertEqual(list(w._waiting), [sibling, second])

    def test_cancel_suspended_or_waiting_request(self):
        w = setup()
        head = generation(0, [1] * 8193)
        warm = generation(1, [2] * 4097)
        waiting = generation(2, [3] * 4097)
        w._cache_store.insert_cache(None, [2] * 4096, [], nbytes=1)
        for item in (head, warm, waiting):
            queue(w, item)
        w._prefill_step()
        w._prefill_step()
        self.assertEqual(w._decoding, {warm})
        for item in (head, waiting, warm):
            w._cancel(item.handle)
        self.assertIsNone(w._prefilling)
        self.assertFalse(w._decoding or w._waiting or w._generations)
        self.assertEqual([e.reason for _, e in w._events], [FinishReason.CANCELLED] * 3)
        w._store_cache.assert_called_once_with(head.prompt_cache, [1] * 1024)

    def test_three_edits_bracket_every_borrowed_chunk_with_scan_work(self):
        for tails in ((383, 643, 932), (932, 1744, 2139)):
            w = setup()
            scan = generation(0, [1] * 20864)
            queue(w, scan)
            w._prefill_step()
            edits = []
            for i, tail in enumerate((*tails, 0), 2):
                w._cache_store.insert_cache(None, [i] * 20480, [], nbytes=1)
                edit = generation(i, [i] * 20480 + [7] * (tail + 1), 96)
                queue(w, edit)
                edits.append(edit)

            expected = 1024
            for edit, tail in zip(edits, tails):
                for chunk in range(0, tail, 1024):
                    w._prefill_step()
                    self.assertIs(w._prefilling, scan)
                    self.assertEqual(scan.num_prefilled, expected)
                    self.assertEqual(edit.num_cached, 20480)
                    self.assertEqual(edit.num_computed, min(chunk + 1024, tail))
                    if chunk + 1024 >= tail:
                        self.assertEqual(w._decoding, {edit})
                        w._cancel(edit.handle)
                    else:
                        self.assertFalse(w._decoding)
                    w._prefill_step()
                    expected += 1024
                    self.assertEqual(scan.num_prefilled, expected)
            w._prefill_step()
            self.assertEqual(scan.num_prefilled, expected + 1024)
            self.assertEqual(list(w._waiting), [edits[-1]])
            self.assertEqual(edits[-1].num_prefilled, 0)

    def test_six_step_cap_and_bounded_reply(self):
        w = setup()
        scan = generation(0, [1] * 24577)
        w._cache_store.insert_cache(None, [2] * 8192, [], nbytes=1)
        queue(w, scan)
        w._prefill_step()
        too_long = generation(1, [2] * 8192 + [3] * 3074)
        too_many = generation(2, [2] * 8192 + [3], 129)
        a, b = [generation(i, [2] * 8192 + [i] * 3073, 128) for i in (3, 4)]
        extra = generation(5, [2] * 8192 + [3], 1)
        for g in (too_long, too_many, a, b, extra):
            queue(w, g)
        for g in (a, b):
            for _ in range(5):
                w._prefill_step()
            self.assertEqual(w._decoding, {g})
            w._cancel(g.handle)
            w._prefill_step()
        w._prefill_step()
        self.assertEqual(scan.num_prefilled, 8192)
        self.assertEqual(list(w._waiting), [too_long, too_many, extra])
        self.assertFalse(w._decoding)

    def test_cancel_during_three_step_turn(self):
        for cancel_head in (False, True):
            for after in (1, 2, 3, 4):
                w = setup()
                head = generation(0, [1] * 20864)
                warm = generation(1, [2] * 8192 + [3] * 2140, 96)
                w._cache_store.insert_cache(None, [2] * 8192, [], nbytes=1)
                for g in (head, warm):
                    queue(w, g)
                for _ in range(after + 1):
                    w._prefill_step()
                w._cancel(head.handle if cancel_head else warm.handle)
                for _ in range(3):
                    w._prefill_step()
                self.assertFalse(w._waiting)
                if cancel_head:
                    self.assertIsNone(w._prefilling)
                    self.assertEqual(w._decoding, {warm})
                    self.assertEqual(warm.num_computed, 2139)
                else:
                    self.assertIs(w._prefilling, head)
                    self.assertFalse(w._decoding)
                    self.assertEqual(warm.num_computed, ((after + 1) // 2) * 1024)

    def test_no_new_priority_after_admission(self):
        for tail, cap in ((1025, 1), (1, 65), (1, 32)):
            w = setup()
            head = generation(0, [1] * 8193)
            sibling = generation(1, [2] * 4096 + [3] * (tail + 1), cap)
            for item in (head, sibling):
                queue(w, item)
            w._prefill_step()
            if cap != 32:
                w._cache_store.insert_cache(None, [2] * 4096, [], nbytes=1)
            w._prefill_step()
            if cap == 32:
                w._cache_store.insert_cache(None, [2] * 4096, [], nbytes=1)
            w._prefill_step()
            self.assertFalse(w._decoding)
            self.assertEqual(head.num_prefilled, 3072)
            self.assertEqual(list(w._waiting), [sibling])

    def test_preserve_running_decode_and_mixed_chunk_size(self):
        w = setup(step=256, slots=3)
        live = generation(0, [4, 5], 200)
        w._decoding.add(live)
        head = generation(1, [1] * 8193)
        too_long = generation(2, [2] * 4096 + [4] * 258)
        warm = generation(3, [2] * 4096 + [3] * 257)
        w._cache_store.insert_cache(None, [2] * 4096, [], nbytes=1)
        for item in (head, too_long, warm):
            queue(w, item)
        w._prefill_step()
        w._prefill_step()
        self.assertEqual(w._decoding, {live, warm})
        self.assertEqual(warm.num_computed, 256)
        self.assertEqual(head.num_prefilled, 256)
        w._prefill_step()
        self.assertEqual(head.num_prefilled, 512)
        self.assertEqual(list(w._waiting), [too_long])

    def test_decode_on_both_sides_of_borrowed_prefill(self):
        for tail in (0, 192, 256, 257, 512):
            with self.subTest(tail=tail):
                w = setup(step=256, slots=3)
                live = generation(0, [4, 5], 200)
                w._decoding.add(live)
                head = generation(1, [1] * 8193)
                warm = generation(2, [2] * 4096 + [3] * (tail + 1))
                w._cache_store.insert_cache(None, [2] * 4096, [], nbytes=1)
                calls = []
                original = w._prefill_request

                def read(g, n):
                    calls.append(("read", g.handle))
                    return original(g, n)

                def decode():
                    calls.append(("decode", *sorted(g.handle for g in w._decoding)))
                    return []

                w._prefill_request = read
                w._decoding.decode = decode
                w._decoding.remove_dropped = lambda: []
                queue(w, head)
                w._step()
                queue(w, warm)
                w._step()
                w._step()
                scan = [("read", 1), ("decode", 0)]
                expected = list(scan)
                if tail > 256:
                    expected += [("read", 2), ("decode", 0), *scan]
                    self.assertEqual(warm.num_prefilled, 4096 + 256)
                    w._step()
                    w._step()
                expected += [
                    ("read", 2),
                    ("decode", 0, 2),
                    ("read", 1),
                    ("decode", 0, 2),
                ]
                self.assertEqual(calls, expected)
                self.assertEqual(warm.num_cached, 4096)
                self.assertEqual(warm.num_computed, tail)
                self.assertIs(w._prefilling, head)
                self.assertFalse(w._waiting)

    def test_cancel_between_borrowed_steps(self):
        for cancel_scan in (False, True):
            for after_scan in (False, True):
                with self.subTest(scan=cancel_scan, after=after_scan):
                    w = setup(step=256, slots=3)
                    head = generation(1, [1] * 8193)
                    warm = generation(2, [2] * 4096 + [3] * 513)
                    w._cache_store.insert_cache(None, [2] * 4096, [], nbytes=1)
                    for g in (head, warm):
                        queue(w, g)
                    w._prefill_step()
                    w._prefill_step()
                    if after_scan:
                        w._prefill_step()
                    self.assertEqual(warm.num_prefilled, 4352)
                    self.assertEqual(list(w._waiting), [warm])
                    w._cancel(head.handle if cancel_scan else warm.handle)
                    w._prefill_step()
                    self.assertFalse(w._waiting)
                    if cancel_scan:
                        self.assertIsNone(w._prefilling)
                        self.assertEqual(w._decoding, {warm})
                        self.assertEqual(warm.num_computed, 512)
                        self.assertEqual(warm.num_cached, 4096)
                    else:
                        self.assertIs(w._prefilling, head)
                        self.assertFalse(w._decoding)
                        self.assertEqual(warm.num_prefilled, 4352)
                        self.assertEqual(head.num_prefilled, 768 if after_scan else 512)

    def test_two_step_limits_and_scan_progress(self):
        for slots, tail, length in ((1, 257, 4096), (3, 513, 4096), (3, 512, 1280)):
            w = setup(step=256, slots=slots)
            head = generation(1, [1] * (length + 1))
            warm = generation(2, [2] * 4096 + [3] * (tail + 1))
            w._cache_store.insert_cache(None, [2] * 4096, [], nbytes=1)
            for g in (head, warm):
                queue(w, g)
            for _ in range(3):
                w._prefill_step()
            self.assertEqual(head.num_prefilled, 768)
            self.assertEqual(warm.num_prefilled, 0)
            self.assertEqual(list(w._waiting), [warm])

    def test_failure_is_still_owned_by_the_queue(self):
        w = setup()
        head = generation(0, [1] * 8193)
        warm = generation(1, [2] * 4097)
        w._cache_store.insert_cache(None, [2] * 4096, [], nbytes=1)
        for item in (head, warm):
            queue(w, item)
        w._prefill_step()
        w._prefill_request = Mock(side_effect=ValueError("failed prefill"))
        with self.assertRaisesRegex(ValueError, "failed prefill"):
            w._prefill_step()
        self.assertIs(w._prefilling, head)
        self.assertEqual(list(w._waiting), [warm])
        w._cancel(warm.handle)
        w._cancel(head.handle)
        self.assertFalse(w._generations)
