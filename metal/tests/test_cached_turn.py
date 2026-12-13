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
