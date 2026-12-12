import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from mlx_lm.models.cache import ArraysCache, KVCache, LRUPromptCache, PromptTrie
from mlx_lm.server_v2.engine.protocol import CheckpointKind, Request

from qwengine_mlx.chat import Engine, QwenEngine

from qwengine_mlx.prefix_cache import RecurrentPromptTrie, branch_request


class RecurrentPrefixTests(unittest.TestCase):
    def test_divergence_from_history_or_the_next_waiting_request(self):
        shared = list(range(3091))
        first, second = (Request(shared + [i, 7, 8]) for i in (34, 56))
        index = RecurrentPromptTrie()
        self.assertIs(branch_request(index, first, 0), first)
        previous = branch_request(index, first, 0, second)
        self.assertEqual(first.checkpoints, ())
        index.add(None, list(first.tokens), object())
        current = branch_request(index, second, 0)
        self.assertEqual(previous.checkpoints, current.checkpoints)
        self.assertEqual(
            current.checkpoints,
            ((3072, CheckpointKind.USER), (3093, CheckpointKind.USER)),
        )
        # A saved prefix near the branch is sufficient. Never trim history.
        self.assertIs(branch_request(index, second, 3072), second)
        self.assertIs(branch_request(index, current, 0), current)

    def test_preserves_system_and_explicit_user_checkpoints(self):
        index = RecurrentPromptTrie()
        prefix = list(range(2049))
        index.add(None, prefix + [7, 9], object())
        system = (128, CheckpointKind.SYSTEM)
        user = (2052, CheckpointKind.USER)
        original = Request(prefix + [8, 9, 10, 11, 12], checkpoints=(system, user))
        changed = branch_request(index, original, 128)
        self.assertEqual(
            changed.checkpoints, (system, (1152, CheckpointKind.USER), user)
        )
        self.assertEqual(original.tokens, changed.tokens)
        self.assertEqual(original.checkpoints, (system, user))

    def test_same_reusable_checkpoint_as_upstream(self):
        reference, index = PromptTrie(), RecurrentPromptTrie()
        sequences = [[], [1], [1, 2], [1, 2, 3, 1], [1, 2, 3, 2], [2, 3, 1]]
        for trie in (reference, index):
            for prefix in sequences:
                trie.add("a", prefix, tuple(prefix))
            trie.add("b", [1, 2, 3], (1, 2, 3))
            trie.pop("a", [1, 2, 3, 2])
        for model in ("a", "b", "absent"):
            for n in range(6):
                for query in itertools.product(range(1, 4), repeat=n):
                    tokens = list(query)
                    expected = reference.search(model, tokens)
                    actual = index.search(model, tokens)
                    self.assertEqual(
                        (actual.exact, actual.shorter),
                        (expected.exact, expected.shorter),
                    )
                    self.assertIsNone(actual.longer)

    def test_diverging_request_never_visits_descendants(self):
        class CannotIterate(dict):
            def __iter__(self):
                raise AssertionError("unusable suffix was traversed")

        index = RecurrentPromptTrie()
        index.add(None, [1, 2, 3, 4], 42)
        index._trie[None][1][2] = CannotIterate(index._trie[None][1][2])
        self.assertIsNone(index.search(None, [1, 2, 9]).shorter)


class EnginePrefixTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_recurrent_models_install_the_index_and_keep_existing_state(
        self,
    ):
        for layer, expected in (
            (ArraysCache(2), RecurrentPromptTrie),
            (KVCache(), PromptTrie),
        ):
            with (
                self.subTest(layer=type(layer).__name__),
                patch.object(Engine, "__init__", return_value=None),
                patch.object(Engine, "start", new_callable=AsyncMock),
            ):
                engine = QwenEngine(
                    SimpleNamespace(make_cache=lambda: [layer]),
                    None,
                    config=SimpleNamespace(decode_concurrency=1),
                )
                store = LRUPromptCache()
                store._trie.add(None, [1, 2, 3], "existing")
                engine._worker = SimpleNamespace(
                    _cache_store=store,
                    _config=SimpleNamespace(
                        decode_concurrency=1, prefill_step_size=1024
                    ),
                    _decoding=SimpleNamespace(add=lambda: None),
                    _start_prefill=lambda gen: None,
                    _waiting=[],
                )
                await engine.start()
                self.assertIs(type(store._trie), expected)
                self.assertEqual(store._trie.get(None, [1, 2, 3]), "existing")
