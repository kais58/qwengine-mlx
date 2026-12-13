import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from mlx_lm.models.cache import ArraysCache, KVCache, LRUPromptCache, PromptTrie
from mlx_lm.server_v2.engine.protocol import CheckpointKind, Request

from qwengine_mlx.chat import Engine, GenerationParams, QwenEngine

from qwengine_mlx.prefix_cache import (
    RecurrentPromptTrie,
    _chat_boundary,
    _chat_markers,
    _file_boundary,
    _file_delimiters,
    _long_prefix,
    _refresh,
    branch_request,
    learn_branches,
)


class RecurrentPrefixTests(unittest.TestCase):
    def test_short_chat_saves_the_latest_history_once(self):
        user, assistant = (1, 2, 4), (1, 3, 4)
        headers = {
            "<|im_start|>": (1,),
            "<|im_start|>user\n": user,
            "<|im_start|>assistant\n": assistant,
        }
        tokenizer = SimpleNamespace(encode=lambda s, **kw: headers[s])
        markers = _chat_markers(tokenizer)
        self.assertEqual(markers, (user, assistant))
        common = user + (9,) * 58 + assistant + (5,) * 21 + user
        ending = (6,) * 12 + assistant + (7,)
        req = Request(common + ending, text_state="normal")
        self.assertEqual(_chat_boundary(req, 0, markers), len(common))
        self.assertIsNone(_chat_boundary(req, len(common), markers))
        self.assertIsNone(_chat_boundary(req, 0, None))
        self.assertIsNone(_chat_boundary(Request(req.tokens), 0, markers))
        self.assertIsNone(
            _chat_boundary(
                Request(
                    req.tokens,
                    text_state="normal",
                    checkpoints=((len(common) - 12, CheckpointKind.SYSTEM),),
                ),
                0,
                markers,
            )
        )
        for tokens in (
            user + (9,) * 150 + ending,
            (9,) * 150 + user + ending,
            common + (5,) * 260 + ending,
            common + (1, 8) + ending,
            assistant + user + ending,
            common + (1, 3, 4, 7),
        ):
            self.assertIsNone(
                _chat_boundary(Request(tokens, text_state="normal"), 0, markers)
            )

    def test_short_answer_checkpoint_does_not_split_the_cold_read(self):
        def encode(s, **kw):
            return {
                "<|im_start|>": (1,),
                "<|im_start|>assistant\n": (1, 3, 4),
                "<|im_start|>user\n": (1, 2, 4),
            }.get(s, (6,))

        for enabled in (False, True):
            store = LRUPromptCache(max_size=8)
            store._trie = RecurrentPromptTrie()
            worker = SimpleNamespace(
                _cache_store=store,
                _config=SimpleNamespace(decode_concurrency=1, prefill_step_size=1024),
                _start_prefill=lambda g: None,
                _prefill_chunk=lambda g, n: n,
                _waiting=[],
            )
            options = {"cache_chat_history": True} if enabled else {}
            learn_branches(
                worker, record=True, tokenizer=SimpleNamespace(encode=encode), **options
            )
            tokens = (
                (1, 2, 4)
                + (9,) * 700
                + (1, 3, 4, 5, 1, 2, 4)
                + (6,) * 13
                + (1, 3, 4, 7)
            )
            for limit, opt, cut in (
                (1, True, 710),
                (128, True, 710),
                (129, True, None),
                (1, False, None),
            ):
                req = Request(
                    tokens,
                    params=GenerationParams(speculative=opt),
                    text_state="normal",
                )
                gen = SimpleNamespace(request=req, num_cached=0, max_tokens=limit)
                worker._start_prefill(gen)
                self.assertIs(gen.request, req)
                self.assertEqual(gen._qw_branch_position, cut if enabled else None)

    def test_file_boundary_requires_code_and_an_instruction_after_it(self):
        tokenizer = SimpleNamespace(
            encode=lambda text, **kwargs: (
                [7, text.count("\n")] if text[0] == "`" else [6]
            ),
            decode=lambda ids: "```" if ids == [7] else "other",
        )
        endings = _file_delimiters(tokenizer)
        self.assertEqual(endings, {(7, 1), (7, 2)})
        source = [8] * 32 + [7, 4] + [9] * 1250
        for fence in ([7, 1], [7, 2]):
            prompt = source + fence + [3] * 22
            r = Request(prompt)
            self.assertEqual(_file_boundary(r, 0, endings), len(source) + 2)
            self.assertIsNone(_file_boundary(r, 500, endings))
            checkpoint = Request(prompt, checkpoints=((1100, CheckpointKind.USER),))
            self.assertIsNone(_file_boundary(checkpoint, 0, endings))
        for tokens in (
            source + [7, 6] + [3] * 60,
            source + [7, 1] + [3] * 6,
            source + [7, 1] + [3] * 300,
            [8] * 1500 + [7, 1] + [3] * 64,
            [8] * 500 + [7] + [8] * 800 + [7, 1] + [3] * 32,
        ):
            self.assertIsNone(_file_boundary(Request(tokens), 0, endings))

    def test_aligned_branch_and_opt_out_reuse_chunk_checkpoint(self):
        for shared, opt_in in ((1024, True), (2048, True), (2073, False)):
            tokens = list(range(shared))
            gen = SimpleNamespace(
                request=Request(
                    tokens + [70, 91], params=GenerationParams(speculative=opt_in)
                ),
                num_cached=0,
                num_prefilled=0,
            )
            store = LRUPromptCache(max_size=8)
            store._trie = RecurrentPromptTrie()
            store._trie.add(None, tokens + [40, 9], object())
            worker = SimpleNamespace(
                _cache_store=store,
                _config=SimpleNamespace(decode_concurrency=1, prefill_step_size=1024),
                _start_prefill=lambda g: None,
                _prefill_chunk=lambda g, n: n,
                _waiting=[],
            )
            learn_branches(worker, record=True)
            worker._start_prefill(gen)
            self.assertEqual(
                gen.request.checkpoints[0], (shared // 1024 * 1024, CheckpointKind.USER)
            )
            self.assertEqual(worker._prefill_chunk(gen, 1024), 1024)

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

    def test_long_first_read_uses_an_existing_chunk_boundary(self):
        for end, cached, system, expected in (
            (8191, 0, None, None),
            (8192, 0, None, 7168),
            (20710, 0, None, 19456),
            (20956, 0, None, 20480),
            (20956, 128, 128, 20608),
            (20956, 0, 128, 20608),
            (20956, 20480, None, None),
            (20956, 0, 20480, None),
        ):
            points = [(end - 2, CheckpointKind.USER)]
            if system:
                points.insert(0, (system, CheckpointKind.SYSTEM))
            request = Request(range(end + 1), checkpoints=tuple(points))
            self.assertEqual(_long_prefix(request, cached, 1024), expected)
            if expected:
                self.assertEqual((expected - max(cached, system or 0)) % 1024, 0)

    def test_two_chunk_tail_for_short_replies_on_large_caches(self):
        for entries, gib, limit, earlier in (
            (32, 16, 96, True),
            (16, 8, 128, True),
            (8, 8, 96, False),
            (16, 4, 96, False),
            (32, 16, 129, False),
        ):
            store = LRUPromptCache(max_size=entries, max_bytes=gib * 1024**3)
            store._trie = RecurrentPromptTrie()
            worker = SimpleNamespace(
                _cache_store=store,
                _config=SimpleNamespace(decode_concurrency=1, prefill_step_size=1024),
                _start_prefill=lambda gen: None,
                _prefill_chunk=lambda gen, n: n,
                _waiting=[],
            )
            learn_branches(worker, record=True)
            for tail in (1745, 2140):
                end = 20480 + tail - 1
                gen = SimpleNamespace(
                    request=Request(list(range(end + 1))),
                    num_cached=0,
                    max_tokens=limit,
                )
                worker._start_prefill(gen)
                self.assertEqual(
                    [p for p, _ in gen.request.checkpoints],
                    ([20480] if earlier else []) + [21504, end],
                )

    def test_recent_hit_keeps_the_same_cache_object_and_byte_charge(self):
        store = LRUPromptCache(max_size=4, max_bytes=1000)
        store._trie = RecurrentPromptTrie()

        def add(key):
            store.insert_cache(
                None, [1, key], [ArraysCache(1)], cache_type="user", nbytes=100
            )

        for i in range(4):
            add(i)
        key = Request((1, 0, 4, 5))
        initial = store._trie.get(None, [1, 0])
        for i in range(4, 50):
            _refresh(store, key, 2)
            add(i)
            self.assertIs(store._trie.get(None, [1, 0]), initial)
            self.assertEqual((len(store), store.nbytes), (4, 400))
        self.assertIsNone(store._trie.search(None, [1, 1, 4]).shorter)
        for i in range(50, 54):
            add(i)
        self.assertIsNone(store._trie.search(None, [1, 0, 4]).shorter)

    def test_reuse_long_documents_between_independent_sessions(self):
        store = LRUPromptCache(max_size=32)
        store._trie = RecurrentPromptTrie()

        def fetch(gen):
            _, rest = store.fetch_nearest_cache(None, list(gen.request.tokens[:-1]))
            gen.num_cached = len(gen.request.tokens) - 1 - len(rest)

        worker = SimpleNamespace(
            _cache_store=store,
            _config=SimpleNamespace(decode_concurrency=1, prefill_step_size=1024),
            _start_prefill=fetch,
            _prefill_chunk=lambda g, n: n,
            _waiting=[],
        )
        learn_branches(worker, record=True)
        for i in range(54):
            tokens = [i % 3] * 20870 + [i] * (90 + 3 * i)
            gen = SimpleNamespace(request=Request(tokens))
            worker._start_prefill(gen)
            self.assertEqual(gen.num_cached, 0 if i < 3 else 20480)
            self.assertIsNone(gen._qw_branch_position)
            checkpoints = gen.request.checkpoints or [(len(tokens) - 1, "user")]
            for stop, kind in checkpoints:
                store.insert_cache(
                    None, tokens[:stop], [ArraysCache(1)], cache_type=kind, nbytes=10
                )
            store.insert_cache(
                None, tokens + [42], [ArraysCache(1)], cache_type="assistant", nbytes=10
            )
            self.assertLessEqual(len(store), 32)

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
    async def test_history_requires_server_opt_in(self):
        for options in ({}, {"cache_chat_history": True}):
            with (
                self.subTest(options=options),
                patch.object(Engine, "__init__", return_value=None),
                patch.object(Engine, "start", new_callable=AsyncMock),
                patch("qwengine_mlx.chat.allow_cached_turn"),
                patch("qwengine_mlx.chat.learn_branches") as install,
            ):
                engine = QwenEngine(
                    SimpleNamespace(make_cache=lambda: [ArraysCache(2)]),
                    None,
                    config=SimpleNamespace(decode_concurrency=1),
                    **options,
                )
                engine._worker = SimpleNamespace(
                    _cache_store=LRUPromptCache(),
                    _decoding=SimpleNamespace(add=lambda: None),
                )
                await engine.start()
                self.assertIs(
                    install.call_args.kwargs["cache_chat_history"], bool(options)
                )

    async def test_batch_reordering_requires_explicit_opt_in(self):
        for rows, opt_in, turns in (
            (1, False, True),
            (3, False, False),
            (3, True, True),
        ):
            with (
                self.subTest(rows=rows, opt_in=opt_in),
                patch.object(Engine, "__init__", return_value=None),
                patch.object(Engine, "start", new_callable=AsyncMock),
                patch("qwengine_mlx.chat.allow_cached_turn") as install,
                patch("qwengine_mlx.chat.learn_branches"),
            ):
                engine = QwenEngine(
                    SimpleNamespace(make_cache=lambda: [ArraysCache(2)]),
                    None,
                    config=SimpleNamespace(decode_concurrency=rows),
                    batch_cached_turns=opt_in,
                )
                engine._worker = SimpleNamespace(
                    _cache_store=LRUPromptCache(),
                    _decoding=SimpleNamespace(add=lambda: None),
                )
                await engine.start()
                await engine.start()
                self.assertEqual(install.call_count, int(turns))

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
                    _prefill_step=lambda: None,
                    _start_prefill=lambda gen: None,
                    _waiting=[],
                )
                await engine.start()
                self.assertIs(type(store._trie), expected)
                self.assertEqual(store._trie.get(None, [1, 2, 3]), "existing")
