"""Exercise real Qwen4 cache updates with a small, randomly initialized model."""

import unittest
from copy import copy
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, LRUPromptCache
from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.model import Model
from mlx_lm.server_v2.engine.generations import Generation
from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p

from qwengine_mlx.backend import MetalGatedResidual, MetalNGramEmbedding
from qwengine_mlx.chat import GenerationParams
from qwengine_mlx.draft import Drafter, _Tap, keep_draft_context, prompt_ids
from qwengine_mlx.prefix_cache import _record_branch
from qwengine_mlx.speculative import (
    Lookup,
    _filtered_sampler,
    _singletons,
    _source_parts,
    VerifiedRow,
    SpeculativeDecoding,
    accepted_count,
)
from qwengine_mlx.verify import Verifier
from qwengine_mlx.streams import MetalStreams
from qwengine_mlx.vision_chat import ImageRequest, install_image_prefill
from qwengine_mlx.indexer import MetalIndexer
from qwengine_mlx.attention import MetalAttention


def tiny_model(hidden_size=128, *, vision=False):
    args = ModelArgs(
        model_type="qwen4_moe",
        image_token_id=254,
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=48,
            num_heads=4,
            out_hidden_size=hidden_size,
            num_position_embeddings=64,
        )
        if vision
        else None,
        text_config=dict(
            hidden_size=hidden_size,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
            vocab_size=256,
            rms_norm_eps=1e-6,
            rope_parameters={"rope_theta": 1e7},
            eos_token_id=255,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            hc_count=4,
            hc_lowrank=64 if hidden_size == 2048 else 16,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=32,
            indexer_compress_ratio=4,
            ngram_size=3,
            heads_per_ngram=1,
            ngram_vocab_size_base=128,
            ple_embed_dim=128,
            ple_layer_ids=[2],
        ),
    )
    mx.random.seed(171)
    model = Model(args)
    model.eval()
    ple = model.layers[1].ple
    ple.ple_embedding = MetalNGramEmbedding(ple.ple_embedding)
    mx.eval(model.parameters())
    return model


class NucleusTests(unittest.TestCase):
    def test_only_skip_a_singleton_in_the_native_nucleus(self):
        mx.random.seed(367)
        for size, dtype in [(257, mx.float32), (248320, mx.bfloat16)]:
            # Include ties, concentrated rows, many individually tiny terms,
            # and cases near the probability cutoff.
            scores = mx.random.normal((16, size))
            scores[:, 12] = mx.linspace(0, 32, 16)
            scores[0, :] = 0
            scores[1:4, 5] = 40
            scores[1:4, 6] = 40
            lp = (scores - mx.logsumexp(scores, axis=-1, keepdims=True)).astype(dtype)
            for p in (0.1, 0.5, 0.9, 0.95, 0.96):
                fixed = _singletons(lp, p)
                self.assertTrue(mx.any(fixed).item())
                self.assertFalse(mx.any(fixed[:4]).item())
                native = apply_top_p(lp, p)
                valid = (mx.isfinite(native).sum(axis=-1) == 1) & (
                    mx.argmax(native, axis=-1) == mx.argmax(lp, axis=-1)
                )
                self.assertTrue(mx.all(~fixed | valid).item())

    def test_only_bypass_one_native_survivor_after_all_filters(self):
        mx.random.seed(882)
        for dtype in (mx.bfloat16, mx.float32):
            scores = mx.random.normal((36, 2048)).astype(dtype)
            scores[:, 11] = mx.linspace(3, 30, 36)
            scores[:2, 11:13] = 36  # tied maxima
            scores[2, :] = -float("inf")
            scores[2, 17] = 0
            scores[3:6, :] = -20
            scores[3:6, 0] = 0
            scores[3:6, 1] = mx.array([-2.31, -2.302585, -2.3])
            lp = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
            for p, k, minimum in (
                (0.95, 20, 0.0),
                (0.96, 16, 0.05),
                (0.95, 0, 0.1),
                (0.9, 1, 0.01),
                (1.0, 1, 0.0),
                (1.0, 20, 0.1),
                (0.99, 5, 1.0),
                (0.98, 0, 0.1),
            ):
                with self.subTest(dtype=dtype, p=p, k=k, minimum=minimum):
                    fixed = _singletons(lp, p, top_k=k, min_p=minimum)
                    self.assertFalse(mx.any(fixed[:2]).item())
                    self.assertTrue(fixed[2].item())
                    native = apply_top_p(lp, p) if p < 1 else lp
                    if minimum:
                        native = apply_min_p(native, minimum)
                    if k:
                        native = apply_top_k(native, k)
                    valid = (mx.isfinite(native).sum(axis=-1) == 1) & (
                        mx.argmax(native, axis=-1) == mx.argmax(lp, axis=-1)
                    )
                    self.assertTrue(mx.all(~fixed | valid).item())

    def test_copy_width_and_sampler_for_combined_filters(self):
        for p, k, minimum, width in (
            (0.95, 20, 0.0, 768),
            (0.9, 20, 0.05, 768),
            (1.0, 20, 0.05, 768),
            (0.98, 0, 0.05, 768),
            (1.0, 1, 0.0, 768),
            (1.0, 20, 0.0, 128),
            (0.99, 20, 0.0, 128),
        ):
            params = GenerationParams(temperature=0.7, top_p=p, top_k=k, min_p=minimum)
            request = SimpleNamespace(tokens=range(300), params=params)
            generation = SimpleNamespace(request=request, max_tokens=512)
            queue = SpeculativeDecoding(Mock(), None, None, {"test": 1}, None, 1024, 8)
            sampler = Mock()
            with (
                self.subTest(p=p, k=k, minimum=minimum),
                patch("qwengine_mlx.speculative.VerifiedRow") as row,
            ):
                queue.add(generation, sampler=sampler, logits_processors=[])
                self.assertEqual(row.call_args.args[5], width)
                self.assertEqual(
                    row.call_args.kwargs["sampler"] is sampler, width == 128
                )

    def test_uncertain_rows_retain_order_and_bound_the_sort(self):
        calls = []

        def sample(rows):
            calls.append(len(rows))
            return mx.full((len(rows),), 4)

        wrapped = _filtered_sampler(sample, 0.95)
        scores = mx.zeros((600, 30))
        scores[1::2, 17] = 30
        lp = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
        self.assertEqual(wrapped(lp).tolist(), [4, 17] * 300)
        self.assertEqual(calls, [128, 128, 44])
        calls.clear()
        self.assertEqual(wrapped(lp[1::2]).tolist(), [17] * 300)
        self.assertEqual(calls, [])
        self.assertEqual(wrapped(lp[:1]).tolist(), [4])
        self.assertEqual(calls, [1])


class LookupTests(unittest.TestCase):
    def test_draft_features_have_the_same_lifetime_and_budget_as_the_prefix(self):
        cache = ArraysCache(1)
        cache[0] = mx.zeros((1, 4))
        draft = SimpleNamespace(snapshot=lambda end: mx.ones((1, 8)))
        store = LRUPromptCache(max_size=2, max_bytes=64)
        keep_draft_context(store, draft)
        store.insert_cache(None, [1, 2], [cache], cache_type="user")
        self.assertEqual(store.nbytes, 48)
        prefix, rest = store.fetch_nearest_cache(None, [1, 2, 3])
        self.assertEqual(rest, [3])
        self.assertEqual(prefix.draft_tail.nbytes, 32)
        store.insert_cache(None, [1, 2, 3], prefix)
        self.assertEqual(store.nbytes, 64)
        restored, _ = store.fetch_nearest_cache(None, [1, 2, 3])
        self.assertFalse(hasattr(restored, "draft_tail"))
        self.assertIsNone(store.fetch_nearest_cache(None, [4, 5])[0])
        small = LRUPromptCache(max_size=1, max_bytes=24)
        keep_draft_context(small, draft)
        small.insert_cache(None, [1, 2], [cache], cache_type="user")
        self.assertEqual(small.nbytes, 16)
        self.assertFalse(
            hasattr(small.fetch_nearest_cache(None, [1, 2])[0], "draft_tail")
        )

    def test_delegation_preserves_the_native_sampler(self):
        default = GenerationParams()
        for params, n, limit, processors in [
            (GenerationParams(speculative=False), 150, 256, []),
            (GenerationParams(match_greedy=True, temperature=0.0), 150, 256, []),
            (GenerationParams(match_greedy=True, temperature=0.7), 150, 256, []),
            (GenerationParams(xtc_probability=0.5), 150, 256, []),
            (GenerationParams(logprobs=1), 150, 256, []),
            (default, 150, 256, [object()]),
            (default, 32, 8, []),
            (default, 4096, 128, []),
            (default, 32700, 256, []),
        ]:
            request = SimpleNamespace(tokens=range(n), params=params)
            gen = SimpleNamespace(request=request, max_tokens=limit)
            base = Mock()
            queue = SpeculativeDecoding(base, None, None, {}, object(), 768, 8)
            sampler = object()
            queue.add(gen, sampler=sampler, logits_processors=processors)
            base.add.assert_called_once_with(
                gen, sampler=sampler, logits_processors=processors
            )
            self.assertIsNone(queue.row)

    def test_long_lookup_limit_depends_on_device_and_model(self):
        from qwengine_mlx.verify import speculation_limit

        for name, gib, lookup, ordered, expected in (
            ("Apple M4 Max", 64, 768, True, 131072),
            ("Apple M4 Max", 48, 768, True, 32768),
            ("Apple M4 Max", 64, 0, True, 32768),
            ("Apple M4 Max", 64, 128, False, 32768),
            ("Apple M4", 64, 768, True, 32768),
        ):
            with (
                self.subTest(name=name, gib=gib, lookup=lookup, ordered=ordered),
                patch.object(
                    mx,
                    "device_info",
                    return_value={"device_name": name, "memory_size": gib * 1024**3},
                ),
                patch("qwengine_mlx.verify.supports_ordered", return_value=ordered),
            ):
                self.assertEqual(speculation_limit(None, lookup), expected)

    def test_long_lookups_still_delegate_sampling_and_short_replies(self):
        for prompt, maximum, temp, eligible in (
            (123948, 4352, 0, True),
            (130816, 256, 0, True),
            (130817, 256, 0, False),
            (44000, 128, 0, False),
            (44000, 512, 0.7, False),
            (32000, 512, 0.7, True),
        ):
            base = Mock()
            request = SimpleNamespace(
                tokens=range(prompt), params=GenerationParams(temperature=temp)
            )
            generation = SimpleNamespace(
                request=request, max_tokens=maximum, prompt_cache=object()
            )
            queue = SpeculativeDecoding(base, None, None, {}, object(), 768, 8)
            queue.context_limit = 131072
            with (
                self.subTest(n=prompt, limit=maximum, temp=temp),
                patch("qwengine_mlx.speculative.VerifiedRow") as row,
            ):
                queue.add(generation, sampler=object(), logits_processors=[])
                self.assertEqual(row.called, eligible)
                self.assertEqual(base.add.called, not eligible)

    def test_short_tool_request_stays_on_the_ordinary_queue(self):
        request = SimpleNamespace(
            tokens=range(192),
            params=GenerationParams(temperature=0),
            parse_tool_calls=True,
        )
        generation = SimpleNamespace(request=request, max_tokens=128)
        base = Mock()
        queue = SpeculativeDecoding(base, None, None, {}, object(), 768, 8)
        queue.add(generation, sampler=None, logits_processors=[])
        base.add.assert_called_once_with(generation, sampler=None, logits_processors=[])
        self.assertIsNone(queue.row)

    def test_draft_supplement_is_local_and_bounded(self):
        self.assertEqual(
            prompt_ids([22, 49119, 49120, 52222, 248044, 248075, 49120], 49152),
            [52222, 49120],
        )
        self.assertEqual(
            prompt_ids(list(range(52000, 53000)), 49152), list(range(52488, 53000))
        )
        self.assertEqual(prompt_ids([54001, 54901], 248320), [])

    def test_four_unquoted_edits_inside_a_tagged_file(self):
        tokenizer = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        source = (
            "registry = [\n"
            + "".join(f"    'old_{name}',\n" for name in ("a", "b", "c", "d"))
            + "]"
        )
        edits = ", ".join(f"replace old_{k} with new_{k}" for k in "abcd")
        for marker in ("module", "file", "input-data", "source"):
            message = (
                f"Please {edits}. Return contents as plain text.\n"
                f"<{marker}>\n{source}\n</{marker}>"
            )
            offset = message.index("registry")
            lookup = Lookup(tokenizer.encode(message), 768, tokenizer)
            lookup._edit_hints(offset)
            self.assertEqual(len(lookup.edits), 4)
            guessed = lookup._copy(offset, offset + len(source), 768)
            self.assertEqual(tokenizer.decode(guessed), source.replace("old_", "new_"))

    def test_early_file_probe_still_requires_verification(self):
        tok = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        data = "Example\n" + "body\n" * 100
        for intro, body, tail in (
            ("<input>\n", data, "</input>"),
            ("<test-1>\r\n", data, "</test-1>"),
            ("", "```python\n" + data, "```"),
        ):
            p = tok.encode("Task\n" + intro + body + tail)
            expected = tok.encode(body)
            first = expected[0]
            lookup = Lookup(p, 768, tok)
            self.assertEqual(lookup.propose(p + [ord("b")], 1024), [])
            probe = lookup.propose(p + [first], 1024)
            self.assertEqual(probe, expected[1:64])
            lookup.observe(probe, [0])
            self.assertIsNone(lookup.continuation)
            self.assertIsNone(lookup.anchor)
            lookup = Lookup(p, 768, tok)
            self.assertEqual(lookup.propose(p + [first], 7), expected[1:7])
            for missing in (p[: -len(tail)], [0] * 256 + p):
                self.assertEqual(
                    Lookup(missing, 768, tok).propose(missing + [first], 1024), []
                )
            self.assertEqual(Lookup(p, 32, tok).propose(p + [first], 1024), [])
            self.assertEqual(Lookup(p, 768).propose(p + [first], 1024), [])

    def test_final_file_token_leaves_the_next_decision_to_the_target(self):
        tok = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        source = "x = 3\n" * 28 + "result = x"
        for start, answer, suffix in (
            ("<file>\n", source, "\n</file>"),
            ("", "```python\n" + source + "\n```", ""),
        ):
            text = "Print the file\n" + start + answer + suffix + "\nMore instructions"
            prompt = tok.encode(text)
            lookup = Lookup(prompt, 768, tok)
            y = tok.encode(answer)
            probe = lookup.propose(prompt + y[:1], 1024)
            self.assertEqual(probe, y[1:64])
            lookup.observe(probe, y[1:65])
            final = lookup.propose(prompt + y[:65], 1024)
            self.assertEqual(final, y[65:])
            # An extra generated word, a stop, and a turn delimiter
            # are all legal next tokens. None comes from this hint.
            for token in (0, 1, 4000):
                self.assertEqual(
                    accepted_count(final, final + [token], {0}), len(final) + 1
                )
            lookup.observe(final, final + [4000])
            self.assertIsNone(lookup.continuation)

    def test_file_rename_ignores_inline_fences_and_accepts_lowercase(self):
        tok = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        intro = (
            "Rename table to data. Also change result to reply. "
            "Rename the process method and its callers to run_task."
        )
        source = (
            'text = "```python ... ```"\n'
            "def process(table):\n"
            "    result = call(items=table)\n"
            "    return result, table_name\n"
        )
        p = tok.encode(intro + "\n```python\n" + source + "```")
        start = len(intro + "\n```python\n")
        lookup = Lookup(p, 768, tok)
        lookup._edit_hints(start)
        decoded = tok.decode(lookup._copy(start, start + len(source), 767))
        self.assertIn("def run_task(data):", decoded)
        self.assertIn("reply = call(items=data)", decoded)
        self.assertIn("return reply, table_name", decoded)
        self.assertIsNone(_source_parts("```\none\n```\n```\ntwo\n```\n"))

    def test_one_digit_edit_and_nonliteral_sightings(self):
        tok = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        intro = "Change the connection cap from 7 to 4.\n```\n"
        source = (
            "# category-7 and version 7.1, build 170, value_7\n"
            "count = min(7, capacity) # limit per node\n"
        )
        p = tok.encode(intro + source + "```")
        lookup = Lookup(p, 768, tok)
        lookup._edit_hints(len(intro))
        decoded = tok.decode(lookup._copy(len(intro), len(intro) + len(source), 767))
        self.assertEqual(decoded, source.replace("min(7", "min(4"))

    def test_quoted_field_preserves_delimiters_and_internal_commas(self):
        tok = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        for key, old, new, comma in (
            ('"user-id"', "10", "300", ","),
            ("'area'", '["a", "b"]', '["xyz", "b"]', ""),
            ('"zone.甲"', "Zone(1, 2)", "Zone(10, 22)", ","),
            ('"owner"', '"group 1"', '"group 2"', ","),
        ):
            with self.subTest(key=key):
                source = (
                    "data = {\n"
                    + '    "note": "body",\n' * 8
                    + f"    {key}: {old}{comma}\r\n"
                    + "}\n"
                )
                instruction = f"Set {key} to {new}. Preserve all other keys."
                prompt = tok.encode(instruction + "\n<source>\n" + source + "</source>")
                start = len(instruction + "\n<source>\n")
                lookup = Lookup(prompt, 768, tok)
                lookup._edit_hints(start)
                guess = lookup._copy(start, start + len(source), 767)
                self.assertEqual(tok.decode(guess), source.replace(old, new))
                self.assertEqual(prompt, lookup.prompt)

    def test_ambiguous_field_changes_need_evidence(self):
        tok = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        row = '    "slot": "value",\n'
        for instruction, source in (
            ('Set "slot" to "old".', row * 2),
            ('Set "slot" to "old". Set "tier" to "new".', row),
            ('Set "slot" to "old".', '    "slot": 1, # original\n'),
            ('Set "slot" to "old".', 'some text with "slot" here\n'),
            ('Set "other" to "new".', row),
        ):
            p = tok.encode("prefix\n" + source)
            lookup = Lookup(p, 768, tok)
            lookup._field_hint(7, instruction, source)
            self.assertFalse(lookup.edits)

    def test_numeric_hints_require_a_unique_whole_value(self):
        tok = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        instruction = "Change 64_000 to 66_000.\n<input>\n"
        for value in ("64_000", "640_000", "164_000", "64_0000", "64_000 + 64_000"):
            source = "config\n" + "header\n" * 19 + "size = " + value + "\n"
            lookup = Lookup(tok.encode(instruction + source + "</input>"), 128, tok)
            lookup._edit_hints(len(instruction))
            self.assertEqual(bool(lookup.edits), value == "64_000")

    def test_tagged_file_needs_a_complete_unambiguous_boundary(self):
        for text in (
            "<file>\na\n</text>",
            "<file>\na",
            "<file>a</file>",
            "<file>\nx\n</file>\n<file>\ny\n</file>",
            "<file>\nx\n<file>\ny\n</file>\n</file>",
        ):
            self.assertIsNone(_source_parts(text))
        self.assertEqual(
            _source_parts("input\r\n<text>\r\nhello\r\n</text>\nplease edit"),
            ("input\r\n", "hello\r\n", "\nplease edit"),
        )

    def test_number_inside_a_larger_value_is_not_an_edit_boundary(self):
        tokenizer = SimpleNamespace(decode=lambda ids: "".join(map(chr, ids)))
        source = " 2" + "xxx 284, abc 2;" + "z" * 80
        lookup = Lookup(list(map(ord, source)), 768, tokenizer)
        self.assertEqual(lookup._breakpoints(2), (source.index(" 2;") + 14,))

    def test_delimiter_does_not_hide_the_edit(self):
        delimiter = [8000, 8001, 8002]
        prefix = delimiter + [17, 18, 19, 902, 903]
        source = list(range(100, 500)) + [17, 18, 19] + list(range(600, 1000))
        p = prefix + source + delimiter
        lookup = Lookup(p, 768)
        probe = lookup.propose(p + source[:8], 1024)
        lookup.observe(probe, source[8:72])
        block = lookup.propose(p + source[:72], 1024)
        self.assertGreater(len(block), 327)
        self.assertLess(len(block), 360)
        self.assertEqual(block, source[72 : 72 + len(block)])

    def test_compact_index_agrees_with_all_source_occurrences(self):
        rng = Random(813)
        for prompt in (
            [],
            list(range(6)),
            list(range(7)),
            [0] * 1600,
            [1, 2, 3, 4] * 64,
            rng.choices(range(3), k=1800),
        ):
            lookup = Lookup(tuple(prompt), 128)
            by_key = {}
            for i in range(6, len(prompt)):
                by_key.setdefault(tuple(prompt[i - 6 : i]), []).append(i)
            self.assertEqual(len(lookup.index), len(by_key))
            for i in range(len(prompt) + 1):
                seen = prompt[:i]
                matches = by_key.get(tuple(seen[-6:]), [])
                last = matches[-1] if matches else None
                self.assertEqual(lookup._match(seen, None), last)
                wanted = i + rng.randrange(-60, 61)
                near = min(matches, key=lambda p: abs(p - wanted), default=None)
                if near is not None and abs(near - wanted) > 24:
                    near = None
                self.assertEqual(lookup._match(seen, wanted), near)

    def test_nearby_lookup_bounds_work_even_with_many_repeated_keys(self):
        # Upstream 2e685d5. The MLX index keeps just the latest endpoint.
        # After a mismatch at most 49 nearby slices need to be checked.
        class CountingPrompt(list):
            reads = 0

            def __getitem__(self, key):
                self.reads += 1
                return super().__getitem__(key)

        sequence = list(range(6))
        prompt = (sequence + [42]) * 16000
        lookup = Lookup(prompt, 128)
        lookup.prompt = CountingPrompt(prompt)
        self.assertEqual(lookup._match(sequence, None), len(prompt) - 1)
        self.assertEqual(lookup.prompt.reads, 0)
        self.assertEqual(lookup._match(sequence, 70000), 69999)
        self.assertLessEqual(lookup.prompt.reads, 49)

    def test_equal_distance_uses_earlier_match_and_checks_both_endpoints(self):
        sequence = list(range(6))
        prompt = (sequence + [7] * 42) * 2
        lookup = Lookup(prompt, 128)
        self.assertEqual(lookup._match(sequence, None), 54)
        self.assertEqual(lookup._match(sequence, 30), 6)
        self.assertEqual(lookup._match(sequence, 31), 54)
        self.assertEqual(lookup._match(sequence, 78), 54)
        self.assertIsNone(lookup._match(sequence, 79))

    def test_prefer_nearby_copy_after_mismatch(self):
        source = list(range(250))
        p = source + source[42:48] + [400]
        lookup = Lookup(p, 128)
        a = lookup.propose(p + source[:10], 512)
        lookup.observe(a, source[10:41] + [530])
        self.assertEqual(
            lookup.propose(p + source[:41] + [530] + source[42:48], 512)[0], 48
        )

    def test_learn_only_from_verified_corrections(self):
        p = (
            list(range(40))
            + [900, 901]
            + list(range(50, 90))
            + [900, 901]
            + list(range(100, 180))
        )
        seen = p + p[:10]
        lookup = Lookup(p, 128)
        first = lookup.propose(seen, 256)
        lookup.observe(first, p[10:40] + [700])
        # A single correction is insufficient to infer a multi-token edit.
        self.assertEqual(lookup.edits, {})
        second = lookup.propose(p + p[:40] + [700, 701, 702] + p[42:48], 256)
        self.assertEqual(second[34:38], [700, 701, 702, 100])
        self.assertEqual(lookup.source[37], 84)
        # A later target rejection wins and invalidates the inferred edit.
        lookup.observe(second, second[:34] + [900])
        self.assertEqual(lookup.edits, {})

    def test_longer_tokenization_wins_at_either_registration_order(self):
        for order in (True, False):
            lookup = Lookup([11, 20, 30, 11, 20, 30], 64)
            rules = [([11, 20], [77]), ([20], [88, 89])]
            for before, after in rules if order else reversed(rules):
                lookup._remember(0, before, after)
            self.assertEqual(lookup._copy(0, 6, 63), [77, 30, 77, 30])
            self.assertEqual(lookup.source, [None, 2, None, 5, 6])

    def test_replacement_crosses_probe_boundary(self):
        p = list(range(128))
        lookup = Lookup(p, 96)
        lookup.edits[70] = (6, [1024, 1025, 1026])
        tokens = p + p[:9]
        proposal = lookup.propose(tokens, 128)
        self.assertEqual(proposal, p[9:69])
        lookup.observe(proposal, proposal + [69])
        self.assertEqual(
            lookup.propose(tokens + p[9:70], 96)[:4], [1024, 1025, 1026, 76]
        )

    def test_two_unquoted_identifiers_respect_word_boundaries(self):
        tokenizer = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        prefix = "Rename count to row_count. Also change Item to Label."
        source = "header\ncount get_count counts Item ItemList Count\n" + "x" * 90
        p = tokenizer.encode(f"{prefix}\n```\n{source}\n```")
        lookup = Lookup(p, 768, tokenizer)
        probe = lookup.propose(p + tokenizer.encode("header\n"), 1024)
        self.assertTrue(
            tokenizer.decode(probe).startswith(
                "row_count get_count counts Label ItemList Count\n"
            )
        )
        # A model that leaves count alone must win over the proposed edit.
        actual = tokenizer.encode(
            "count get_count counts Item ItemList Count\n" + "x" * 90
        )
        n = accepted_count(probe, actual[: len(probe) + 1], frozenset())
        self.assertEqual(n, 1)
        lookup.observe(probe, actual[:n])
        self.assertFalse(lookup.edits)

    def test_short_probes_after_a_rejection_then_resume_long_copies(self):
        source = list(range(2000))
        lookup = Lookup(source, 768)
        context = source + source[:9]
        probe = lookup.propose(context, 2000)
        self.assertEqual(len(probe), 63)
        lookup.observe(probe, source[9:40] + [2500])
        context.extend(source[9:40] + [2500] + source[41:47])
        pos = 47
        for width in (192, 192, 768):
            block = lookup.propose(context, 2000)
            self.assertEqual(block, source[pos : pos + width - 1])
            out = source[pos : pos + width]
            lookup.observe(block, out)
            pos += width
            context.extend(out)

    def test_short_copy_limit_survives_a_rejection(self):
        source = list(range(1200))
        lookup = Lookup(source, 128)
        probe = lookup.propose(source + source[:9], 1200)
        lookup.observe(probe, source[9:40] + [2500])
        context = source + source[:40] + [2500] + source[41:47]
        self.assertEqual(lookup.propose(context, 1200), source[47:174])

    def test_quoted_terms_are_proposals_and_can_be_rejected(self):
        tokenizer = SimpleNamespace(
            encode=lambda s, **kwargs: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        source = "header\n" + "x" * 32 + " prior()\n" + "y" * 90
        for message in (
            "Use `newer` where `prior` occurs",
            "Change `prior` to `newer`",
        ):
            p = tokenizer.encode(f"```\n{source}\n```\n{message}")
            lookup = Lookup(p, 256, tokenizer)
            proposal = lookup.propose(p + tokenizer.encode("header\n"), 256)
            # Only source-to-destination order is a hint.
            text = "prior" if message.startswith("Use") else "newer"
            self.assertIn(text + "()", tokenizer.decode(proposal))
            target = tokenizer.encode(source[7:])[: len(proposal) + 1]
            count = accepted_count(proposal, target, set())
            lookup.observe(proposal, target[:count])
            self.assertEqual(lookup.edits, {})

    def test_never_admit_unverified_tokens(self):
        self.assertEqual(accepted_count([1, 2, 3], [1, 2, 3, 4], set()), 4)
        self.assertEqual(accepted_count([1, 2, 3], [1, 2, 3, 4], {2}), 2)
        self.assertEqual(accepted_count([1, 2, 3], [1, 4, 3, 4], set()), 2)
        self.assertEqual(accepted_count([1], [9, 7], set()), 1)
        with self.assertRaises(ValueError):
            accepted_count([1], [1], set())

    def test_ramp_up_and_break(self):
        prompt = list(range(1000))
        lookup = Lookup(prompt, 512)
        self.assertEqual(lookup.propose([4] * 8, 900), [])
        part = lookup.propose(prompt[:12], 900)
        self.assertEqual(part, prompt[12:75])
        lookup.observe(part, part + [75])
        more = lookup.propose(prompt[:76], 900)
        self.assertEqual(more, prompt[76:587])
        lookup.observe(more, more[:39] + [8000])
        self.assertEqual(lookup.propose(prompt[:115] + [8000], 900), [])
        self.assertEqual(lookup.propose(prompt[:115], 2), [115])


@unittest.skipUnless(mx.metal.is_available(), "requires Metal")
class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()

    def prefill(self, ids):
        cache = self.model.make_cache()
        mx.eval(self.model(mx.array([ids]), cache=cache))
        return cache

    def assertCacheClose(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            if isinstance(a, CacheList):
                for k in range(2):
                    self.assertEqual(a[k].offset, b[k].offset)
                    for field in ("keys", "values"):
                        x = getattr(a[k], field)[:, :, : a[k].offset]
                        y = getattr(b[k], field)[:, :, : b[k].offset]
                        self.assertTrue(mx.allclose(x, y, atol=1e-4).item())
            else:
                for x, y in zip(a.cache, b.cache, strict=True):
                    self.assertTrue(mx.allclose(x, y, atol=1e-4).item())

    def test_images_keep_private_positions_through_interrupted_chunks(self):
        model = tiny_model(vision=True)
        ids = [4, 5] + [254] * 20 + [6, 7] + [254] * 15 + [8, 9, 10, 11, 12]
        pixels = (mx.random.normal((3, 128, 160)), mx.random.normal((3, 160, 96)))
        tokens = mx.array([ids[:-1]])
        reference = model.make_cache()
        embedded = model.embed_inputs(tokens, pixel_values=pixels)
        model(tokens, cache=reference, input_embeddings=embedded)
        answer = model(mx.array([[ids[-1]]]), cache=reference)
        mx.eval(answer)

        # A vision request must forward positions through all three wrappers,
        # even on a Mac that normally runs the unfused path.
        model.model = MetalStreams(model.model)
        layer = model.layers[-1]
        layer.self_attn.indexer = MetalIndexer(layer.self_attn.indexer)
        layer.self_attn = MetalAttention(layer.self_attn)
        worker = SimpleNamespace(
            _model=model,
            _start_prefill=Mock(),
            _prefill_chunk=Mock(),
            _store_cache=Mock(),
        )
        store = worker._store_cache
        install_image_prefill(worker)

        def new(handle):
            g = Generation(
                handle=handle,
                request=ImageRequest(ids, pixels=pixels),
                max_tokens=4,
                detokenizer=None,
                text_reader=None,
                stop_reader=None,
                eos_token_ids=frozenset(),
            )
            worker._start_prefill(g)
            return g

        cancelled = new(1)
        worker._prefill_chunk(cancelled, 7)
        worker._store_cache(cancelled.prompt_cache, cancelled.prefilled_tokens)
        self.assertIsNone(model._image_prompt)
        row = new(2)
        while not row.is_prefilled:
            worker._prefill_chunk(row, 9)
        actual = model(mx.array([[ids[-1]]]), cache=row.prompt_cache)
        self.assertTrue(mx.allclose(answer, actual, atol=2e-4).item())
        self.assertCacheClose(row.prompt_cache, reference)
        worker._store_cache(row.prompt_cache, ids)
        store.assert_not_called()
        worker._store_cache(model.make_cache(), [3])
        store.assert_called_once()
        self.assertIsNone(model._image_prompt)
        self.assertFalse(hasattr(row, "_images"))

    def test_text_verification_with_an_empty_vision_position_cache(self):
        model = tiny_model(vision=True)
        ids = mx.array([[3, 7, 12, 5, 15, 11, 19]])
        cache = model.make_cache()
        verify = Verifier(model)
        mx.eval(verify(ids, cache))
        verify.commit(4)
        expected = model.make_cache()
        mx.eval(model(ids[:, :4], cache=expected))
        self.assertCacheClose(cache, expected)
        self.assertIsNone(model.model.position_state(cache)[0])

    def test_replay_and_next_step(self):
        verify = Verifier(self.model)
        for width, count in [(8, n) for n in range(1, 9)] + [(69, 39)]:
            with self.subTest(width=width, count=count):
                ids = mx.array([list(range(30, 30 + width))])
                cache = self.prefill(list(range(23)))
                other = self.prefill(list(range(23)))
                logits = verify(ids, cache)
                mx.eval(logits)
                verify.commit(count)
                correct = self.model(ids[:, :count], cache=other)
                self.assertTrue(
                    mx.allclose(logits[:, :count], correct, atol=2e-4).item()
                )
                self.assertCacheClose(cache, other)
                follow = mx.array([[71, 53]])
                x = self.model(follow, cache=cache)
                y = self.model(follow, cache=other)
                self.assertTrue(mx.allclose(x, y, atol=2e-4).item())
                self.assertCacheClose(cache, other)

    def test_cold_checkpoint_keeps_full_logits_and_replays_from_zero(self):
        # First-chunk checkpoints cannot use an earlier convolution state.
        # Compare full logits before rollback, then branch and change the tail.
        ids = mx.array([list(range(114))])
        for cut in (2, 64, 89):
            with self.subTest(cut=cut):
                live = self.model.make_cache()
                original = self.model.make_cache()
                verify = Verifier(self.model)
                result = verify(ids, live)
                expected = self.model(ids, cache=original)
                self.assertTrue(mx.array_equal(result, expected).item())
                self.assertCacheClose(live, original)
                verify.commit(cut)
                reference = self.prefill(list(range(cut)))
                self.assertCacheClose(live, reference)
                follow = mx.array([[171, 180, 163]])
                a, b = (
                    self.model(follow, cache=live),
                    self.model(follow, cache=reference),
                )
                self.assertTrue(mx.allclose(a, b, atol=2e-4).item())
                self.assertCacheClose(live, reference)

    def test_retaining_one_initial_token_uses_eos_padding(self):
        cache = self.model.make_cache()
        verify = Verifier(self.model)
        mx.eval(verify(mx.arange(114)[None], cache))
        verify.commit(1)
        ref = self.prefill([0])
        # PLE keeps one EOS and one real token. Only completed four-token
        # blocks have readable pooled keys, so exercise the next block.
        self.assertEqual(cache[1][3].tolist(), [[0, 255]])
        self.assertTrue(mx.array_equal(cache[1][3], ref[1][3]).item())
        follow = mx.arange(40, 88)[None]
        actual = self.model(follow, cache=cache)
        expected = self.model(follow, cache=ref)
        self.assertTrue(mx.allclose(actual, expected, atol=2e-4).item())

    def test_branch_preserves_live_state_and_keeps_only_shared_history(self):
        store = LRUPromptCache(max_size=8)
        draft = SimpleNamespace(
            taps=[SimpleNamespace(last=mx.arange(50)[None, :, None])]
        )
        draft.snapshot = lambda end: Drafter.snapshot(draft, end)
        keep_draft_context(store, draft)

        class Worker:
            def _prefill_chunk(self, gen, room):
                start = gen.num_prefilled
                ids = gen.request.tokens[start : start + room]
                self._model(mx.array([ids]), cache=gen.prompt_cache)
                gen.num_prefilled += len(ids)
                return len(ids)

            def _store_cache(self, prefix, tokens, *, cache_type):
                store.insert_cache(None, tokens, prefix, cache_type=cache_type)

        worker = Worker()
        worker._model = self.model
        tokens = list(range(73))
        gen = SimpleNamespace(
            request=SimpleNamespace(tokens=tokens),
            prompt_cache=self.prefill(tokens[:23]),
            num_prefilled=23,
        )
        n = _record_branch(worker, worker._prefill_chunk, gen, 50, 60)
        self.assertEqual(n, 50)
        self.assertCacheClose(gen.prompt_cache, self.prefill(tokens))
        branch, rest = store.fetch_nearest_cache(None, tokens[:60] + [72])
        self.assertEqual(rest, [72])
        self.assertCacheClose(branch, self.prefill(tokens[:60]))
        for c in branch:
            if isinstance(c, CacheList):
                for kv in c.caches:
                    self.assertEqual(kv.keys.shape[2], kv.offset)
                    self.assertEqual(kv.values.shape[2], kv.offset)
        self.assertEqual(branch.draft_tail[:, 0].tolist(), list(range(37)))
        x = self.model(mx.array([[72]]), cache=branch)
        y = self.model(mx.array([[72]]), cache=self.prefill(tokens[:60]))
        self.assertTrue(mx.allclose(x, y, atol=2e-4).item())

    def test_stream_fusion_across_ple_and_draft_taps(self):
        model = tiny_model(hidden_size=2048)
        model.set_dtype(mx.bfloat16)
        for layer in model.layers:
            layer.mlp.gate.weight = layer.mlp.gate.weight.astype(mx.float32)
            layer.attn_hyper_connection = _Tap(
                MetalGatedResidual(layer.attn_hyper_connection)
            )
            layer.mlp_hyper_connection = MetalGatedResidual(layer.mlp_hyper_connection)
        model.model.hyper_connection_mixer = MetalGatedResidual(
            model.model.hyper_connection_mixer
        )
        fused = copy(model)
        fused.model = MetalStreams(model.model, submit_layers=True)
        a, b = model.make_cache(), fused.make_cache()
        fused.train()
        with patch.object(mx, "async_eval", wraps=mx.async_eval) as queued:
            mx.eval(fused(mx.array([[3]]), cache=fused.make_cache()))
        queued.assert_not_called()
        fused.eval()
        for n, submit in (
            (25, False),
            (1, True),
            (8, True),
            (3, True),
            (9, True),
            (128, True),
            (129, True),
        ):
            ids = mx.random.randint(0, 210, (1, n))
            expected = model(ids, cache=a)
            fused.model.submit_layers = submit
            with patch.object(mx, "async_eval", wraps=mx.async_eval) as queued:
                actual = fused(ids, cache=b)
            self.assertEqual(
                queued.call_count, len(model.layers) if submit and n <= 128 else 0
            )
            self.assertTrue(mx.array_equal(expected, actual).item())
            self.assertCacheClose(a, b)
        base_cache, batch_cache = model.make_cache(), fused.make_cache()
        for width in (13, 1, 1, 1):
            ids = mx.random.randint(0, 210, (5, width))
            expected = model(ids, cache=base_cache)
            with patch.object(mx, "async_eval", wraps=mx.async_eval) as queued:
                actual = fused(ids, cache=batch_cache)
            queued.assert_not_called()
            self.assertTrue(mx.array_equal(expected, actual).item())
            self.assertCacheClose(base_cache, batch_cache)
        seq = mx.array([[17, 19, 21, 23]])
        expected = model(seq[:, :2], cache=a)
        verify = Verifier(fused)
        with patch.object(mx, "async_eval", wraps=mx.async_eval) as queued:
            actual = verify(seq, b)
        self.assertEqual(queued.call_count, len(model.layers))
        verify.commit(2)
        self.assertTrue(mx.array_equal(expected, actual[:, :2]).item())
        self.assertCacheClose(a, b)

    def test_incomplete_blocks_cannot_be_cached(self):
        prefix = list(range(19))
        gen = SimpleNamespace(
            request=SimpleNamespace(tokens=prefix, text_state="text"),
            prompt_cache=self.prefill(prefix[:-1]),
            max_tokens=24,
            eos_token_ids=frozenset(),
            num_generated=0,
        )
        row = VerifiedRow(self.model, gen, None, {}, None, 128, 8)
        self.assertEqual(len(row.advance()), 1)
        self.assertIsNone(row.checkpoint())
        gen.num_generated += 1
        cache, tokens = row.checkpoint()
        self.assertCacheClose(cache, self.prefill(tokens))

    def test_draft_restart_drains_lookahead_and_keeps_exactly_the_last_inputs(self):
        prefix = list(range(9))
        gen = SimpleNamespace(
            request=SimpleNamespace(tokens=prefix, text_state="text"),
            prompt_cache=self.prefill(prefix[:-1]),
            max_tokens=2048,
            eos_token_ids=frozenset(),
            num_computed=0,
        )
        seen = []
        draft = SimpleNamespace(
            supplement=lambda tokens: None,
            features=lambda n: mx.array(seen[-n:])[:, None],
        )

        def model(ids, *, cache):
            # The first input to the pipeline is the last committed token.
            seen.append(ids.item())
            return (mx.arange(256) == (seen[-1] + 1) % 256)[None, None, :]

        row = VerifiedRow(self.model, gen, None, {}, draft, 0, 8)
        row.model = model
        row.tokens.extend(range(98))
        row.draft_helped = True
        row._pause(97)
        self.assertEqual(row.retry_at, 289)
        for i in range(98, 289):
            self.assertEqual(row.advance(), [i % 256])
        self.assertIsNone(row.pending)
        row._block = Mock(return_value=[12])
        row.advance()
        row._block.assert_called_once_with(289, 1759, [])
        self.assertEqual(
            row.features[:, 0].tolist(), [i % 256 for i in range(160, 288)]
        )
        self.assertEqual(row.kv, [None] * 5)
        self.assertFalse(row.tail)
        row._pause(323)
        self.assertEqual(row.retry_at, 323 + 384)

    def test_retry_requires_prior_success_even_across_a_reasoning_boundary(self):
        for helped, budget, retry in (
            (False, None, None),
            (False, 2048, None),
            (True, 2048, 2049),
            (True, None, 2192),
        ):
            gen = SimpleNamespace(
                request=SimpleNamespace(tokens=[3, 9], text_state="text"),
                prompt_cache=[],
                max_tokens=8192,
                eos_token_ids=frozenset(),
                num_computed=0,
            )
            row = VerifiedRow(self.model, gen, None, {}, Mock(), 0, 8)
            row.budget = budget
            row.draft_helped = helped
            row._pause(2000)
            self.assertEqual(row.retry_at, retry)
            self.assertEqual(row.drafter is None, not helped)

    def test_matching_greedy_preserves_ties_created_by_bf16_normalization(self):
        logits = mx.array([[0.1, 0.101, 0], [0, 0, 1]], dtype=mx.bfloat16)
        row = SimpleNamespace(
            budget=None, sampler=None, verify=SimpleNamespace(match_greedy=True)
        )
        expected = [
            mx.argmax(x - mx.logsumexp(x, axis=-1, keepdims=True)).item()
            for x in logits
        ]
        self.assertEqual(expected, [0, 2])
        self.assertEqual(VerifiedRow._choose(row, logits, 0).tolist(), expected)
        row.verify.match_greedy = False
        self.assertEqual(VerifiedRow._choose(row, logits, 0).tolist(), [1, 2])

    def test_greedy_intro_can_recover_before_neural_pause(self):
        gen = SimpleNamespace(
            request=SimpleNamespace(tokens=[3, 9], text_state="text"),
            prompt_cache=[],
            max_tokens=8192,
            eos_token_ids=frozenset(),
            num_computed=0,
        )
        for width, sampler, window in [(8, None, 20), (4, None, 16), (8, Mock(), 16)]:
            row = VerifiedRow(self.model, gen, None, {}, Mock(), 0, width, sampler)
            row._pause = Mock()
            for i in range(window - 1):
                row._observe_draft(i, 1, width)
            row._pause.assert_not_called()
            row._observe_draft(window - 1, 1, width)
            row._pause.assert_called_once_with(window - 1)

        row = VerifiedRow(self.model, gen, None, {}, Mock(), 0, 8)
        for i in range(16):
            row._observe_draft(i, 2, 8)
        for i in range(16, 20):
            row._observe_draft(i, 6, 8)
        self.assertFalse(row.draft_helped)
        self.assertIsNotNone(row.drafter)
        row._observe_draft(20, 8, 8)
        self.assertTrue(row.draft_helped)

    def test_exact_mode_accounts_for_variable_widths(self):
        gen = SimpleNamespace(
            request=SimpleNamespace(
                tokens=[3, 9],
                text_state="text",
                params=GenerationParams(temperature=0, match_greedy=True),
            ),
            prompt_cache=[],
            max_tokens=8192,
            eos_token_ids=frozenset(),
            num_computed=0,
        )
        row = VerifiedRow(self.model, gen, None, {}, Mock(), 0, 8)
        row._pause = Mock()
        self.assertTrue(row.adaptive)
        # Keeping two outputs on narrow steps is cheaper than keeping the
        # same two on a full eight-row pass.
        for i in range(16):
            row._observe_draft(2 * i, 2, 2)
        row._pause.assert_not_called()
        self.assertFalse(row.draft_helped)
        for i in range(4):
            row._observe_draft(32 + 2 * i, 2, 8)
        row._pause.assert_called_once_with(38)
        row.recent.clear()
        for i in range(16):
            row._observe_draft(40 + 4 * i, 4, 6)
        self.assertTrue(row.draft_helped)
        row._pause.assert_called_once_with(38)

    def test_short_draft_retry_waits_for_repetition_and_drains_pending_token(self):
        prefix = list(range(10))
        gen = SimpleNamespace(
            request=SimpleNamespace(
                tokens=prefix,
                params=GenerationParams(temperature=0, match_greedy=True),
                text_state="text",
            ),
            prompt_cache=[],
            max_tokens=384,
            eos_token_ids=frozenset(),
            num_computed=0,
        )
        drafter = Mock()
        limits = {"MLX_MAX_OPS_PER_BUFFER": 600}
        row = VerifiedRow(self.model, gen, None, limits, drafter, 128, 8)
        row.tokens.extend(range(128))
        row.draft_helped = True
        row._pause(128)
        self.assertEqual(row.watch_at, 160)

        def issue(anchor, i):
            drafter.features.return_value = mx.array([[i]])
            row._capture(i, 1)
            return mx.array(i if i < 176 else 100 + i % 13)

        with (
            patch.object(row, "_single", issue),
            patch.object(row, "_block", return_value=[5]) as block,
        ):
            for _ in range(95):
                row.advance()
                if block.called:
                    break
            block.assert_called_once()
            i, _, proposal = block.call_args.args
            self.assertGreater(i, 176)
            self.assertFalse(proposal)
            self.assertEqual(row.features[:, 0].tolist(), list(range(128, i)))
            self.assertIsNone(row.pending)
            self.assertIsNone(row.retry_at)
            self.assertIsNone(row.watch_at)
            row._pause(i)
            self.assertIsNone(row.drafter)

    def test_prompt_only_lookahead_stops_at_reasoning_budget(self):
        prefix = list(range(17))
        for budget in (1, 2, 7):
            gen = SimpleNamespace(
                request=SimpleNamespace(
                    tokens=prefix,
                    text_state="reasoning",
                    params=GenerationParams(thinking_budget=budget),
                ),
                prompt_cache=self.prefill(prefix[:-1]),
                max_tokens=12,
                eos_token_ids=frozenset(),
                num_generated=0,
            )
            tokenizer = SimpleNamespace(think_start_id=240, think_end_id=241)

            def force(scores):
                return mx.where(mx.isfinite(scores[:, 19]), 19, 241)

            row = VerifiedRow(self.model, gen, tokenizer, {}, None, 128, 8, force)
            while gen.num_generated < gen.max_tokens:
                gen.num_generated += len(row.advance())
            cache, tokens = row.checkpoint()
            self.assertEqual(
                tokens, prefix + [19] * budget + [241] + [19] * (11 - budget)
            )
            self.assertCacheClose(cache, self.prefill(tokens))

    def test_repeated_answer_drains_lookahead_and_rejects_an_incorrect_counter(self):
        prefix = list(range(17))
        tokenizer = SimpleNamespace(
            encode=lambda s, **kw: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        text = "".join(f"x={i:02d}, " for i in range(45)).replace("x=12", "x=78")
        expected = tokenizer.encode(text)
        gen = SimpleNamespace(
            request=SimpleNamespace(tokens=prefix, text_state="text"),
            prompt_cache=self.prefill(prefix[:-1]),
            max_tokens=len(expected),
            eos_token_ids=frozenset(),
            num_generated=0,
        )
        limits = {"MLX_MAX_OPS_PER_BUFFER": 600}
        row = VerifiedRow(self.model, gen, tokenizer, limits, None, 128, 8)

        def target(logits, index):
            return mx.array(expected[index : index + len(logits)])

        with (
            patch.object(row, "_choose", target),
            patch.object(row.lookup, "observe") as from_prompt,
            patch.object(
                row.repetitions, "observe", wraps=row.repetitions.observe
            ) as observe,
        ):
            while gen.num_generated < gen.max_tokens:
                gen.num_generated += len(row.advance())
            from_prompt.assert_not_called()
            blocks = [c.args[1:] for c in observe.call_args_list]
            self.assertGreaterEqual(len(blocks), 3)
            self.assertLess(blocks[0][1], blocks[0][0])
            self.assertTrue(any(w == n and n > 64 for w, n in blocks))
        cache, actual = row.checkpoint()
        self.assertEqual(actual, prefix + expected)
        self.assertCacheClose(cache, self.prefill(actual))

    def test_partial_commit_in_the_extension_of_a_neural_draft(self):
        prefix = list(range(17))
        tokenizer = SimpleNamespace(
            encode=lambda s, **kw: list(map(ord, s)),
            decode=lambda ids: "".join(map(chr, ids)),
        )
        past = tokenizer.encode(
            "alpha | row 007 name: red | row 008 name: green | row 009 name: blue"
        )
        draft = tokenizer.encode(" | row ")
        gen = SimpleNamespace(
            request=SimpleNamespace(
                tokens=prefix,
                params=GenerationParams(temperature=0, match_greedy=True),
                text_state="text",
            ),
            prompt_cache=self.prefill((prefix + past)[:-1]),
            max_tokens=192,
            eos_token_ids=frozenset(),
            num_computed=0,
        )
        drafter = Mock()
        drafter.propose.return_value = mx.array(draft)
        drafter.features.side_effect = lambda count: mx.zeros((count, 2))
        limits = {"MLX_MAX_OPS_PER_BUFFER": 600}
        row = VerifiedRow(self.model, gen, tokenizer, limits, drafter, 128, 8)
        row.tokens.extend(past)
        # Keep the draft and two extra digits, then correct the third one.
        target = draft + tokenizer.encode("019 name: q")
        with patch.object(row, "_choose", return_value=mx.array(target)):
            taken = row._block(len(past), 32, [])
        self.assertEqual(row.verify.width, len(target))
        self.assertEqual(taken, draft + tokenizer.encode("019"))
        drafter.propose.assert_called_once()
        drafter.features.assert_called_once_with(len(taken))
        self.assertCacheClose(row.cache, self.prefill(prefix + past + taken[:-1]))

    def test_incorrect_order(self):
        cache = self.prefill([1, 2])
        verify = Verifier(self.model)
        ids = mx.array([[3, 4]])
        with self.assertRaises(ValueError):
            verify.commit(1)
        verify(ids, cache)
        with self.assertRaises(ValueError):
            verify(ids, cache)
        for n in [0, 3]:
            with self.assertRaises(ValueError):
                verify.commit(n)
        verify.commit(1)

    def test_target_draws_and_stop_inside_a_block(self):
        prefix = list(range(19))
        gen = SimpleNamespace(
            request=SimpleNamespace(
                tokens=prefix,
                text_state="reasoning",
                params=GenerationParams(temperature=0.3, thinking_budget=3),
            ),
            prompt_cache=self.prefill(prefix[:-1]),
            max_tokens=32,
            eos_token_ids=frozenset(),
            num_generated=0,
            num_computed=18,
        )
        tokenizer = SimpleNamespace(think_start_id=240, think_end_id=241)
        draft = SimpleNamespace(
            supplement=lambda tokens: None,
            features=lambda count: mx.zeros((count, 1)),
            propose=lambda kv, anchor, features, pos, width, supp, *, adaptive=False: (
                mx.full((width - 1,), 17)
            ),
        )
        queue = SpeculativeDecoding(Mock(), self.model, tokenizer, {}, draft, 0, 8)

        def sample(scores):
            self.assertTrue(
                mx.allclose(
                    mx.logsumexp(scores, axis=-1), mx.zeros(scores.shape[:1]), atol=1e-5
                ).item()
            )
            return mx.where(mx.isfinite(scores[:, 17]), 17, 241)

        queue.add(gen, sampler=sample, logits_processors=[])
        for expected in ([17], [17, 17], [241]):
            result = list(queue.decode())
            self.assertEqual([r[1] for r in result], expected)
            gen.num_generated += len(result)
        more = queue.decode()
        self.assertEqual(next(more)[1], 17)
        gen.num_generated += 1
        queue.drop(gen)
        self.assertEqual(list(more), [])
        self.assertEqual(queue.remove_dropped(), [])


if __name__ == "__main__":
    unittest.main()
