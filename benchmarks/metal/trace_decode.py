"""Record physical target passes and accepted tokens in one untimed server run."""

import argparse
import asyncio
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.server_v2.chat.rendering import from_messages
from mlx_lm.server_v2.settings import EngineConfig

from qwengine_mlx.backend import load_engine
from qwengine_mlx.chat import GenerationParams, QwenEngine
from qwengine_mlx.draft import TAPS, Drafter
from qwengine_mlx.qmv import MetalSwitch
from qwengine_mlx.speculative import VerifiedRow
from qwengine_mlx.verify import supports_ordered
from suite import PROMPTS, msg


def draft_weights(drafter):
    """Minimum packed dense payload per full-vocabulary DFlash2 pass.

    Ignore the selector, normalization, embeddings and convolution base
    kernels. Count K/V once, even though context projection also uses a
    separately packed copy. The head is shared with the target.
    """

    def packed(group, expected):
        (weight, scale, bias), bits = group
        if (
            bits != expected
            or weight.dtype != mx.uint32
            or scale.dtype != mx.bfloat16
            or bias.dtype != mx.bfloat16
            or scale.shape != bias.shape
            or weight.size * 32 != scale.size * bits * 64
        ):
            raise ValueError("unexpected draft representation")
        return weight.nbytes + scale.nbytes + bias.nbytes

    names = ("qkv", "out", "up", "down", "attention_conv", "mlp_conv")
    return dict(
        q8=packed(drafter.fc, 8)
        + sum(packed(layer[name], 8) for layer in drafter.blocks for name in names),
        q4=packed(drafter.head, 4),
    )


class Recorder:
    def __init__(self, drafter=None):
        self.recording = False
        self.counts = []
        self.lookups = []
        self.drafter = drafter
        self.parts = []

    def wrap(self, method):
        def step(row, *args, **kwargs):
            self.recording = True
            try:
                if self.drafter and not self.parts:
                    self.parts.append(row.features)
                result = method(row, *args, **kwargs)
                count = len(result) if isinstance(result, list) else 1
                if method.__name__ == "_block" and args[2]:
                    self.lookups.append((args[0], count))
                self.counts.append(count)
                if self.drafter:
                    features = self.drafter.features(count)
                    mx.eval(features)
                    self.parts.append(features)
                return result
            finally:
                self.recording = False

        return step


class Trace(nn.Module):
    def __init__(self, switch, recorder):
        super().__init__()
        self.switch = switch
        self._recorder = recorder
        self._routes = []

    def instrument(self):
        if isinstance(self.switch, MetalSwitch):
            return TracedMetalSwitch(self)
        return self

    def observe(self, x, indices):
        if (self._recorder is None and x.shape[:2] == (1, 1)) or (
            self._recorder and self._recorder.recording
        ):
            self._routes.append(indices)

    def __call__(self, x, indices):
        self.observe(x, indices)
        return self.switch(x, indices)


class TracedMetalSwitch(MetalSwitch):
    """Keep the real dispatch type and share the recorder with the ordered view."""

    def __init__(self, trace):
        super().__init__(trace.switch.base)
        self.ordered = trace.switch.ordered
        self._trace = trace

    def __call__(self, x, indices):
        self._trace.observe(x, indices)
        return super().__call__(x, indices)


class Teacher:
    """Score each recorded choice on its own prefix with single-row MLX-LM."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.disagreements = []
        self.n = 0

    def __call__(self, logprobs):
        # GenerationBatch schedules one unused lookahead token.
        if self.n == len(self.tokens):
            return mx.argmax(logprobs, axis=-1)
        expected = self.tokens[self.n]
        row = logprobs[0]
        top = mx.argmax(row)
        gap = mx.max(row) - row[expected]
        better = mx.sum(row > row[expected])
        mx.eval(top, gap, better)
        if top.item() != expected:
            self.disagreements.append((self.n, gap.item(), better.item()))
        self.n += 1
        return mx.array([expected], dtype=mx.uint32)


def audit_rejections(model, tokenizer, traces, recorded):
    """Rebuild every target pass with unrelated tokens in the rejected suffix.

    A mismatch here would be different from a change in single-row rounding.
    At fixed shapes, the accepted prefix and all its descendants must be
    independent of the discarded projection, convolution and attention rows.
    """
    for key, request, tokens in recorded:
        cache = model.make_cache()
        prefix = list(request.tokens)
        mx.eval(model.model(mx.array([prefix[:-1]]), cache=cache))
        generation = SimpleNamespace(
            request=request,
            prompt_cache=cache,
            max_tokens=len(tokens),
            eos_token_ids=frozenset(tokenizer.eos_token_ids),
        )
        row = VerifiedRow(model, generation, tokenizer, {}, None, 0, 8)
        i = discarded = 0
        for width, keep in traces[key + "_rounds"].tolist():
            filler = [(i * 109 + j * 811 + 32000) % 240000 for j in range(width - keep)]
            ids = mx.array([[row.tokens[-1], *tokens[i : i + keep - 1], *filler]])
            scores = (
                row.verify(ids, cache=cache) if width > 1 else model(ids, cache=cache)
            )
            actual = row._choose(scores[0], i).tolist()[:keep]
            if actual != tokens[i : i + keep]:
                raise ValueError(f"{key} changed when replaying block at offset {i}")
            if width > 1:
                row.verify.commit(keep)
            row.tokens.extend(actual)
            discarded += len(filler)
            i += keep
        assert i == len(tokens)
        print(
            json.dumps(dict(replay=key, discarded=discarded, identical=i)), flush=True
        )


async def audit_choices(model, tokenizer, config, recorded):
    # Use a separate server and cache. The serial decoder supplies the
    # logits, including any thinking-budget processor. Only replace sampling.
    engine = QwenEngine(model, tokenizer, config=config, gpu_ple=True)
    await engine.start()
    try:
        dec = engine._worker._decoding
        add = dec.add

        def force(generation, *, sampler, logits_processors):
            return add(generation, sampler=teacher, logits_processors=logits_processors)

        dec.add = force
        for key, request, tokens in recorded:
            teacher = Teacher(tokens)
            handle = engine.submit(request)
            actual = []
            async for update in engine.updates(handle):
                for event in update.events:
                    actual.extend(event.token_ids)
            assert actual == tokens and teacher.n == len(tokens)
            diffs = teacher.disagreements
            print(
                json.dumps(
                    dict(
                        audit=key,
                        tokens=teacher.n,
                        identical=teacher.n - len(diffs),
                        ties=sum(better == 0 for _, _, better in diffs),
                        max_gap=max((gap for _, gap, _ in diffs), default=0),
                        max_better=max((better for _, _, better in diffs), default=0),
                        differences=diffs,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
    finally:
        await engine.close()


def max_prefix(sequence, prediction):
    """Allow a free target correction or bonus, even at a mismatch."""
    for i, (actual, guess) in enumerate(zip(sequence, prediction)):
        if actual != guess:
            return i + 1
    return min(len(sequence), len(prediction) + 1)


def forecast_caps(drafter, request, tokens, features):
    """Evaluate every neural width at every position of a frozen target trace.

    Project the prompt once per width and update history one row at a time
    thereafter. All widths at a position use the same context. This fixes
    numerical choices that would otherwise depend on earlier block lengths.
    The last column grants access to any exact prompt substring at any time.
    """
    prompt = list(request.tokens)
    assert len(features) == len(prompt) - 1 + len(tokens)
    history = [None] * 5
    supplement = drafter.supplement(prompt)
    caps = []
    for i in range(len(tokens)):
        pos = len(prompt) - 1 + i
        anchor = tokens[i - 1] if i else prompt[-1]
        context = features[pos - 1 : pos] if i else features[:pos]
        outputs = []
        for width in range(2, 9):
            kv = history.copy()
            outputs.append(drafter.propose(kv, anchor, context, pos, width, supplement))
        mx.eval(outputs, kv)
        history = kv
        future = tokens[i:]
        allowed = [max_prefix(future, output.tolist()) for output in outputs]
        copied = max(max_prefix(future, prompt[j:]) for j in range(len(prompt)))
        caps.append([*allowed, copied])
    return np.array(caps, dtype=np.uint16)


async def collect(checkpoint, draft, dest, audit, proposals, *, match_greedy=False):
    model, tokenizer, ctx = load_engine(checkpoint, "gpu")
    mx.set_cache_limit(1024**3)
    config = EngineConfig(
        context_length=min(131072, ctx),
        max_tokens=512,
        decode_concurrency=1,
        prefill_step_size=1024,
        prompt_cache_size=32,
        prompt_cache_bytes=16384 * 1024**2,
    )
    drafter = Drafter(model, draft) if draft else None
    engine = QwenEngine(
        model,
        tokenizer,
        config=config,
        gpu_ple=True,
        drafter=drafter,
        lookup_width=768 if draft else 0,
    )
    traces = {}
    recorded = []
    activations = {}
    lookups = {}
    rec = Recorder(drafter if proposals else None) if draft else None
    await engine.start()
    try:
        gates = []
        for layer in model.layers:
            gate = Trace(layer.mlp.switch_mlp, rec)
            gates.append(gate)
            layer.mlp.switch_mlp = gate.instrument()
        if match_greedy and not supports_ordered(model):
            raise ValueError("tracing requires the matching Metal verifier")
        with ExitStack() as context:
            if rec:
                for name in ("_single", "_block"):
                    context.enter_context(
                        patch.object(
                            VerifiedRow, name, rec.wrap(getattr(VerifiedRow, name))
                        )
                    )
            for effort in ("off", "high"):
                for kind in ("code", "prose", "json"):
                    for gate in gates:
                        gate._routes.clear()
                    if rec:
                        rec.counts.clear()
                        rec.parts.clear()
                        rec.lookups.clear()
                    request = from_messages(
                        tokenizer,
                        msg(PROMPTS[kind]),
                        params=GenerationParams(
                            temperature=0.0, max_tokens=384, match_greedy=match_greedy
                        ),
                        template_kwargs={
                            "enable_thinking": None,
                            "reasoning_effort": effort,
                        },
                        parse_tool_calls=False,
                    )
                    handle = engine.submit(request)
                    answer, reasoning, tokens = [], [], []
                    async for update in engine.updates(handle):
                        for event in update.events:
                            tokens.extend(event.token_ids)
                            reasoning.append(event.delta.reasoning)
                            answer.append(event.delta.content)
                    n = len(tokens)
                    assert n == 384 and update.end is not None
                    key = f"{kind}_{effort}"
                    if audit or proposals:
                        recorded.append((key, request, tokens))
                    if proposals:
                        lookups[key] = rec.lookups.copy()
                        activations[key] = mx.concatenate(rec.parts)
                        mx.eval(activations[key])
                    if rec:
                        assert all(len(g._routes) == len(rec.counts) for g in gates)
                        widths = [x.shape[1] for x in gates[0]._routes]
                        assert sum(rec.counts) == n and all(
                            1 <= c <= w for c, w in zip(rec.counts, widths, strict=True)
                        )
                        traces[key + "_rounds"] = np.asarray(
                            list(zip(widths, rec.counts, strict=True)), dtype=np.uint16
                        )
                        arrays = [mx.concatenate(g._routes, axis=1) for g in gates]
                    else:
                        # GenerationBatch schedules one token ahead. Drop the
                        # extra pass and any single-row prefill.
                        assert all(len(g._routes) >= n + 1 for g in gates)
                        widths = [1] * n
                        arrays = [
                            mx.concatenate(g._routes[-n - 1 : -1], axis=1)
                            for g in gates
                        ]
                    routes = np.asarray(mx.stack(arrays, axis=2)[0])
                    assert routes.shape == (sum(widths), 40, 8) and routes.max() < 256
                    assert (np.diff(np.sort(routes, axis=-1), axis=-1) > 0).all()
                    traces[key] = routes.astype(np.uint8)

                    def digest(parts):
                        return hashlib.sha256("".join(parts).encode()).hexdigest()

                    print(
                        json.dumps(
                            dict(
                                case=key,
                                text_sha256=digest(answer),
                                reasoning_sha256=digest(reasoning),
                                finish=update.end.reason.value,
                                completion_tokens=n,
                                prompt_tokens=len(request.tokens),
                                rounds=len(widths),
                                rows=sum(widths),
                                lookups=lookups.get(key, []),
                                draft_weights=draft_weights(drafter)
                                if proposals
                                else None,
                            )
                        ),
                        flush=True,
                    )
        np.savez_compressed(dest, **traces)
    finally:
        await engine.close()
        for layer, gate in zip(model.layers, gates, strict=True):
            layer.mlp.switch_mlp = gate.switch
        if drafter:
            for idx in TAPS:
                layer = model.layers[idx]
                layer.attn_hyper_connection = layer.attn_hyper_connection.mixer
    if proposals:
        caps = {}
        for key, request, tokens in recorded:
            caps[key] = forecast_caps(drafter, request, tokens, activations.pop(key))
            # A learned patch may outlast every verbatim prompt substring.
            # Give it the same free coverage at its observed position.
            for start, kept in lookups[key]:
                caps[key][start, -1] = max(kept, int(caps[key][start, -1]))
            print(
                json.dumps(dict(proposals=key, prefixes=len(tokens), widths=7)),
                flush=True,
            )
        np.savez_compressed(proposals, **caps)
    if audit:
        if draft:
            audit_rejections(model, tokenizer, traces, recorded)
        await audit_choices(model, tokenizer, config, recorded)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--dflash-dir", type=Path)
    p.add_argument("--match-greedy", action="store_true")
    p.add_argument(
        "--proposals",
        type=Path,
        help="record agreement lengths at every accepted prefix for widths 2 to 8",
    )
    p.add_argument(
        "--audit",
        action="store_true",
        help="rescore every generated prefix with the single-row target",
    )
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.proposals and not args.dflash_dir:
        p.error("--proposals requires --dflash-dir")
    if args.match_greedy and not args.dflash_dir:
        p.error("--match-greedy requires --dflash-dir")
    asyncio.run(
        collect(
            args.checkpoint,
            args.dflash_dir,
            args.output,
            args.audit,
            args.proposals,
            match_greedy=args.match_greedy,
        )
    )
