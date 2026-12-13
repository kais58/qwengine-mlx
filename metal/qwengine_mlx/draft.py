"""DFlash2 proposals for the Qwen4-35B-A3B MLX target.

The target supplies embeddings, its quantized output head, and the five
post-mixer features described in src/model/dflash_weights.h. No remote model
code or draft tokenizer is used. Every proposal still requires verification.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx import nn
from mlx_lm.layers.common import swiglu

from .kernels import kernel


MODEL = "RadixArk/Qwen4-35B-A3B-Dflash2"
REVISION = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
TAPS = (20, 24, 28, 32, 36)
WINDOW = 2048


class _DraftPrefix(list):
    """A prompt-cache checkpoint with a bounded tail of target activations."""

    def __init__(self, cache, tail):
        super().__init__(cache)
        self.draft_tail = tail


def keep_draft_context(store, drafter, *, context_limit=32768):
    """Keep features with the exact prefill that produced them, under its LRU.

    MLX-LM deep-copies the list to restore a prefix. Never retain the old
    tail when that copy becomes an assistant checkpoint or another prefix.
    """
    if not store.max_size or not store.max_bytes:
        return
    insert = store.insert_cache

    def insert_with_tail(
        model, tokens, prompt_cache, *, cache_type="assistant", nbytes=None
    ):
        if isinstance(prompt_cache, _DraftPrefix):
            prompt_cache = list(prompt_cache)
        if cache_type == "user" and 0 < len(tokens) <= context_limit:
            if nbytes is None:
                nbytes = sum(c.nbytes for c in prompt_cache)
            tail = drafter.snapshot(getattr(prompt_cache, "chunk_length", None))
            if nbytes + tail.nbytes <= store.max_bytes:
                prompt_cache = _DraftPrefix(prompt_cache, tail)
                nbytes += tail.nbytes
        return insert(model, tokens, prompt_cache, cache_type=cache_type, nbytes=nbytes)

    store.insert_cache = insert_with_tail


def prompt_ids(tokens, vocab):
    """Add up to 512 distinct prompt tokens missing from the draft shortlist."""
    if vocab >= 248320:
        return []
    recent = {}
    for token in reversed(tokens):
        if vocab - 32 <= token < 248320 and not 248044 <= token < 248076:
            recent[token] = None
            if len(recent) == 512:
                break
    return list(reversed(recent))


class _Tap(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.mixer = mixer
        # The ordinary path and its single-row arithmetic view share this
        # output slot even though their projection modules are different.
        self._capture = SimpleNamespace(last=None)

    @property
    def last(self):
        return self._capture.last

    @property
    def hc_norm(self):
        return self.mixer.hc_norm

    def __call__(self, h, normed=None):
        x, inject = self.mixer(h, normed)
        # Do not register captured activations as module parameters.
        self._capture.last = x[:, -WINDOW:]
        return x, inject


def _norm(x, w):
    return mx.fast.rms_norm(x, w, eps=1e-6)


def _rope(x, pos):
    return mx.fast.rope(x, 128, traditional=False, base=1e7, scale=1.0, offset=pos)


def _proj(x, weight):
    if isinstance(weight, tuple):
        weights, bits = weight
        return mx.quantized_matmul(
            x, *weights, group_size=64, bits=bits, transpose=True
        )
    return x @ weight.T


def _top_keys(logits):
    """Rank BF16 logits by score then by the original shortlist position."""
    rows, n = logits.shape
    if logits.dtype != mx.bfloat16 or not 16 <= n <= 65535:
        raise ValueError("the packed shortlist needs 16 to 65535 BF16 logits")
    first = True
    while True:
        r = min(8, (n + 31) // 32)
        groups = (n + 32 * r - 1) // (32 * r)
        logits = kernel("draft_top", ("x", "length"), "out")(
            inputs=[logits, n],
            grid=(groups * 32, rows, 1),
            threadgroup=(128, 1, 1),
            template=[("FIRST", first), ("R", r)],
            output_shapes=[(rows, groups * 16)],
            output_dtypes=[mx.uint32],
        )[0]
        if groups == 1:
            return logits
        first = False
        n = groups * 16


def _candidates(logits, mapping):
    """Keep the 16-bit tie break for shortlists up to the full vocabulary."""
    rows, n = logits.shape
    if n <= 65535:
        return _top_keys(logits), mapping
    shards = (n + 65534) // 65535
    width = (n + shards - 1) // shards
    if shards * width > n:
        logits = mx.pad(
            logits, [(0, 0), (0, shards * width - n)], constant_values=-float("inf")
        )
    # Any candidate outside its shard's top 16 already has 16 better
    # candidates globally. Contiguous shards retain the original tie order.
    best = _top_keys(logits.reshape(rows * shards, width)).reshape(rows, shards, 16)
    starts = mx.arange(shards, dtype=mx.uint32)[:, None] * width
    slots = (starts + (0xFFFF - (best & 0xFFFF))).reshape(rows, -1)
    keys = _top_keys(mx.take_along_axis(logits, slots, axis=1))
    # Each row now has its own shortlist. Keys store the inverted position
    # in their low bits, so subtract the row offset to index the flat map.
    offsets = mx.arange(rows, dtype=mx.uint32)[:, None] * (16 * shards)
    return keys - offsets, mapping[slots].reshape(-1)


def _proposal_length(confidences):
    """Stop after the last likely prefix, always offering at least one token."""
    mass = 1.0
    n = 0
    for confidence in confidences:
        mass *= confidence
        if mass < 0.55:
            break
        n += 1
    # On M4 Max the exact seven-row projection is slower than eight.
    # With room for just seven rows, stop at six including the anchor.
    if n == 6:
        return 7 if len(confidences) == 7 else 5
    return max(n, 1)


def _select_chain(keys, mapping, pred, succ, g, anchor, *, adaptive=False):
    choices, prob = kernel(
        "draft_select",
        ("keys", "mapping", "pred", "succ", "g", "anchor", "length"),
        ("out", "prob"),
    )(
        inputs=[keys, mapping, pred, succ, g, anchor, len(keys)],
        template=[("ADAPTIVE", adaptive)],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(len(keys),), (len(keys) if adaptive else 1,)],
        output_dtypes=[mx.int32, mx.float32],
    )
    if adaptive:
        mx.eval(choices, prob)
        return choices[: _proposal_length(prob.tolist())]
    return choices


@mx.compile
def _conv(x, projection, base, side):
    # Two causal taps, one dynamically predicted coefficient per 16 channels.
    width = x.shape[0]
    offsets = projection.reshape(width, 2, 2, 128, 1)[:, side].astype(mx.float32)
    weights = base[side].reshape(2, 128, 16).astype(mx.float32) + offsets
    v = x.reshape(width, 128, 16).astype(mx.float32)
    prev = mx.pad(v[:-1], [(1, 0), (0, 0), (0, 0)])
    return (weights[:, 0] * v + weights[:, 1] * prev).reshape(width, -1).astype(x.dtype)


class Drafter:
    def __init__(self, model, directory, *, bits=8, vocab=248320):
        if directory is None:
            directory = snapshot_download(
                MODEL,
                revision=REVISION,
                allow_patterns=["config.json", "model.safetensors"],
            )
        path = Path(directory).expanduser()
        config = json.loads((path / "config.json").read_text())
        cfg = config["dflash_config"]
        if (
            config["architectures"] != ["DFlash2DraftModel"]
            or config["hidden_size"] != 2048
            or config["num_hidden_layers"] != 5
            or config["block_size"] != 8
            or config["sliding_window"] != WINDOW
            or cfg["target_layer_ids"] != [i - 1 for i in TAPS]
            or cfg["mask_token_id"] != 248077
        ):
            raise ValueError(f"Expected the {MODEL} draft checkpoint")
        head = model.lm_head
        if (
            len(model.layers) != 40
            or model.model.hc != 4
            or head.weight.shape[0] != 248320
            or getattr(head, "mode", None) != "affine"
            or head.group_size != 64
            or head.bits != 4
        ):
            raise ValueError("DFlash2 requires Qwen4-35B-A3B 4bit group-64")
        self.embed = model.model.embed_tokens
        self.mask = cfg["mask_token_id"]
        w = mx.load(str(path / "model.safetensors"))
        if len(w) != 81 or any(v.dtype != mx.bfloat16 for v in w.values()):
            raise ValueError("Expected 81 BF16 DFlash2 tensors")

        def pack(x):
            return (
                (tuple(mx.quantize(x, group_size=64, bits=bits)), bits) if bits else x
            )

        self.fc = pack(w["fc.weight"])
        self.hidden_norm = w["hidden_norm.weight"]
        self.norm = w["norm.weight"]
        self.blocks = []
        context = []
        for i in range(5):
            prefix = f"layers.{i}."
            layer = {k[len(prefix) :]: v for k, v in w.items() if k.startswith(prefix)}

            def cat(*names):
                return mx.concatenate([layer[k + ".weight"] for k in names])

            context.append(cat("self_attn.k_proj", "self_attn.v_proj"))
            params = {
                k: v for k, v in layer.items() if "norm" in k or "base_kernel" in k
            }
            params["qkv"] = pack(
                cat("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
            )
            params["out"] = pack(layer["self_attn.o_proj.weight"])
            params["up"] = pack(cat("mlp.gate_proj", "mlp.up_proj"))
            params["down"] = pack(layer["mlp.down_proj.weight"])
            for name in ("attention_conv", "mlp_conv"):
                params[name] = pack(layer[name + ".kernel_projection.weight"])
            self.blocks.append(params)
        self.kv = pack(mx.concatenate(context))
        self.project = w["candidate_selector.hidden_projection.weight"]
        self.pred = w["candidate_selector.predecessor_codebook"]
        self.succ = w["candidate_selector.successor_codebook"]
        self.fused_selection = (
            self.succ.shape == self.pred.shape == (248320, 256)
            and self.project.shape == (256, 2048)
            and mx.device_info()["device_name"] == "Apple M4 Max"
        )
        # By default the draft reuses the target's packed Q4 head. This
        # covers every language without a second copy or a per-prompt gather.
        # A smaller shortlist is only used for explicit draft experiments.
        self.vocab = vocab
        self.full_head = head.weight, head.scales, head.biases
        self.map = (
            mx.concatenate([mx.arange(vocab - 32), mx.arange(248044, 248076)])
            if vocab < 248320
            else mx.arange(248320)
        )
        self.head = (self.full_head, 4) if vocab == 248320 else self._head(self.map)
        mx.eval(
            self.fc,
            self.blocks,
            self.kv,
            self.norm,
            self.hidden_norm,
            self.head,
            self.project,
            self.pred,
            self.succ,
            self.map,
        )
        self.taps = []
        for layer_idx in TAPS:
            layer = model.layers[layer_idx]
            tap = layer.attn_hyper_connection
            if not isinstance(tap, _Tap):
                tap = _Tap(tap)
            self.taps.append(tap)
            layer.attn_hyper_connection = tap

    def features(self, count):
        return mx.concatenate([t.last[:, :count] for t in self.taps], axis=-1)[0]

    def snapshot(self, end=None):
        # At most 2.5 MiB per user checkpoint. Materialize the concatenation
        # so a slice cannot keep the whole prefill graph alive.
        start = -128 if end is None else max(0, end - 128)
        tail = mx.concatenate([t.last[:, start:end] for t in self.taps], axis=-1)[0]
        mx.async_eval(tail)
        return tail

    def _head(self, ids):
        return tuple(mx.take(part, ids, axis=0) for part in self.full_head), 4

    def supplement(self, tokens):
        extra = prompt_ids(tokens, self.vocab)
        if not extra:
            return None
        ids = mx.array(extra)
        return mx.concatenate([self.map, ids]), self._head(ids)

    def _select(self, hidden, anchor, supplement, *, adaptive=False):
        logits = _proj(hidden, self.head)
        token_map = self.map
        if supplement is not None:
            token_map, extra = supplement
            logits = mx.concatenate([logits, _proj(hidden, extra)], axis=1)
        if (
            self.fused_selection
            and logits.dtype == mx.bfloat16
            and 16 <= len(token_map) <= len(self.pred)
            and 0 <= anchor < len(self.pred)
        ):
            keys, mapping = _candidates(logits, token_map)
            return _select_chain(
                keys,
                mapping,
                self.pred,
                self.succ,
                _proj(hidden, self.project),
                anchor,
                adaptive=adaptive,
            )
        logits = logits.astype(mx.float32)
        top = mx.argpartition(-logits, 15, axis=-1)[:, :16]
        scores = mx.take_along_axis(logits, top, axis=-1)
        choices = token_map[top]
        succ = self.succ[choices].astype(mx.float32)
        g = _proj(hidden, self.project).astype(mx.float32)
        ids = []
        previous = anchor
        for i in range(hidden.shape[0]):
            adjustment = mx.sum(
                succ[i] * (self.pred[previous].astype(mx.float32) * g[i]), axis=-1
            )
            previous = choices[i, mx.argmax(scores[i] + adjustment)]
            ids.append(previous)
        return mx.stack(ids)

    def propose(
        self, history, anchor, features, pos, width, supplement=None, *, adaptive=False
    ):
        count = features.shape[0]
        context = _norm(_proj(features, self.fc), self.hidden_norm)
        kv = _proj(context, self.kv).reshape(count, 5, 2, 2, 128)
        x = self.embed(mx.array([anchor] + [self.mask] * (width - 1)))
        for i, layer in enumerate(self.blocks):
            kn = layer["self_attn.k_norm.weight"]
            ck = _rope(_norm(kv[:, i, 0], kn).transpose(1, 0, 2)[None], pos - count)
            cv = kv[:, i, 1].transpose(1, 0, 2)[None]
            if history[i] is not None:
                pk, pv = history[i]
                ck = mx.concatenate([pk, ck], axis=2)
                cv = mx.concatenate([pv, cv], axis=2)
            ck, cv = ck[:, :, -(WINDOW - 1) :], cv[:, :, -(WINDOW - 1) :]
            history[i] = (ck, cv)
            h = _norm(x, layer["input_layernorm.weight"])
            projection = _proj(h, layer["attention_conv"])
            base = layer["attention_conv.base_kernel"]
            h = _conv(h, projection, base, 0)
            q, k, v = mx.split(_proj(h, layer["qkv"]), [2048, 2304], axis=-1)
            q = _rope(
                _norm(
                    q.reshape(width, 16, 128), layer["self_attn.q_norm.weight"]
                ).transpose(1, 0, 2)[None],
                pos,
            )
            k = _rope(_norm(k.reshape(width, 2, 128), kn).transpose(1, 0, 2)[None], pos)
            v = v.reshape(width, 2, 128).transpose(1, 0, 2)[None]
            k = mx.concatenate([ck, k], axis=2)
            v = mx.concatenate([cv, v], axis=2)
            mask = "causal"
            if k.shape[2] > WINDOW:
                distance = mx.arange(ck.shape[2], k.shape[2])[:, None] - mx.arange(
                    k.shape[2]
                )
                mask = (distance >= 0) & (distance < WINDOW)
            y = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=128**-0.5, mask=mask
            )
            y = _proj(y[0].transpose(1, 0, 2).reshape(width, -1), layer["out"])
            x = x + _conv(y, projection, base, 1)
            h = _norm(x, layer["post_attention_layernorm.weight"])
            projection = _proj(h, layer["mlp_conv"])
            base = layer["mlp_conv.base_kernel"]
            h = _conv(h, projection, base, 0)
            gate, up = mx.split(_proj(h, layer["up"]), 2, axis=-1)
            y = _proj(swiglu(gate, up), layer["down"])
            x = x + _conv(y, projection, base, 1)
        return self._select(
            _norm(x[1:], self.norm), anchor, supplement, adaptive=adaptive
        )
