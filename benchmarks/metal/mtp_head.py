"""Experimental single-stream Qwen4 prediction head for short text trials.

This module is deliberately separate from the HTTP worker. Every choice is
a proposal. Only the unmodified 4-bit target can determine output tokens.
The head comes from ddalcu's 8-bit pack and shares the target's embeddings
and vocabulary projection. It is only tested with an uncached, short prompt.
"""

from copy import copy
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual, RMSNorm

from qwengine_mlx.draft import _Tap

REPOSITORY = "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit"
REVISION = "dd863408fa326a58cb2ee17611d85a2a25a81aac"
FILE = "model-mtp.safetensors"
SHA256 = "9f37796b522c1724de1778fd99307f2864665e27019e69c694eac212e36dae6d"


class MixerDown(nn.Module):
    """Keep the four BF16 injection rows separate from the packed down map."""

    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(8192, 256, bias=False)
        self.inject = nn.Linear(8192, 4, bias=False)

    def __call__(self, x):
        return mx.concatenate([self.mix(x), self.inject(x)], axis=-1)


class Shift(nn.Module):
    """The first input to the draft layer is token one, paired with state zero."""

    def __init__(self, rope, first=1):
        super().__init__()
        self.rope = rope
        self.first = first

    def __call__(self, x, *, offset):
        return self.rope(x, offset=offset + self.first)


class Head(nn.Module):
    def __init__(self, args):
        super().__init__()
        if not (
            args.hidden_size == 2048
            and args.hc_count == 4
            and args.hc_lowrank == 256
            and args.vocab_size == 248320
            and args.num_hidden_layers == 40
            and args.rms_norm_eps == 1e-6
            and args.rope_theta == 1e7
            and args.indexer_budget == 2048
        ):
            raise ValueError("expected Qwen4-35B-A3B")
        self.pre_fc_norm_embedding = RMSNorm(2048)
        self.pre_fc_norm_hidden = RMSNorm(8192)
        self.fc_embedding = nn.Linear(2048, 2048, bias=False)
        self.fc_hidden = nn.Linear(2048, 2048, bias=False)
        args = replace(
            args, num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[]
        )
        layer = DecoderLayer(args, layer_idx=0)
        layer.self_attn.rope = Shift(layer.self_attn.rope)
        layer.attn_hyper_connection.input_mix_weight_down = MixerDown()
        layer.mlp_hyper_connection.input_mix_weight_down = MixerDown()
        self.layers = [layer]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)

    def at(self, start):
        """Share parameters, giving a restarted request its own rotary origin."""
        if start == 0:
            return self
        view = copy(self)
        layer = copy(self.layers[0])
        layer.self_attn = copy(self.layers[0].self_attn)
        layer.self_attn.rope = Shift(self.layers[0].self_attn.rope.rope, start + 1)
        view.layers = [layer]
        return view

    def __call__(self, features, embeddings, cache):
        n = features.shape[1]
        if features.shape != (1, n, 8192) or embeddings.shape != (1, n, 2048):
            raise ValueError("wrong number of prediction states")
        if self.layers[0].self_attn.rope.first - 1 + cache[0].offset + n > 2048:
            raise ValueError("this trial supports dense attention only")
        h = self.pre_fc_norm_hidden(features).reshape(1, n, 4, 2048)
        e = self.fc_embedding(self.pre_fc_norm_embedding(embeddings))
        h = (self.fc_hidden(h) + e[:, :, None, :]).reshape(1, n, 8192)
        mask = create_attention_mask(h, cache=cache[0])
        return self.layers[0](h, mask=mask, conv_mask=None, cache=cache, ids=None)

    def final(self, h):
        return self.hyper_connection_mixer(h[:, -1:])


def load(args, path):
    path = Path(path)
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("unrecognized prediction weights")
    raw = mx.load(str(path))
    if len(raw) != 70 or not all(k.startswith("mtp.") for k in raw):
        raise ValueError("expected 70 MTP tensors")
    weights = {}
    for key, value in raw.items():
        name = key.removeprefix("mtp.")
        if name.startswith("layers."):
            name = name.replace(
                ".input_mix_weight_down.", ".input_mix_weight_down.mix."
            ).replace(".block_inject_weight.", ".input_mix_weight_down.inject.")
        weights[name] = value
    if len(weights) != 70:
        raise ValueError("duplicate prediction tensors")
    head = Head(args)
    nn.quantize(
        head,
        bits=8,
        group_size=64,
        class_predicate=lambda path, module: path + ".scales" in weights,
    )
    head.load_weights(list(weights.items()), strict=True)
    router = head.layers[0].mlp.gate
    router.weight = router.weight.astype(mx.float32)
    head.eval()
    mx.eval(head.parameters())
    return head


class Raw(_Tap):
    """Retain the four residual streams before the target's final mixer."""

    def __call__(self, h, normed=None):
        self._capture.last = h
        return self.mixer(h, normed)


class MultiToken:
    def __init__(self, model, head, depth):
        if depth not in range(1, 8):
            raise ValueError("expected 1 to 7 predictions")
        self.head = head
        self.depth = depth
        self.embed = model.model.embed_tokens
        self.lm_head = model.lm_head
        self.raw = Raw(model.model.hyper_connection_mixer)

    def features(self, count):
        a = self.raw.last
        if count < 1 or a.shape[1] < count:
            raise ValueError("missing activations")
        return a[0, :count]

    def supplement(self, tokens):
        # VerifiedRow owns and extends this list with only committed IDs.
        return tokens

    def _select(self, hidden):
        return mx.argmax(self.lm_head(hidden).reshape(-1)).astype(mx.int32)

    def propose(
        self, history, anchor, features, pos, width, supplement, *, adaptive=False
    ):
        if (
            not adaptive
            or not 2 <= width <= 8
            or len(supplement) != pos + 1
            or supplement[-1] != anchor
        ):
            raise ValueError("expected matching speculation at a live anchor")
        n = len(features)
        start = pos - n
        if not 0 <= start < pos <= 2048:
            raise ValueError("expected a nonempty suffix within the dense window")
        if history[0] is None:
            # When drafting resumes the engine retains a suffix of target states.
            # The KV arrays begin at zero even if their rotary positions do not.
            history[0] = CacheList(KVCache(), KVCache())
            history[1] = start
            history[2] = self.head.at(start)
        cache, origin, head = history[:3]
        local = start - origin
        # Earlier proposals may have used the head's own predicted states.
        # Remove *all* of them before inserting fresh target states.
        if not 0 <= local <= cache[0].offset or cache[0].offset != cache[1].offset:
            raise ValueError("prediction prefix not contiguous")
        extra = cache[0].offset - local
        if extra and cache.trim(extra) != extra:
            raise ValueError("could not discard provisional keys")
        ids = mx.array(supplement[start + 1 : pos + 1], dtype=mx.int32)[None]
        h = head(features[None], self.embed(ids), cache)
        result = []
        for i in range(min(self.depth, width - 1)):
            if i:
                h = head(h[:, -1:], self.embed(result[-1].reshape(1, 1)), cache)
            result.append(self._select(self.head.final(h)))
        if (
            cache[0].offset != pos - origin + len(result) - 1
            or cache[0].offset != cache[1].offset
        ):
            raise ValueError("incorrect draft offset")
        prediction = mx.stack(result)
        mx.async_eval(prediction)
        return prediction
