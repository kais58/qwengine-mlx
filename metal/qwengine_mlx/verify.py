"""Single-row Qwen4 verification with exact truncation of the recurrent state.

A rejected suffix must disappear from all four kinds of history. KV pairs can
trim offsets. PLE and the two short convolutions need windows ending at the
accepted prefix. DeltaNet needs a replay of just the accepted recurrence, from
the original FP32 state and the projected values of this very block.
"""

from copy import copy

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList

from .attention import MetalAttention
from .delta import MetalDelta
from .indexer import MetalIndexer
from .options import MATCH_LOOKUP_LIMIT
from .ordered import ordered
from .qmv import MetalSwitch


def supports_ordered(model):
    """The supported target uses M4 Max attention and a BF16 affine Q4 head."""
    head = getattr(model, "lm_head", None)
    return (
        getattr(head, "bits", None) == 4
        and head.group_size == 64
        and head.mode == "affine"
        and head.scales.dtype == mx.bfloat16
        and all(
            isinstance(
                getattr(getattr(layer, "mlp", None), "switch_mlp", None), MetalSwitch
            )
            for layer in model.layers
        )
        and all(
            isinstance(layer.self_attn, MetalAttention)
            and isinstance(layer.self_attn.base.indexer, MetalIndexer)
            and layer.self_attn.base.indexer.fused
            for layer in model.layers
            if layer.layer_type == "full_attention"
        )
    )


def speculation_limit(model, lookup_width):
    """Reserve larger copy blocks for the tested 64 GiB M4 Max profile."""
    if lookup_width:
        info = mx.device_info()
        if (
            info.get("device_name") == "Apple M4 Max"
            and info.get("memory_size", 0) >= 64 * 1024**3
            and supports_ordered(model)
        ):
            return 131072
    return 32768


class _RecordPLE:
    def __init__(self, ple):
        self.layer = copy(ple)
        self.eos = ple.ple_embedding.eos_token_id
        self.window = ple.short_conv_state_len
        self.conv = ple.conv1d

    def __call__(self, h, ids, cache, *, mask):
        self.cache = cache
        prev = cache[3]
        if prev is None:
            # The two missing input tokens are EOS, stored XORed with EOS.
            prev = mx.zeros((ids.shape[0], 2), dtype=ids.dtype)
        self.encoded = mx.concatenate([prev, ids ^ self.eos], axis=1)
        self.layer.conv1d = self._capture
        try:
            return self.layer(h, ids, cache, mask=mask)
        finally:
            self.layer.conv1d = self.conv

    def _capture(self, inputs):
        self.inputs = inputs
        return self.conv(inputs)

    def truncate(self, count):
        self.cache[2] = mx.contiguous(self.inputs[:, count : count + self.window])
        self.cache[3] = mx.contiguous(self.encoded[:, count : count + 2])


class Verifier:
    """One cheap view of the target per request. Shares weights, never mutates modules."""

    def __init__(self, model, *, match_greedy=False):
        self.model = copy(model)
        self.model.model = copy(model.model)
        self.model.model.layers = [copy(layer) for layer in model.layers]
        self.match_greedy = match_greedy
        if match_greedy:
            body = self.model.model
            body.layers = [ordered(layer) for layer in body.layers]
            body.hyper_connection_mixer = ordered(body.hyper_connection_mixer)
            self.model.lm_head = ordered(model.lm_head)
        self.steps = []
        self.ple = []
        for layer in self.model.layers:
            if layer.layer_type == "linear_attention":
                layer.linear_attn = MetalDelta(layer.linear_attn, self.steps)
            elif isinstance(layer.self_attn, MetalAttention):
                layer.self_attn = MetalAttention(
                    layer.self_attn.base,
                    verify_limit=MATCH_LOOKUP_LIMIT if match_greedy else 8,
                )
            if layer.ple is not None:
                rec = _RecordPLE(layer.ple)
                layer.ple = rec
                self.ple.append(rec)

    def __call__(self, ids, cache):
        if self.match_greedy and ids.shape[1] > MATCH_LOOKUP_LIMIT:
            raise ValueError(
                f"ordered verification supports up to {MATCH_LOOKUP_LIMIT} rows"
            )
        if self.steps or ids.shape[0] != 1:
            raise ValueError("finish the previous single-row verification first")
        self.cache = cache
        self.width = ids.shape[1]
        return self.model(ids, cache=cache)

    def commit(self, count):
        if not self.steps or not 1 <= count <= self.width:
            raise ValueError("expected a nonempty prefix of the current block")
        if count < self.width:
            for c in self.cache:
                if isinstance(c, CacheList):
                    # The vision checkpoint adds an empty position state to
                    # text requests. Only the two KV caches can be trimmed.
                    for kv in c.caches:
                        if not isinstance(kv, ArraysCache):
                            kv.trim(self.width - count)
            for step in self.steps:
                step.truncate(count)
            for ple in self.ple:
                ple.truncate(count)
        self.cache = None
        self.steps.clear()
        for ple in self.ple:
            ple.cache = ple.inputs = ple.encoded = None
