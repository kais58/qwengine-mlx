"""Fuse residual injection into the next mixer's per-stream RMSNorm."""

import mlx.core as mx
from mlx import nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.qwen4_exp.layers import _inject
from mlx_lm.models.qwen4_exp.model import Qwen4ExpModel

from .kernels import kernel


def inject_norm(h, x, gate, weight):
    return kernel("inject_norm", ("h", "x", "gate", "w"), ("out", "norm"))(
        inputs=[h, x, gate, weight],
        template=[("T", h.dtype)],
        grid=(2048, h.shape[0] * h.shape[1], 1),
        threadgroup=(512, 1, 1),
        output_shapes=[h.shape, h.shape],
        output_dtypes=[h.dtype, h.dtype],
    )


class MetalStreams(Qwen4ExpModel):
    """Keep the two views local to this call, including during verification."""

    def __init__(self, body, *, submit_layers=False):
        nn.Module.__init__(self)
        self.submit_layers = submit_layers
        self.layers = body.layers
        self.hc = body.hc
        self.block = body.block
        if "vision_tower" in body:
            self.vision_tower = body.vision_tower
        self.embed_tokens = body.embed_tokens
        self.hyper_connection_mixer = body.hyper_connection_mixer
        self.first_attention = body.first_attention
        self.first_linear = body.first_linear
        self.train(body.training)

    def __call__(self, ids, cache=None, input_embeddings=None, deltas=None):
        if (
            cache is None
            or input_embeddings is not None
            or deltas is not None
            # After the final image, text continues at the largest visual
            # coordinate. The literal cache offset would rotate the wrong keys.
            or ("vision_tower" in self and self.position_state(cache)[0] is not None)
            # Pointwise kernels can also cover one token from each sequence.
            # Preserve the batch axis for attention, PLE and recurrent state.
            or not (ids.shape[0] == 1 or ids.shape[1] == 1)
            or not 1 <= ids.size <= 1024
        ):
            return super().__call__(ids, cache, input_embeddings, deltas)

        # Short forwards spend a large fraction of the step building the
        # graph. Queue one expert result at a time so the GPU can start on
        # the first layer while Python is still building the next. A wide
        # prefill or a merged batch gets little from the extra submissions.
        submit = (
            self.submit_layers
            and not self.training
            and ids.shape[0] == 1
            and ids.shape[1] <= 128
        )
        h = self.embed_tokens(ids)
        mask = create_attention_mask(h, cache=cache[self.first_attention][0])
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
        h = mx.tile(h, (1, 1, self.hc))
        normed = None
        for i, (layer, state) in enumerate(zip(self.layers, cache, strict=True)):
            if layer.ple is not None:
                h = h + layer.ple(h, ids, state, mask=conv_mask)
            x, gate = layer.attn_hyper_connection(h, normed)
            if layer.layer_type == "linear_attention":
                x = layer.linear_attn(x, conv_mask, state)
            else:
                x = layer.self_attn(x, mask, state)

            mix = layer.mlp_hyper_connection
            h, normed = inject_norm(h, x, gate, mix.hc_norm.weight)
            x, gate = mix(h, normed)
            x = layer.mlp(x)
            if submit:
                mx.async_eval(x)
            # PLE changes the raw stream before the next normalization.
            if i + 1 < len(self.layers):
                following = self.layers[i + 1]
                if following.ple is not None:
                    h, normed = _inject(h, x, gate), None
                    continue
                mix = following.attn_hyper_connection
            else:
                mix = self.hyper_connection_mixer
            h, normed = inject_norm(h, x, gate, mix.hc_norm.weight)
        return self.hyper_connection_mixer(h, normed)
