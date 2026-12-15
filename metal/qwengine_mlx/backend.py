from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
from huggingface_hub import snapshot_download, try_to_load_from_cache
from mlx import nn
from mlx_lm import load
from mlx_lm.models.qwen4_exp.layers import MLP, SparseMoeBlock, _keep_last

from .attention import MetalAttention
from .delta import MetalDelta
from .indexer import MetalIndexer
from .kernels import kernel
from .mapped import MappedTables
from .ordered import OrderedLinear
from .qmv import MetalSwitch
from .streams import MetalStreams

DEFAULT_CONTEXT = 131072
MODEL = "mlx-community/Qwen4-35B-A3B-4bit-text"
REVISION = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
VISION_MODEL = "mlx-community/Qwen4-35B-A3B-4bit"
VISION_REVISION = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"


@contextmanager
def checkpoint(model_dir, vision):
    if model_dir is not None:
        yield Path(model_dir).expanduser().resolve(strict=True)
        return
    if not vision:
        yield Path(snapshot_download(MODEL, revision=REVISION))
        return

    # These five files have identical LFS hashes at the two pinned revisions.
    # Assemble a private view at load time, leaving both Hub snapshots intact.
    shared = {}
    for i in range(1, 6):
        name = f"model-{i:05}-of-00007.safetensors"
        path = try_to_load_from_cache(MODEL, name, revision=REVISION)
        if isinstance(path, str) and Path(path).is_file():
            shared[name] = Path(path).absolute()
    snapshot = Path(
        snapshot_download(
            VISION_MODEL, revision=VISION_REVISION, ignore_patterns=list(shared)
        )
    )
    if not shared:
        yield snapshot
        return
    with TemporaryDirectory(prefix="qwengine-vision-") as directory:
        view = Path(directory)
        files = {p.name: p.absolute() for p in snapshot.iterdir() if p.is_file()}
        for name, path in (shared | files).items():
            (view / name).symlink_to(path)
        yield view


def row_ids(history, multipliers, sizes, eos):
    batch, stride = history.shape
    heads = sizes.size
    return kernel("ple", ("history", "mults", "sizes"), "rows")(
        inputs=[history.astype(mx.uint32), multipliers, sizes],
        template=[("EOS", eos), ("HEADS_PER_ORDER", heads // 2)],
        grid=(heads, stride - 2, batch),
        threadgroup=(heads, 1, 1),
        output_shapes=[(batch, stride - 2, heads)],
        output_dtypes=[mx.uint32],
    )[0]


class MetalNGramEmbedding(nn.Module):
    """Reuse the checkpoint's quantized tables and MLX-LM's cache layout."""

    def __init__(self, embedding, mapped=None):
        super().__init__()
        if embedding.ngram_size != 3:
            raise ValueError("The Metal kernel requires Qwen4 bigram/trigram tables")
        self._mapped = mapped
        self.ngram_embedding = embedding.ngram_embedding if mapped is None else []
        self._mults = embedding._mults
        self._sizes = embedding._sizes
        self.eos_token_id = embedding.eos_token_id

    def __call__(self, ids, cache=None):
        eos = self.eos_token_id
        # MLX-LM zero-fills the cached history for newly admitted batch rows.
        prev = (
            cache[3] ^ eos
            if cache is not None and cache[3] is not None
            else mx.full((ids.shape[0], 2), eos, ids.dtype)
        )
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=2, lengths=cache.lengths) ^ eos
        rows = row_ids(history, self._mults, self._sizes, eos)
        if self._mapped is not None:
            return self._mapped(rows)
        return mx.concatenate(
            [table(rows[..., i]) for i, table in enumerate(self.ngram_embedding)],
            axis=-1,
        )


def stream_mix(logits, normed, streams):
    width = normed.shape[-1] // streams
    return kernel("mix", ("logits", "normed"), "out")(
        inputs=[logits, normed],
        template=[("T", normed.dtype), ("STREAMS", streams), ("WIDTH", width)],
        grid=(width, normed.size // (streams * width), 1),
        threadgroup=(min(256, width), 1, 1),
        output_shapes=[(*normed.shape[:-1], width)],
        output_dtypes=[normed.dtype],
    )[0]


def select_experts(logits):
    shape = (*logits.shape[:-1], 8)
    return kernel("route", ("logits",), ("indices", "top"))(
        inputs=[logits],
        grid=(32, logits.size // 256, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[mx.uint32, mx.float32],
    )


def combine_experts(routed, weights, shared, gate):
    return kernel("experts", ("routed", "weights", "shared", "gate"), "out")(
        inputs=[routed, weights, shared, gate],
        template=[("T", shared.dtype)],
        grid=(2048, shared.shape[0] * shared.shape[1], 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shared.shape],
        output_dtypes=[shared.dtype],
    )[0]


def supports_shared_down(expert):
    """Qwen4's affine Q4 shared feed-forward layer, with no output bias."""
    if type(expert) is not MLP:
        return False
    down = expert.down_proj
    return (
        type(down) is nn.QuantizedLinear
        and down.bits == 4
        and down.group_size == 64
        and down.mode == "affine"
        and getattr(down, "global_scale", None) is None
        and "bias" not in down
        and down.weight.shape == (2048, 64)
        and down.weight.dtype == mx.uint32
        and down.scales.shape == down.biases.shape == (2048, 8)
        and down.scales.dtype == down.biases.dtype == mx.bfloat16
    )


def shared_down(down, hidden, routed, weights, gate):
    """Project 512 shared channels and blend with the eight routed outputs."""
    n = hidden.shape[1]
    return kernel(
        "shared_down", ("src", "w", "sc", "bi", "routed", "weights", "gate"), "out"
    )(
        inputs=[hidden, down.weight, down.scales, down.biases, routed, weights, gate],
        template=[("T", hidden.dtype)],
        grid=(8192, (n + 15) // 16, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, n, 2048)],
        output_dtypes=[hidden.dtype],
    )[0]


class MetalExperts(SparseMoeBlock):
    """Select eight experts and blend their outputs with the shared expert."""

    def __init__(self, block):
        nn.Module.__init__(self)
        self.gate = block.gate
        self.top_k = block.top_k
        switch = block.switch_mlp
        self.switch_mlp = (
            MetalSwitch(switch) if MetalSwitch.supports(switch) else switch
        )
        self.shared_expert = block.shared_expert
        self.shared_expert_gate = block.shared_expert_gate
        self.fuse_down = mx.device_info()[
            "device_name"
        ] == "Apple M4 Max" and supports_shared_down(self.shared_expert)
        self.train(block.training)

    def __call__(self, x):
        if (
            x.ndim != 3
            or not (x.shape[0] == 1 or x.shape[1] == 1)
            or not 1 <= x.shape[0] * x.shape[1] <= 1024
            or x.shape[2] != 2048
            or x.dtype != mx.bfloat16
            or self.top_k != 8
            or self.gate.weight.shape != (256, 2048)
            or self.gate.weight.dtype != mx.float32
        ):
            return super().__call__(x)
        logits = self.gate(x.astype(mx.float32))
        idx, scores = select_experts(logits)
        weights = mx.softmax(scores, axis=-1)
        routed = self.switch_mlp(x, idx)
        # MLX changes its reduction at 128 rows. Leave the smaller products,
        # including every ordered verification block, on their original path.
        if (
            x.shape[1] > 128
            and self.fuse_down
            and not self.training
            and type(self.shared_expert.down_proj) is nn.QuantizedLinear
        ):
            expert = self.shared_expert
            hidden = nn.silu(expert.gate_proj(x)) * expert.up_proj(x)
            return shared_down(
                expert.down_proj, hidden, routed, weights, self.shared_expert_gate(x)
            )
        return combine_experts(
            routed, weights, self.shared_expert(x), self.shared_expert_gate(x)
        )


def activate_mix(down):
    batch, length = down.shape[:2]
    return kernel("activate", ("down",), ("low", "inject"))(
        inputs=[down],
        template=[("T", down.dtype)],
        grid=(260, batch * length, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, length, 256), (batch, length, 4)],
        output_dtypes=[down.dtype, down.dtype],
    )


def project_mix(layer, x, normed):
    rows = x.shape[0] * x.shape[1]
    return kernel(
        "project_mix", ("inputs", "norm", "weights", "scales", "biases"), "out"
    )(
        inputs=[x, normed, layer.weight, layer.scales, layer.biases],
        template=[("T", x.dtype), ("ROWS", rows)],
        grid=(2048 * (32 if rows == 1 else 16), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*x.shape[:2], 2048)],
        output_dtypes=[x.dtype],
    )[0]


class MetalGatedResidual(nn.Module):
    """Reuse normalized streams for the projection and final mix."""

    def __init__(self, mixer):
        super().__init__()
        self.hc_norm = mixer.hc_norm
        self.input_mix_weight_down = mixer.input_mix_weight_down
        self.input_mix_weight_up = mixer.input_mix_weight_up
        self.lowrank = mixer.lowrank
        self.hc = mixer.hc
        self.use_combine = mixer.use_combine
        up = self.input_mix_weight_up
        self.fused = (
            self.hc == 4
            and self.lowrank == 256
            and self.hc_norm.group_size == 2048
            and self.hc_norm.eps == 1e-6
            and self.hc_norm.weight.dtype == mx.bfloat16
            and isinstance(up, nn.QuantizedLinear)
            and up.weight.shape == (8192, 32)
            and up.group_size == 64
            and up.bits == 4
            and up.mode == "affine"
            and up.scales.dtype == mx.bfloat16
            and "bias" not in up
            and mx.device_info()["device_name"] == "Apple M4 Max"
        )

    def __call__(self, hyper, normed=None):
        if normed is None:
            normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        if (
            self.fused
            and down.ndim == 3
            and (down.shape[0] == 1 or down.shape[1] == 1)
            and 1 <= down.shape[0] * down.shape[1] <= 1024
            and down.dtype == mx.bfloat16
        ):
            if self.use_combine:
                x, inject = activate_mix(down)
            else:
                x = nn.silu(down / self.hc)
            if down.shape[0] * down.shape[1] <= 8 and not isinstance(
                self.input_mix_weight_up, OrderedLinear
            ):
                mixed = project_mix(self.input_mix_weight_up, x, normed)
            else:
                mixed = stream_mix(self.input_mix_weight_up(x), normed, self.hc)
            return (mixed, inject) if self.use_combine else mixed
        x = nn.silu(down[..., : self.lowrank] / self.hc)
        mixed = stream_mix(self.input_mix_weight_up(x), normed, self.hc)
        if self.use_combine:
            return mixed, 2 * mx.sigmoid(down[..., self.lowrank :] / self.hc)
        return mixed


def load_engine(model_dir=None, ple="mmap", *, vision=False):
    if not mx.metal.is_available():
        raise RuntimeError("qwengine-mlx needs an Apple Silicon Mac with Metal")
    mx.set_default_device(mx.gpu)
    with checkpoint(model_dir, vision) as path:
        return _load_engine(path, ple, vision)


def _load_engine(path, ple, vision):
    model, tokenizer, config = load(str(path), return_config=True, lazy=True)
    if config["model_type"] != "qwen4_moe":
        raise ValueError("Expected a Qwen4 MoE checkpoint in MLX format")
    if vision and "vision_tower" not in model.model:
        raise ValueError(
            "Image input needs the Qwen4 MLX checkpoint with vision weights"
        )
    for layer_index, layer in enumerate(model.layers):
        # Qwen4 computes routing logits in float32. Promote the BF16 router
        # once so each decode step reuses the same FP32 weights.
        router = layer.mlp.gate
        if isinstance(router, nn.Linear):
            router.weight = router.weight.astype(mx.float32)
            mx.eval(router.weight)
        layer.attn_hyper_connection = MetalGatedResidual(layer.attn_hyper_connection)
        layer.mlp_hyper_connection = MetalGatedResidual(layer.mlp_hyper_connection)
        if layer.mlp_hyper_connection.fused and isinstance(layer.mlp, SparseMoeBlock):
            layer.mlp = MetalExperts(layer.mlp)
        if layer.mlp_hyper_connection.fused and layer.layer_type == "linear_attention":
            layer.linear_attn = MetalDelta(layer.linear_attn)
        elif layer.mlp_hyper_connection.fused and layer.layer_type == "full_attention":
            layer.self_attn.indexer = MetalIndexer(layer.self_attn.indexer)
            if MetalAttention.supports(layer.self_attn):
                layer.self_attn = MetalAttention(layer.self_attn)
        if layer.ple is not None:
            embedding = layer.ple.ple_embedding
            mapped = (
                MappedTables(path, layer_index, embedding) if ple == "mmap" else None
            )
            layer.ple.ple_embedding = MetalNGramEmbedding(embedding, mapped)
    model.model.hyper_connection_mixer = MetalGatedResidual(
        model.model.hyper_connection_mixer
    )
    if (
        model.model.hyper_connection_mixer.fused
        and getattr(model.model.embed_tokens, "scales", None) is not None
        and model.model.embed_tokens.scales.dtype == mx.bfloat16
        and all(
            layer.attn_hyper_connection.fused and layer.mlp_hyper_connection.fused
            for layer in model.layers
        )
    ):
        # Fused mixers require the M4 Max and BF16 affine Q4 weights.
        model.model = MetalStreams(
            model.model, submit_layers=ple == "gpu" and len(model.layers) == 40
        )
    return model, tokenizer, config["text_config"]["max_position_embeddings"]
