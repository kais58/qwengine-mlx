"""Keep each image prefill private while sharing MLX-LM's text decode queue."""

from copy import copy
from dataclasses import dataclass, field, replace

import mlx.core as mx
from mlx_lm.server_v2.api import http
from mlx_lm.server_v2.engine.protocol import Request

from .vision import image_content


@dataclass(frozen=True, kw_only=True)
class ImageRequest(Request):
    pixels: tuple[mx.array, ...] = field(repr=False, compare=False)


class ImagePrompts:
    """Run image decoding on the prompt pool before admitting the request."""

    def __init__(self, queue, vision, sources, lookup=False):
        self.queue, self.vision, self.sources = queue, vision, sources
        self.lookup = lookup

    def run(self, render, *args, **kwargs):
        def build():
            request = render(*args, **kwargs)
            try:
                tokens, pixels = self.vision.prepare(request.tokens, self.sources)
            except ValueError as e:
                raise http.APIError(400, str(e), param="messages") from e
            # Image placeholders identify positions, not image content. Never
            # look up text checkpoints, copy prompt spans or draft from them.
            # With --image-lookup, only earlier answers can supply proposals.
            return ImageRequest(
                tokens,
                params=replace(
                    request.params,
                    speculative=self.lookup and request.params.speculative,
                ),
                text_state=request.text_state,
                parse_tool_calls=request.parse_tool_calls,
                pixels=pixels,
            )

        return self.queue.run(build)


def with_images(body, state):
    """Translate just the image parts before MLX-LM validates text messages."""
    sources = []
    messages = list(body.messages)
    for i, message in enumerate(messages):
        parts = message.content
        if not isinstance(parts, list) or not any(p.type == "image_url" for p in parts):
            continue
        vision = getattr(state.engine, "vision", None)
        if vision is None:
            raise http.APIError(
                400,
                "Start qwengine-serve with --vision to accept images",
                param="messages",
            )
        if message.role != "user":
            raise http.APIError(
                400, "Only user messages can contain images", param="messages"
            )
        try:
            content = image_content([part.model_dump() for part in parts], sources)
        except ValueError as e:
            raise http.APIError(400, str(e), param="messages") from e
        messages[i] = message.model_copy(update={"content": content})
    if not sources:
        return body, state
    state = copy(state)
    state.prompts = ImagePrompts(
        state.prompts, vision, sources, getattr(state.engine, "image_lookup", False)
    )
    return body.model_copy(update={"messages": messages}), state


class _ImagePrefill:
    def __init__(self, model, request):
        # embed_inputs keeps a mutable MRoPE cursor on the model. Give the
        # request its own cursor, including across cancellation or a borrowed
        # text turn. This shallow view shares all the weights.
        self.view = copy(model)
        self.ids = mx.array([request.tokens[:-1]])
        self.inputs = self.view.embed_inputs(self.ids, pixel_values=request.pixels)

    def step(self, cache, start, room):
        end = min(start + room, self.ids.shape[1])
        self.view(
            self.ids[:, start:end],
            cache=cache,
            input_embeddings=self.inputs[:, start:end],
        )
        mx.async_eval([c.state for c in cache])
        mx.clear_cache()
        return end


def install_image_prefill(worker):
    """Use fresh caches for images. Text keeps its normal branch scheduling."""
    start, chunk, store = (
        worker._start_prefill,
        worker._prefill_chunk,
        worker._store_cache,
    )
    model = worker._model

    def start_request(generation):
        request = generation.request
        if not isinstance(request, ImageRequest):
            return start(generation)
        worker._prefilling = generation
        generation.prompt_cache = model.make_cache()
        generation._images = _ImagePrefill(model, request)
        generation.request = replace(request, pixels=())

    def prefill_chunk(generation, room):
        if not isinstance(generation.request, ImageRequest):
            return chunk(generation, room)
        pos = generation.num_prefilled
        generation.num_prefilled = generation._images.step(
            generation.prompt_cache, pos, room
        )
        if generation.is_prefilled:
            del generation._images
        return generation.num_prefilled - pos

    def store_text(cache, tokens, *, cache_type="assistant"):
        # Also covers cancelled prefills and removed rows of a mixed batch.
        # A text-only batch has no visual position deltas.
        if model.model.position_state(cache)[0] is None:
            store(cache, tokens, cache_type=cache_type)

    worker._start_prefill = start_request
    worker._prefill_chunk = prefill_chunk
    worker._store_cache = store_text
