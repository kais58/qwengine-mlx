"""Prepare Qwen4 image inputs without handing URLs or paths to the model."""

import base64
import binascii
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path

import numpy as np
from mlx_lm.models.qwen4_exp.processor import Processor
from PIL import Image, ImageOps

MARKER = "<|vision_start|><|image_pad|><|vision_end|>"
MAX_IMAGES = 8
MAX_BYTES = 20 * 1024**2
MAX_PIXELS = 32_000_000
MAX_IMAGE_TOKENS = 8192
_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
_HEADERS = {f"data:{mime};base64": fmt for mime, fmt in _FORMATS.items()}


@dataclass(frozen=True)
class Source:
    data: str | Path = field(repr=False)
    detail: str = "auto"


def image_content(parts, sources):
    """Preserve the order of text and image_url parts in a user message."""
    text = []
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("Expected a content part object")
        kind = part.get("type")
        if kind == "text" and isinstance(part.get("text"), str):
            text.append(part["text"])
        elif kind == "image_url":
            info = part.get("image_url")
            if isinstance(info, str):
                info = {"url": info}
            if not isinstance(info, dict) or not isinstance(info.get("url"), str):
                raise ValueError("image_url needs a base64 data URL in its url field")
            detail = info.get("detail", "auto")
            if detail not in ("auto", "high", "low"):
                raise ValueError("image_url detail must be auto, high or low")
            sources.append(Source(info["url"], detail))
            text.append(MARKER)
        else:
            raise ValueError("Expected text or image_url content parts")
    return "".join(text)


def _read(data, remaining):
    if isinstance(data, Path):
        if not data.is_file():
            raise ValueError(f"Image file not found: {data}")
        with data.open("rb") as f:
            return f.read(remaining + 1), None
    header, sep, payload = data.partition(",")
    if not sep or header.lower() not in _HEADERS:
        raise ValueError("Use a base64 data URL for a PNG, JPEG or WebP image")
    if len(payload) > (remaining + 2) // 3 * 4:
        raise ValueError("Images exceed the 20 MiB request limit")
    try:
        return base64.b64decode(payload, validate=True), _HEADERS[header.lower()]
    except (binascii.Error, ValueError) as e:
        raise ValueError("Invalid base64 image") from e


def _pixels(data, expected, processor):
    try:
        with Image.open(BytesIO(data), formats=list(_FORMATS.values())) as image:
            if expected and image.format != expected:
                raise ValueError("Image format does not match the data URL")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Each image must be at most 32 megapixels")
            if getattr(image, "is_animated", False):
                raise ValueError("Animated images are unsupported")
            image = ImageOps.exif_transpose(image)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                image = Image.new("RGB", image.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            return processor.preprocess_image(np.asarray(image.convert("RGB")))
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError("Cannot decode image as a static PNG, JPEG or WebP") from e


@dataclass(frozen=True)
class Vision:
    processor: Processor
    token_id: int

    @classmethod
    def for_model(cls, model):
        args = getattr(model, "args", None)
        if not getattr(args, "vision_config", None):
            return None
        config = {"vision_config": args.vision_config}
        return cls(Processor.from_config(config), args.image_token_id)

    def prepare(self, tokens, sources):
        """Expand the template's one pad per image before context accounting."""
        if not 1 <= len(sources) <= MAX_IMAGES:
            raise ValueError("Expected 1 to 8 images per request")
        pads = [i for i, token in enumerate(tokens) if token == self.token_id]
        if (
            len(pads) != len(sources)
            or pads[-1] == len(tokens) - 1
            or any(b == a + 1 for a, b in zip(pads, pads[1:]))
        ):
            raise ValueError("Use image_url parts without literal image placeholders")
        expanded, images = [], []
        start = total = 0
        remaining = MAX_BYTES
        for i, source in zip(pads, sources, strict=True):
            data, fmt = _read(source.data, remaining)
            remaining -= len(data)
            if remaining < 0:
                raise ValueError("Images exceed the 20 MiB request limit")
            # Bound the quadratic work of the vision tower independently of
            # the text context length. One merged patch is 32 by 32 pixels.
            limit = 512**2 if source.detail == "low" else 2048**2
            processor = replace(self.processor, max_pixels=limit)
            pixels, count = _pixels(data, fmt, processor)
            total += count
            if total > MAX_IMAGE_TOKENS:
                raise ValueError(
                    "Images exceed 8192 visual tokens. Use detail low or smaller images"
                )
            images.append(pixels)
            expanded.extend(tokens[start:i])
            expanded.extend([self.token_id] * count)
            start = i + 1
        expanded.extend(tokens[start:])
        return expanded, tuple(images)
