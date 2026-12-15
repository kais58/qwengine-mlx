"""No downloads. Exercise the CLI and HTTP image paths with real pixels."""

import asyncio
import base64
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from mlx_lm.models.qwen4_exp.processor import Processor
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app, http
from mlx_lm.server_v2.engine.protocol import Request
from PIL import Image

from qwengine_mlx import backend
from qwengine_mlx.chat import ChatRequest, GenerationParams, chat_completions
from qwengine_mlx.cli import message_images
from qwengine_mlx.vision import MARKER, Source, Vision, image_content
from qwengine_mlx.vision_chat import ImageRequest

PAD = 248056
VISION = Vision(Processor(), PAD)


def picture(color="red", size=(256, 256), fmt="PNG", mode="RGB", **kwargs):
    b = BytesIO()
    Image.new(mode, size, color).save(b, format=fmt, **kwargs)
    return b.getvalue()


def url(data, kind="png"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def part(color="red"):
    return {"type": "image_url", "image_url": {"url": url(picture(color))}}


class VisionTests(unittest.TestCase):
    def test_links_only_common_weights_without_altering_snapshots(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            shared = path / "model-00001-of-00007.safetensors"
            shared.write_bytes(b"shared")
            vision = path / "vision"
            vision.mkdir()
            (vision / "config.json").write_bytes(b"vision")
            (vision / "model-00007-of-00007.safetensors").write_bytes(b"new")

            def cached(model, name, revision):
                self.assertEqual((model, revision), (backend.MODEL, backend.REVISION))
                return str(shared) if name == shared.name else None

            with (
                patch.object(backend, "try_to_load_from_cache", cached),
                patch.object(
                    backend, "snapshot_download", return_value=str(vision)
                ) as download,
                backend.checkpoint(None, True) as view,
            ):
                download.assert_called_once_with(
                    backend.VISION_MODEL,
                    revision=backend.VISION_REVISION,
                    ignore_patterns=[shared.name],
                )
                self.assertTrue((view / shared.name).samefile(shared))
                self.assertEqual((view / "config.json").read_bytes(), b"vision")
                self.assertEqual(
                    (view / "model-00007-of-00007.safetensors").read_bytes(), b"new"
                )
            self.assertFalse(view.exists())
            self.assertFalse((vision / shared.name).exists())
            self.assertTrue(shared.is_file())

    def test_offline_model_dir_and_default_text_do_not_probe_for_images(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(backend, "try_to_load_from_cache") as probe,
            patch.object(
                backend, "snapshot_download", return_value=directory
            ) as download,
        ):
            with backend.checkpoint(directory, True) as path:
                self.assertTrue(path.samefile(directory))
            download.assert_not_called()
            with backend.checkpoint(None, False) as path:
                self.assertTrue(path.samefile(directory))
            download.assert_called_once_with(backend.MODEL, revision=backend.REVISION)
            probe.assert_not_called()

    def test_interleaved_parts_and_different_grids(self):
        parts = [
            part(),
            {"type": "text", "text": "compare with"},
            {"type": "image_url", "image_url": url(picture("blue", (384, 256)))},
        ]
        messages = [{"role": "user", "content": parts}]
        sources = message_images(messages)
        self.assertEqual(messages[0]["content"], MARKER + "compare with" + MARKER)
        tokens, pixels = VISION.prepare([1, PAD, 2, PAD, 3], sources)
        self.assertEqual(tokens, [1] + [PAD] * 64 + [2] + [PAD] * 96 + [3])
        self.assertEqual(pixels[0][:, 0, 0].tolist(), [1, -1, -1])
        self.assertEqual(pixels[1][:, 0, 0].tolist(), [-1, -1, 1])

    def test_path_orientation_alpha_and_low_detail(self):
        with TemporaryDirectory() as folder:
            local = Path(folder) / "portrait.jpg"
            exif = Image.Exif()
            exif[274] = 6
            local.write_bytes(picture("black", (256, 512), "JPEG", exif=exif))
            _, (oriented,) = VISION.prepare([PAD, 9], [Source(local)])
            self.assertEqual(oriented.shape, (3, 256, 512))
        transparent = url(picture((255, 0, 0, 0), mode="RGBA"))
        _, (white,) = VISION.prepare([PAD, 9], [Source(transparent)])
        self.assertEqual(white[:, 0, 0].tolist(), [1, 1, 1])
        large = url(picture("blue", (1024, 1024), "WEBP"), "webp")
        for detail, count in [("auto", 1024), ("high", 1024), ("low", 256)]:
            tokens, _ = VISION.prepare([PAD, 9], [Source(large, detail)])
            self.assertEqual(len(tokens), count + 1)

    def test_input_bounds_before_inference(self):
        image = Source(url(picture()))
        with self.assertRaisesRegex(ValueError, "1 to 8"):
            VISION.prepare([PAD, 9] * 9, [image] * 9)
        for tokens in [[1], [1, PAD], [PAD, 1, PAD, 2]]:
            with self.assertRaisesRegex(ValueError, "placeholders"):
                VISION.prepare(tokens, [image])
        for name, limit, match in [
            ("MAX_BYTES", len(picture()) * 2 - 1, "20 MiB"),
            ("MAX_PIXELS", 256 * 256 - 1, "megapixels"),
            ("MAX_IMAGE_TOKENS", 127, "visual tokens"),
        ]:
            with (
                patch("qwengine_mlx.vision." + name, limit),
                self.assertRaisesRegex(ValueError, match),
            ):
                VISION.prepare([PAD, 1, PAD, 2], [image] * 2)

    def test_rejects_unsupported_formats_and_non_image_urls(self):
        for data in [
            "file:///private/image.png",
            "https://example.com/img.png",
            "/tmp/a.png",
            "data:image/png;base64,!!",
            url(b"bad"),
            url(picture(), "jpeg"),
            url(picture(fmt="GIF")),
            url(
                picture(
                    "red",
                    fmt="PNG",
                    save_all=True,
                    append_images=[Image.new("RGB", (256, 256), "blue")],
                )
            ),
        ]:
            with self.assertRaises(ValueError):
                VISION.prepare([PAD, 9], [Source(data)])
        for bad in [None, {}, True, {"url": 12}, {"url": "x", "detail": "unknown"}]:
            with self.assertRaises(ValueError):
                image_content([{"type": "image_url", "image_url": bad}], [])
        with self.assertRaisesRegex(ValueError, "user"):
            message_images([{"role": "assistant", "content": [part()]}])


class Captured(Exception):
    pass


class RouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        def submit(request):
            raise Captured(request)

        self.state = app.ServerState(
            engine=SimpleNamespace(
                vision=VISION, submit=submit, config=settings.EngineConfig()
            ),
            tokenizer=SimpleNamespace(
                tool_parser=None, tool_call_start=None, tool_call_end=None
            ),
            config=settings.ServerConfig(
                model_id="qwen4", default_params=GenerationParams(match_greedy=True)
            ),
        )
        self.addCleanup(self.state.prompts._executor.shutdown)

    async def send(self, content, role="user"):
        body = ChatRequest(
            messages=[{"role": role, "content": content}],
            speculative=True,
            max_tokens=32,
        )
        try:
            await chat_completions(
                body, SimpleNamespace(receive=asyncio.Future), self.state
            )
        except Captured as result:
            return result.args[0]
        self.fail("engine did not receive the request")

    async def test_concurrent_images_keep_distinct_pixels_and_text_settings(self):
        def render(tokenizer, messages, *, params, **kw):
            text = messages[0]["content"]
            if text == "hello":
                return Request([3, 4], params=params)
            self.assertEqual(text, MARKER + "read")
            return Request(
                [1, PAD, 2],
                params=params,
                text_state="reasoning",
                parse_tool_calls=False,
                checkpoints=((2, "user"),),
            )

        with patch("mlx_lm.server_v2.chat.rendering.from_messages", render):
            red, text, blue = await asyncio.gather(
                self.send([part(), {"type": "text", "text": "read"}]),
                self.send("hello"),
                self.send([part("blue"), {"type": "text", "text": "read"}]),
            )
        for request, color in [(red, [1, -1, -1]), (blue, [-1, -1, 1])]:
            self.assertIsInstance(request, ImageRequest)
            self.assertEqual(request.pixels[0][:, 0, 0].tolist(), color)
            self.assertEqual(request.tokens, (1,) + (PAD,) * 64 + (2,))
            self.assertFalse(request.params.speculative)
            self.assertFalse(request.parse_tool_calls)
            self.assertEqual(request.checkpoints, ())
            self.assertEqual(request.text_state, "reasoning")
        self.assertIs(type(text), Request)
        self.assertTrue(text.params.speculative and text.params.match_greedy)
        self.assertTrue(self.state.config.default_params.speculative)

    async def test_bad_requests_fail_before_submit(self):
        with self.assertRaisesRegex(http.APIError, "user"):
            await self.send([part()], role="system")
        with patch(
            "mlx_lm.server_v2.chat.rendering.from_messages",
            return_value=Request([1, PAD, 2], params=GenerationParams()),
        ):
            with self.assertRaisesRegex(http.APIError, "base64") as caught:
                await self.send(
                    [{"type": "image_url", "image_url": {"url": "file:///bad"}}]
                )
            self.assertEqual(caught.exception.status, 400)
        self.state.engine.vision = None
        with self.assertRaisesRegex(http.APIError, "--vision"):
            await self.send([part()])
