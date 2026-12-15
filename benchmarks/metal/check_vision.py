"""Exercise a local --vision server using two labels and one synthetic table."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont


def font(size):
    path = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
    return (
        ImageFont.truetype(path, size)
        if path.exists()
        else ImageFont.load_default(size)
    )


def label(color, text):
    image = Image.new("RGB", (640, 384), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((205, 32, 435, 262), fill=color)
    draw.text((320, 315), text, fill="black", font=font(58), anchor="mm")
    return image


def table():
    # 52 x 44 merged patches. Cross two 1,024-token chunks and the QSA
    # threshold in an image, before the question.
    image = Image.new("RGB", (1664, 1408), "white")
    draw = ImageDraw.Draw(image)
    face = font(64)
    draw.rectangle((124, 50, 1500, 190), fill="#183565")
    draw.text((155, 95), "Warehouse inventory", font=face, fill="white")
    rows = [
        ("Oranges", 6312),
        ("Mangoes", 4207),
        ("Cranberries", 8594),
        ("Bananas", 6721),
        ("Pears", 2087),
    ]
    for i, (name, count) in enumerate(rows):
        y = 250 + i * 190
        draw.rectangle((124, y, 1500, y + 152), fill="#E7EFF6")
        draw.text((180, y + 38), name, fill="black", font=face)
        draw.text((1100, y + 38), str(count), fill="black", font=face)
    return image


def part(image, fmt="PNG", detail="auto"):
    out = BytesIO()
    image.save(out, format=fmt)
    data = base64.b64encode(out.getvalue()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/{fmt.lower()};base64,{data}",
            "detail": detail,
        },
    }


def user(text, *images):
    return {"role": "user", "content": [*images, {"type": "text", "text": text}]}


def read_answer(response, stream):
    if not stream:
        data = json.load(response)
        return data["choices"][0]["message"]["content"], data["usage"]
    answer = []
    usage = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        chunk = line[5:].strip()
        if chunk == b"[DONE]" and usage:
            return "".join(answer), usage
        data = json.loads(chunk)
        usage = data.get("usage") or usage
        for choice in data["choices"]:
            answer.append(choice["delta"].get("content") or "")
    raise ValueError("stream did not finish with usage and [DONE]")


def cases():
    a, b = label("red", "LOT 4827"), label("blue", "UNIT 9153")
    read = "What color is the circle? Transcribe all the text exactly. Reply with the color, a comma, and the exact text."
    yield (
        "text",
        [user("What is 19 times 23? Answer with just the number.")],
        "437",
        False,
    )
    yield "red", [user(read, part(a))], "red, LOT 4827", False
    yield "blue", [user(read, part(b))], "blue, UNIT 9153", True
    yield "red-again", [user(read, part(a))], "red, LOT 4827", False
    yield (
        "ordered",
        [
            user(
                "Read each label, in order, separated by a semicolon.", part(b), part(a)
            )
        ],
        "UNIT 9153; LOT 4827",
        False,
    )
    yield (
        "follow-up",
        [
            user("Read the text.", part(a, "JPEG")),
            {"role": "assistant", "content": "LOT 4827"},
            user("What color is the circle? One word only."),
        ],
        "red",
        True,
    )
    yield "low-detail", [user(read, part(b, "WEBP", "low"))], "blue, UNIT 9153", False
    yield (
        "table",
        [
            user(
                "How many mangoes are in the inventory? Reply with only the number.",
                part(table()),
            )
        ],
        "4207",
        False,
    )
    yield (
        "text-again",
        [user("What is 19 times 23? Answer with just the number.")],
        "437",
        True,
    )


def run(post, case):
    name, messages, expected, stream = case
    params = dict(messages=messages, temperature=0, max_tokens=64, stream=stream)
    if stream:
        params["stream_options"] = {"include_usage": True}
    start = time.perf_counter()
    with post(params) as response:
        answer, usage = read_answer(response, stream)
    seconds = time.perf_counter() - start
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if not name.startswith("text") and cached:
        raise ValueError(f"{name} reused {cached} image prompt tokens")
    if name == "table" and usage["prompt_tokens"] < 2288:
        raise ValueError("missing visual tokens")
    ok = answer.strip().casefold() == expected.casefold()
    return dict(
        case=name,
        answer=answer,
        correct=ok,
        prompt=usage["prompt_tokens"],
        cached=cached,
        seconds=round(seconds, 3),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--clients", type=int, default=1, choices=range(1, 9))
    args = p.parse_args()

    def post(params):
        req = Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            json.dumps(dict(model="qwen4", **params)).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urlopen(req, timeout=120)

    for invalid in (
        "file:///example.png",
        "https://example.invalid/a.png",
        "data:image/png;base64,%%%",
    ):
        try:
            post(
                dict(
                    messages=[
                        user(
                            "Read", {"type": "image_url", "image_url": {"url": invalid}}
                        )
                    ]
                )
            ).close()
        except HTTPError as e:
            if e.code != 400 or json.load(e)["error"]["param"] != "messages":
                raise
        else:
            raise ValueError("invalid input was accepted")
    with ThreadPoolExecutor(args.clients) as pool:
        results = list(pool.map(lambda c: run(post, c), cases()))
    for row in results:
        print(json.dumps(row))
    if not all(r["correct"] for r in results):
        raise SystemExit("Check differing answers above")


if __name__ == "__main__":
    main()
