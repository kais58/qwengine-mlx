"""Validate and summarize the two isolated M4 Max DeltaNet runs."""

import gzip
import json
from pathlib import Path
from statistics import median

WIDTHS = (1, 2, 4, 6, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 2048)
PACKING = (
    "(8, 64, 0)",
    "(8, 64, 2)",
    "(8, 128, 0)",
    "(8, 256, 0)",
    "(16, 64, 0)",
    "(32, 128, 0)",
)


def check(rows):
    for r, width in zip(rows, WIDTHS, strict=True):
        keys = ("0", *PACKING)
        if width > 768:
            keys += ("512", "768", "1024")
        count = max(2, min(24, 1024 // width))
        assert (
            set(r) == {"width", "n", "ns"} and r["n"] == count and r["width"] == width
        )
        ns = r["ns"]
        assert set(ns) == set(keys)
        for values in ns.values():
            assert len(values) == 12 and all(type(v) is int and v > 0 for v in values)
        times = {k: median(ns[k]) / count / 1000 for k in keys}
        best = min(PACKING, key=times.__getitem__)
        print(
            width,
            "native µs",
            round(times["0"], 2),
            "best packing",
            best,
            round(times["0"] / times[best], 4),
            "chunk gain",
            [(k, round(times["0"] / times[k], 4)) for k in keys[7:]],
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable data checks")
    for name in ("trial", "repeat"):
        print(name)
        path = Path(__file__).with_name(f"recurrence-{name}.jsonl.gz")
        with gzip.open(path, "rt") as f:
            check(map(json.loads, f))
