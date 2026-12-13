"""Check attention timings and display the comparison with standard Python."""

import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
SOURCES = {
    "current": "da41b18ae79579b0199e5a136126ee5a5fa0aa10a99214afd7f1c061194c5a88",
    "paired": "e1830235455cbb986d188cd406fd5f1447cb48657e6926baee702101d904ddce",
    "ahead": "6558c70927e3174feaa283616bbacdce7e54a849e562368bc13f11ed9b3f4b54",
}


def audit(rows, device, model=False):
    component = "model" if model else "attention"
    rounds = 6 if model else 12
    pairs = product((4095, 20971) if model else (4095, 20971, 131072), (1, 8, 32, 128))
    ratios = {name: [] for name in ("paired", "ahead")}
    total = 0
    for (length, width), item in zip(pairs, rows, strict=True):
        assert item["component"] == component and item["device"] == device
        assert item["length"] == length and item["width"] == width
        assert item["sources"] == SOURCES
        calls = 128 // width if model else max(1, 32 // width)
        assert item["calls"] == calls
        assert item["active_arrays"] == (102 if model else 0)
        assert item["checked_elements"] == (128 if model else calls * 16 * width * 256)
        total += item["checked_elements"] * rounds * 3
        timings = item["ns"]
        assert set(timings) == set(SOURCES)
        for values in timings.values():
            assert len(values) == rounds and all(
                type(t) is int and t > 0 for t in values
            )
        for mode in ratios:
            ratios[mode].extend(
                a / b for a, b in zip(timings["current"], timings[mode], strict=True)
            )
        divisor = 1e6 * (1 if model else calls)
        print(
            device,
            component,
            length,
            width,
            "ms",
            *[round(median(timings[key]) / divisor, 4) for key in SOURCES],
        )
    print(device, component, "compared", total)
    for name, samples in ratios.items():
        print(
            name,
            "median ratio",
            round(median(samples), 6),
            "wins",
            sum(x > 1 for x in samples),
            "of",
            len(samples),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    path = HERE.parents[3] / "metal/qwengine_mlx/qsa_partial.metal"
    assert sha256(path.read_bytes()).hexdigest() == SOURCES["current"]
    for which in ("local", "max", "model"):
        with gzip.open(HERE / ("kv-" + which + ".jsonl.gz"), "rt") as stream:
            audit(
                map(json.loads, stream),
                "Apple M4" if which == "local" else "Apple M4 Max",
                which == "model",
            )
