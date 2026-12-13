"""Audit the M4 and M4 Max index timings and peak MLX allocations."""

import gzip
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def variants(queued):
    return ("0", "lazy", "queued") if queued else ("0", "256", "512")


def validate(data, full, *, queued=False):
    cases = [(1024, n) for n in (65536, 65540, 69632, 98304, 123948, 131072)]
    cases.extend((768, n) for n in (98304, 123948, 131072))
    inputs = [("index", n - w, w, 1, 2 * 2052 * w) for w, n in cases]
    if full:
        compared = dict(hidden=2048 * 3072, arrays=102, attention_calls=30)
        inputs.extend(("model", n, 1024, 3, compared) for n in (65536, 98304, 120832))
    for r, (case, offset, width, parts, counts) in zip(data, inputs, strict=True):
        assert set(r) == set(
            "component offset width parts ns extra_bytes compared".split()
        )
        assert (r["component"], r["offset"], r["width"], r["parts"]) == (
            case,
            offset,
            width,
            parts,
        )
        assert r["compared"] == counts
        for field in ("ns", "extra_bytes"):
            assert set(r[field]) == set(variants(queued))
            for values in r[field].values():
                assert len(values) == (12 if case == "index" else 6)
                assert all(type(v) is int and v > 0 for v in values)


def report(data, *, queued=False):
    labels = variants(queued)
    print(
        "component last position width | median ms, median extra MiB | "
        f"policies {labels} | each variant relative to full, paired wins"
    )
    for r in data:
        ns = r["ns"]
        extra = r["extra_bytes"]

        def ms(key):
            return median(ns[key]) / 1e6

        cells = [f"{ms(k):.2f} {median(extra[k]) / 2**20:.2f}" for k in labels]
        for key in labels[1:]:
            wins = sum(a < b for a, b in zip(ns[key], ns["0"], strict=True))
            cells.append(f"{key} {ms('0') / ms(key):.3f}x {wins}/{len(ns['0'])}")
        print(
            r["component"],
            r["offset"] + r["width"] * r["parts"],
            r["width"],
            " | ".join(cells),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable the data checks")
    for name, queued in (("memory", False), ("queued", True)):
        for device, full in (("m4", False), ("m4-max", True)):
            with gzip.open(HERE / f"score-{name}-{device}.jsonl.gz", "rt") as stream:
                data = list(map(json.loads, stream))
            validate(data, full, queued=queued)
            print(name, device)
            report(data, queued=queued)
