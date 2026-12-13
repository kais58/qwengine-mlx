"""Check the saved ordered shared expert comparison with standard Python."""

import gzip
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from check_blocks import paired_order  # noqa: E402

WIDTHS = (2, 4, 8, 16, 32, 64, 128)
DEVICE = "Apple M4 Max"


def check(records):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    for i in range(3):
        assert records[i] == dict(
            test="synthetic", sample=i, device=DEVICE, checked=512 * sum(range(2, 129))
        )
    print("Synthetic", sum(r["checked"] for r in records[:3]))
    rows = iter(records[3:])
    for test, seed in (("shared", 39540), ("model", 39541)):
        ratios = []
        times = {w: [] for w in WIDTHS}
        total = 0
        for pair, width, order in paired_order(WIDTHS, seed=seed):
            if not pair:
                continue
            r = next(rows)
            a, b = (r["ns"][k] for k in ("previous", "current"))
            assert all(type(t) is int and t > 0 for t in (a, b))
            ref = dict(
                device=DEVICE,
                test=test,
                pair=pair,
                width=width,
                order=list(order),
                ns=dict(previous=a, current=b),
                checked=width * 40 * 512 if test == "shared" else 128 * 248320,
            )
            if test == "model":
                ref.update(arrays=dict(previous=102, current=102))
            assert r == ref
            total += r["checked"]
            ratios.append(a / b)
            times[width].append((a, b))
        print(test, "per arm", total, "elements")
        for w, samples in times.items():
            a, b = map(median, zip(*samples, strict=True))
            print(
                test,
                w,
                "ms",
                round(a / 1e6, 5),
                round(b / 1e6, 5),
                "median paired ratio",
                round(median(x / y for x, y in samples), 6),
                "wins",
                sum(x > y for x, y in samples),
            )
        print(
            test,
            "median ratio",
            round(median(ratios), 6),
            "wins",
            sum(r > 1 for r in ratios),
            "of",
            len(ratios),
        )
    assert list(rows) == []


if __name__ == "__main__":
    with gzip.open(Path(__file__).with_name("shared-gate.jsonl.gz"), "rt") as f:
        check(list(map(json.loads, f)))
