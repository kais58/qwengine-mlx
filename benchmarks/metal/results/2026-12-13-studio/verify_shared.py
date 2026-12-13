"""Check Q4 down projection and complete prefill comparisons with stdlib."""

import gzip
import json
from pathlib import Path
from statistics import median


WIDTHS = (128, 129, 256, 384, 511, 513, 768, 1024)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(rows):
    require(len(rows) == 18, "incomplete shared down comparisons")
    for i, r in enumerate(rows[:3]):
        require(
            r == dict(sample=i, widths=896, identical=sum(range(129, 1025)) * 2048),
            "missing synthetic widths",
        )
    print(sum(r["identical"] for r in rows[:3]), "synthetic BF16 outputs identical")
    for i, (n, r) in enumerate(zip((*WIDTHS[1:], *WIDTHS), rows[3:], strict=True)):
        component = i < 7
        score = not component and n in (129, 384, 768)
        head = "shared_down" if component else "score" if score else "prefill"
        runs = 12 if component else 6
        expected = dict(
            component=head,
            width=n,
            layers=5 if component else 40,
            arrays=5 if component else 102,
            elements=n * (5 * 2048 if component else 248320 if score else 2048),
            ns=r["ns"],
        )
        if not component:
            expected["offset"] = 2048
        require(
            r == expected and set(r["ns"]) == {"separate", "fused"},
            "wrong recorded dimensions",
        )
        a, b = [r["ns"][k] for k in ("separate", "fused")]
        require(
            len(a) == len(b) == runs and all(type(t) is int and t > 0 for t in a + b),
            "invalid sample",
        )
        print(
            head,
            n,
            round(median(a) / 1e6, 4),
            round(median(b) / 1e6, 4),
            round(median(a) / median(b), 4),
            sum(x > y for x, y in zip(a, b, strict=True)),
            "of",
            runs,
        )


def repeat(series):
    for component in ("shared_down", "model"):
        ratios = []
        for width in WIDTHS:
            selected = [
                row["ns"]
                for trial in series
                for row in trial[3:]
                if (row["component"] == "shared_down") == (component == "shared_down")
                and row["width"] == width
            ]
            if not selected:
                continue
            a, b = [
                [t for samples in selected for t in samples[mode]]
                for mode in ("separate", "fused")
            ]
            gains = [x / y for x, y in zip(a, b, strict=True)]
            print(
                component,
                width,
                round(median(a) / 1e6, 4),
                round(median(b) / 1e6, 4),
                "paired ratio",
                round(median(gains), 5),
                "wins",
                sum(x > 1 for x in gains),
                "of",
                len(gains),
            )
            if width > 128:
                ratios.extend(gains)
        print(
            component,
            "active widths",
            sum(x > 1 for x in ratios),
            "of",
            len(ratios),
            "median paired ratio",
            round(median(ratios), 6),
        )


def consecutive(rows):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from check_blocks import paired_order

    widths = (160, 256, 320, 384, 448, 512, 640, 768, 896)
    schedule = [r for r in paired_order(widths, seed=347) if r[0]]
    for (pair, width, order), row in zip(schedule, rows, strict=True):
        times = row["ns"]
        require(
            row
            == dict(
                prefix=4607,
                width=width,
                order=list(order),
                blocks=3,
                pair=pair,
                limits={"MLX_MAX_OPS_PER_BUFFER": 600, "MLX_MAX_MB_PER_BUFFER": 1024},
                identical_state_arrays=dict.fromkeys(order, 102),
                ns=times,
            )
            and set(times) == set(order)
            and all(type(n) is int and n > 0 for n in times.values()),
            "different verification work or invalid timing",
        )
    for width in (*widths, None):
        times = [r["ns"] for r in rows if width is None or r["width"] == width]
        a, b = [[t[k] for t in times] for k in ("previous", "current")]
        ratios = [x / y for x, y in zip(a, b, strict=True)]
        print(
            "consecutive",
            width or "all",
            "median ms",
            *(round(median(t) / 1e6, 4) for t in (a, b)),
            "paired ratio",
            round(median(ratios), 6),
            "wins",
            sum(x > 1 for x in ratios),
            "of",
            len(ratios),
        )


if __name__ == "__main__":
    series = []
    for name in ("shared-down-first.jsonl.gz", "shared-down.jsonl.gz"):
        with gzip.open(Path(__file__).with_name(name), "rt") as f:
            trial = list(map(json.loads, f))
        check(trial)
        series.append(trial)
    print("Both runs combined")
    repeat(series)
    with gzip.open(Path(__file__).with_name("shared-consecutive.jsonl.gz"), "rt") as f:
        consecutive(list(map(json.loads, f)))
