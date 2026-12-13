"""Verify full-model parity and paired timings for both expert kernels."""

from statistics import median

from verify import read
from check_blocks import CASES, DRAFT_WIDTHS, WIDE, WIDTHS, paired_order
from check_prefill import TRIALS, WIDTHS as PROMPT_WIDTHS

EXPERT = {
    "previous": "a3f472e83d5653cf7a1693ac8c7bffd8e70d0f0d5c25d929e2934a0a0d7ec1b3",
    "current": "c218c05447c22d26e2e06f44c3ad32fe8373350e23c1ce58023f2154aa1f595a",
}
EARLY = "89f8667e1f0698919314455792a58b87206e30544e93444bab0492ac2817b758"
MASKED = "6b6f82fe94795f15f900a44bb856807c3ead118c1844fc87764c36f1971534c4"
RECENT = "e11b7b686653d1057815209ef522fb1113cf3f7862fa9f6aca3de2bb9ef99c94"
LATEST = "5cb3fd19b098b1cc45d477bd349dd0b210f4b5fc6963eee9e9346cb7fa59b7d4"


def pairs(rows, widths, hashes, positions=None):
    trials = {w: (n, head) for w, n, head in TRIALS}
    sequence = [item for item in paired_order(widths) if item[0]]
    for (i, width, order), row in zip(sequence, rows, strict=True):
        if positions is None:
            blocks, head = trials[width]
            details = dict(blocks=blocks, head=head)
        else:
            details = dict(positions=positions, offset=3411)
        times = row["ns"]
        assert set(times) == set(order)
        assert all(type(v) is int and v > 0 for v in times.values())
        assert row == dict(
            **details,
            pair=i,
            width=width,
            order=list(order),
            sha256=hashes,
            ns=times,
            identical_state_arrays=dict.fromkeys(order, 102),
        )

    for width in list(widths) + ["all"]:
        samples = [r["ns"] for r in rows if width == "all" or r["width"] == width]
        ratios = [r["previous"] / r["current"] for r in samples]
        speeds = []
        if width != "all":
            count = positions or trials[width][0] * width
            speeds = [
                round(count * 1e9 / median(r[k] for r in samples), 2)
                for k in ("previous", "current")
            ]
        print(
            width,
            *speeds,
            "ratio",
            round(median(ratios), 5),
            "wins",
            sum(v > 1 for v in ratios),
            "/",
            len(samples),
        )


def prefill(rows):
    n = len(PROMPT_WIDTHS)
    for width, row in zip(PROMPT_WIDTHS, rows[:n], strict=True):
        assert row == dict(
            width=width,
            logits=width * 248320,
            different=0,
            layers=40,
            identical_state_arrays=102,
        )
    print("prompt logits", sum(r["logits"] for r in rows[:n]))
    pairs(rows[n:], [w for w, _, _ in TRIALS], EXPERT)


def scoring(rows, wide):
    checks = [(n, w, w) for n, w in CASES]
    checks.extend(
        (n, w, k) for (n, w), k in zip(CASES, (1, 4, 2, 3, 5, 7), strict=True)
    )
    if wide:
        checks = WIDE
    for (offset, width, keep), row in zip(checks, rows[: len(checks)], strict=True):
        assert row == dict(
            offset=offset,
            width=width,
            keep=keep,
            logits=keep * 248320,
            different=0,
            identical_state_arrays=102,
        )
    print("matching logits", sum(r["logits"] for r in rows[: len(checks)]))
    hashes = dict(previous=EARLY if wide else RECENT, current=LATEST)
    split = len(checks) + 6 * len(WIDTHS)
    pairs(rows[len(checks) : split], WIDTHS, hashes, 384)
    if wide:
        assert len(rows) == split
    else:
        pairs(rows[split:], DRAFT_WIDTHS, hashes, 840)


def projections():
    rows = read("fields-blocks")
    expected = [(n, w, w) for n, w in CASES]
    expected.extend(
        (n, w, k) for (n, w), k in zip(CASES, (1, 4, 2, 3, 5, 7), strict=True)
    )
    expected.extend(WIDE)
    for (offset, width, keep), r in zip(expected, rows, strict=True):
        assert r == dict(
            offset=offset,
            width=width,
            keep=keep,
            logits=keep * 248320,
            different=0,
            identical_state_arrays=102,
        )
    print(
        len(rows),
        "boundaries",
        sum(r["logits"] for r in rows),
        "logits",
        sum(r["identical_state_arrays"] for r in rows),
        "arrays",
    )
    for group, previous in (("pairs", EARLY), ("stripes", MASKED)):
        print(group)
        pairs(
            read("fields-" + group),
            WIDTHS,
            dict(previous=previous, current=RECENT),
            384,
        )


def shortcuts():
    cases = [
        ("index", (1, 4, 8, 16, 32, 64, 128), ("full", "keys")),
        ("overlap", (1, 2, 4, 8, 16, 32, 64, 128), ("serial", "auxiliary")),
        ("layout", (4, 8, 32, 64, 128, 256, 384, 512, 768, 1024), ("rows", "tiles")),
    ]
    rows = iter(read("fields-shortcuts"))
    for component, widths, labels in cases:
        for w in widths:
            r = next(rows)
            assert (r["component"], r["width"]) == (component, w)
            if component == "layout":
                layers = 1
                arrays = max(1, min(16, 256 // w))
                elements = arrays * w * 8 * 2048
            else:
                layers = 10
                arrays = layers * (2 if component == "index" else 1)
                elements = arrays * w * (128 if component == "index" else 2048)
            assert (r["layers"], r["arrays"], r["elements"]) == (
                layers,
                arrays,
                elements,
            )
            samples = r["ns"]
            assert tuple(samples) == labels
            for v in samples.values():
                assert len(v) == 12 and all(type(t) is int and t > 0 for t in v)
            a, b = (samples[k] for k in labels)
            gains = [x / y for x, y in zip(a, b, strict=True)]
            print(
                component,
                w,
                "microseconds",
                round(median(a) / 1000, 2),
                round(median(b) / 1000, 2),
                "median ratio",
                round(median(gains), 5),
                "wins",
                sum(g > 1 for g in gains),
            )
    assert next(rows, None) is None


def verify(label, rows):
    if label == "prefill":
        prefill(rows)
    else:
        scoring(rows, label == "lookup")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    projections()
    shortcuts()
    for label in ("prefill", "lookup", "verification"):
        print(label)
        verify(label, read("adaptive-" + label))
