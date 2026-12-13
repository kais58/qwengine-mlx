"""Check wider matched projection trials and summarize per-block times."""

from statistics import median
from verify import read

WIDTHS = (64, 128, 192, 256, 384, 768)
CUTS = (
    (2007, 129, 128),
    (1020, 192, 137),
    (2499, 256, 256),
    (3337, 384, 291),
    (3411, 768, 768),
)


def check(rows):
    for (offset, width, keep), r in zip(CUTS, rows[: len(CUTS)], strict=True):
        assert r == dict(
            offset=offset,
            width=width,
            keep=keep,
            logits=keep * 248320,
            different=0,
            identical_state_arrays=102,
        )
    stream = iter(rows[len(CUTS) :])
    print("logits", sum(r["logits"] for r in rows[: len(CUTS)]))
    for offset in (3411, 123948):
        by_width = {w: [] for w in WIDTHS}
        for i in range(len(WIDTHS)):
            order = WIDTHS[i:] + WIDTHS[:i]
            for width in order[::-1] if i % 2 else order:
                r = next(stream)
                times = r["ns"]
                assert len(times) == 768 // width
                assert all(type(t) is int and t > 0 for t in times)
                assert type(r["extra_bytes"]) is int and r["extra_bytes"] > 0
                assert r == dict(
                    trial=i + 1,
                    offset=offset,
                    width=width,
                    positions=768,
                    identical_state_arrays=102,
                    ns=times,
                    extra_bytes=r["extra_bytes"],
                )
                by_width[width].append(r)
        print("offset", offset)
        print(
            "width, median positions/s, median and maximum step ms, median peak extra MiB"
        )
        for width, trials in by_width.items():
            times = [t for r in trials for t in r["ns"]]
            print(
                width,
                round(768e9 / median(sum(r["ns"]) for r in trials), 2),
                round(median(times) / 1e6, 2),
                round(max(times) / 1e6, 2),
                round(median(r["extra_bytes"] for r in trials) / 2**20, 2),
            )
    assert next(stream, None) is None


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    check(read("extended"))
