"""Fixed-size synthetic inventory lookups with separate, checkable answers."""

from random import Random
from hashlib import sha256


def inventory(trial, count=32, n=679):
    rng = Random(1692 + trial)
    serials = rng.sample(range(100000, 1000000), n)
    locations = rng.sample(range(1000, 10000), n)
    lines = [
        "Return only the six digits of the serial number for the requested bin. "
        "Do not include spaces or any other text.",
        "Bin,Serial",
        *(f"{b},{s}" for b, s in zip(locations, serials, strict=True)),
        "Find the serial number for bin ",
    ]
    prompt = "\n".join(lines)
    for i in rng.sample(range(n), count):
        yield prompt + str(locations[i]), str(serials[i])


def digest(rows):
    return sha256(repr(tuple(tuple(row) for row in rows)).encode()).hexdigest()
