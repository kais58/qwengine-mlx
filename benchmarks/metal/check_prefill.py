"""Compare the wide M4 Max expert path to MLX on identical full-model inputs.

Run on an isolated worker. A row is one supplied input position. Timings
measure prompt processing or teacher-forced scoring, never generated tokens.
"""

import argparse
import json
from pathlib import Path
import random
from statistics import median
import time
from unittest.mock import patch

from check_blocks import check_cache
from edit_suite import edit_case

WIDTHS = (128, 187, 256, 384, 385, 511, 768, 1024)
TRIALS = (
    (128, 6, True),
    (256, 4, False),
    (512, 4, True),
    (768, 4, True),
    (1024, 3, False),
)


def plain(layer, x, indices):
    return layer(x, indices)


def compare(model, ids):
    import mlx.core as mx
    from qwengine_mlx import qmv

    before, after = model.make_cache(), model.make_cache()
    with patch.object(qmv, "grouped", plain):
        expected = model(ids, cache=before)
        mx.eval(expected, [layer.state for layer in before])
    calls = 0
    grouped = qmv.grouped

    def checked(*args):
        nonlocal calls
        calls += 1
        return grouped(*args)

    with patch.object(qmv, "grouped", checked):
        logits = model(ids, cache=after)
        mx.eval(logits, [layer.state for layer in after])
    if calls != len(model.layers):
        raise ValueError(f"Only {calls} layers used the test path")
    if logits.shape != expected.shape or logits.dtype != expected.dtype:
        raise ValueError("Changed output shape or dtype")
    different = mx.sum(logits != expected).item()
    if different:
        raise ValueError(f"{different} changed logits at width {ids.size}")
    return dict(
        width=ids.size,
        logits=logits.size,
        different=different,
        layers=calls,
        identical_state_arrays=check_cache(before, after),
    )


def time_blocks(model, ids, width, blocks, score):
    import mlx.core as mx
    from qwengine_mlx import qmv
    from qwengine_mlx.verify import Verifier

    rng = random.Random(243)
    profiles = {"mlx": plain, "tiles": qmv.grouped}
    order = list(profiles)
    samples = {name: [] for name in order}
    expected = None
    for attempt in range(6):
        rng.shuffle(order)
        for name in order:
            cache = model.make_cache()
            verifier = Verifier(model)
            guesses = []
            with patch.object(qmv, "grouped", profiles[name]):
                start = time.perf_counter_ns()
                for i in range(blocks):
                    x = ids[:, i * width : (i + 1) * width]
                    if score:
                        logits = verifier(x, cache) if i else model(x, cache=cache)
                        best = mx.argmax(logits, axis=-1)
                        mx.eval(best)
                        guesses.append(best)
                        if i:
                            verifier.commit(width)
                    else:
                        model.model(x, cache=cache)
                        mx.eval([c.state for c in cache])
                elapsed = time.perf_counter_ns() - start
            if guesses:
                found = mx.concatenate(guesses, axis=1).tolist()
                if expected is not None and found != expected:
                    raise ValueError(f"Changed choices at width {width}")
                expected = found
            if attempt:  # Drop one warm-up per profile.
                samples[name].append(elapsed)
    rates = {k: width * blocks * 1e9 / median(v) for k, v in samples.items()}
    return dict(width=width, blocks=blocks, head=score, ns=samples, rows_s=rates)


def main():
    import mlx.core as mx
    from qwengine_mlx.backend import load_engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--time", action="store_true", help="also run five paired timings"
    )
    args = parser.parse_args()
    model, tokenizer, _ = load_engine(args.checkpoint, "gpu")
    mx.set_cache_limit(1024**3)
    mx.eval(model.state)
    messages, _ = edit_case(192, 993, "update")
    ids = mx.array(
        [
            tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=None,
                reasoning_effort="off",
            )
        ]
    )
    mx.eval(ids)
    if ids.size < max(w * b for w, b, _ in TRIALS):
        raise ValueError("Unexpectedly short input")
    with mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER=50, MLX_MAX_MB_PER_BUFFER=50):
        for width in WIDTHS:
            print(json.dumps(compare(model, ids[:, :width])), flush=True)
        if args.time:
            for trial in TRIALS:
                print(json.dumps(time_blocks(model, ids, *trial)), flush=True)


if __name__ == "__main__":
    main()
