"""Replay full consecutive fast verification blocks with and without the fused projection.

The model sees a complete input file. The following blocks are supplied
tokens from its requested edit. Time scoring, evaluation and full commits.
Check every greedy choice and the final active state on every repetition.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx

from check_blocks import check_cache, paired_order
from edit_suite import edit_case
from qwengine_mlx.backend import load_engine
from qwengine_mlx.options import decode_buffers
from qwengine_mlx.verify import Verifier

WIDTHS = (160, 256, 320, 384, 448, 512, 640, 768, 896)
BLOCKS = 3


def run(model, base, chunks, fused, limits):
    for layer in model.layers:
        layer.mlp.fuse_down = fused
    view = Verifier(model, match_greedy=False)
    state = deepcopy(base)
    mx.eval([s.state for s in state])
    choices = []
    mx.synchronize()
    start = perf_counter_ns()
    for ids in chunks:
        with mx.config.scoped_update(**limits):
            logits = view(ids, state)
            selected = mx.argmax(
                logits - mx.logsumexp(logits, axis=-1, keepdims=True), axis=-1
            )
            mx.eval(selected)
            choices.append(selected)
            view.commit(ids.shape[1])
    elapsed = perf_counter_ns() - start
    return mx.concatenate(choices, axis=1), state, elapsed


def exercise(checkpoint):
    mx.set_cache_limit(1024**3)
    model, tok, _ = load_engine(checkpoint, "gpu")
    limits = decode_buffers(True, 1)
    if not limits or not all(layer.mlp.fuse_down for layer in model.layers):
        raise ValueError("requires the M4 Max with shared expert projections")
    prompt, edit = edit_case(192, 749, "update")
    ids = tok.apply_chat_template(
        prompt, add_generation_prompt=True, enable_thinking=None, reasoning_effort="off"
    )
    answer = tok.encode(edit, add_special_tokens=False)
    if len(answer) < BLOCKS * max(WIDTHS):
        raise ValueError("edit too short")
    base = model.make_cache()
    for i in range(0, len(ids), 1024):
        model.model(mx.array(ids[i : i + 1024])[None], cache=base)
        mx.eval([s.state for s in base])
    reference = {}
    for pair, width, order in paired_order(WIDTHS, seed=347):
        chunks = [
            mx.array(answer[i : i + width])[None]
            for i in range(0, BLOCKS * width, width)
        ]
        mx.eval(chunks)
        times, counts = {}, {}
        for label in order:
            choices, state, elapsed = run(
                model, base, chunks, label == "current", limits
            )
            if width not in reference:
                reference[width] = choices, state
            expected, previous = reference[width]
            if not mx.array_equal(expected, choices).item():
                raise ValueError(f"changed token at width {width}")
            counts[label] = check_cache(previous, state)
            times[label] = elapsed
        if pair:
            print(
                json.dumps(
                    dict(
                        pair=pair,
                        width=width,
                        blocks=BLOCKS,
                        prefix=len(ids),
                        limits=limits,
                        order=order,
                        ns=times,
                        identical_state_arrays=counts,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    exercise(parser.parse_args().checkpoint)
