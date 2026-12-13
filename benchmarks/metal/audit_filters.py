"""Run a test worker that checks every bypass against the full MLX-LM filters.

Supply a new JSONL file as the first argument and the usual server options
after it. Only the filter settings and row counts are logged. These requests
perform extra work, so measure throughput in a separate uninstrumented run.
"""

import json
from pathlib import Path
import sys
from unittest.mock import patch


def audit(logprobs, fixed, top_p, top_k, min_p):
    import mlx.core as mx
    from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p

    # Process every row, including those sent to the normal sampler. Cap
    # the scratch space used by the native sort on a wide copy.
    totals = [0, 0, 0]
    for i in range(0, len(logprobs), 32):
        block = logprobs[i : i + 32]
        skip = fixed[i : i + 32]
        filtered = apply_top_p(block, top_p) if top_p < 1 else block
        if min_p:
            filtered = apply_min_p(filtered, min_p)
        if top_k:
            filtered = apply_top_k(filtered, top_k)
        single = mx.sum(mx.isfinite(filtered), axis=-1) == 1
        same = mx.argmax(block, axis=-1) == mx.argmax(filtered, axis=-1)
        counts = mx.stack(
            [mx.sum(skip), mx.sum(single), mx.sum(skip & ~(single & same))]
        )
        totals = [a + b for a, b in zip(totals, counts.tolist(), strict=True)]
    return dict(
        width=len(logprobs),
        vocab=logprobs.shape[-1],
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        skipped=totals[0],
        native_single=totals[1],
        wrong=totals[2],
    )


def main():
    from qwengine_mlx import server, speculative

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    path = Path(sys.argv[1])
    native = speculative._singletons

    def checked(logprobs, top_p, *, top_k=0, min_p=0.0):
        fixed = native(logprobs, top_p, top_k=top_k, min_p=min_p)
        row = audit(logprobs, fixed, top_p, top_k, min_p)
        print(json.dumps(row), file=output, flush=True)
        if row["wrong"]:
            raise ValueError("bypass differs from native sampling support")
        return fixed

    with (
        path.open("x") as output,
        patch.object(sys, "argv", [sys.argv[0], *sys.argv[2:]]),
        patch.object(speculative, "_singletons", checked),
    ):
        server.main()


if __name__ == "__main__":
    main()
