"""Record prefill submission times on a local, single-decoder MLX server.

Use with dispatch_suite.py on the same Mac. MLX submits work asynchronously.
Record both sides of each host call. A response finished before the last call
begins necessarily finished before that chunk could run on the GPU.
"""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic_ns
from unittest.mock import patch


def monitor(worker, output):
    start, chunk, finish = worker._start_prefill, worker._prefill_chunk, worker._finish

    def begin(generation):
        when = monotonic_ns()
        start(generation)
        ids = list(generation.request.tokens)
        generation._dispatch = dict(
            start=when,
            input_ids=sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest(),
            prompt=len(ids),
            cached=generation.num_cached,
            chunks=[],
        )

    def advance(generation, n):
        before = monotonic_ns()
        count = chunk(generation, n)
        generation._dispatch["chunks"].append(
            [generation.num_prefilled, before, monotonic_ns()]
        )
        return count

    def done(generation, **kwargs):
        record = getattr(generation, "_dispatch", None)
        if record is not None:
            print(json.dumps(record), file=output, flush=True)
        return finish(generation, **kwargs)

    worker._start_prefill, worker._prefill_chunk, worker._finish = begin, advance, done


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    from qwengine_mlx import server
    from qwengine_mlx.chat import QwenEngine

    launch = QwenEngine.start

    async def monitored(engine):
        await launch(engine)
        cfg = engine.config
        if (
            cfg.decode_concurrency != 1
            or cfg.prefill_step_size != 1024
            or cfg.prompt_cache_size != 32
            or cfg.prompt_cache_bytes != 16384 * 1024**2
        ):
            raise ValueError("expected the 32-entry, 16 GiB serial Studio profile")
        monitor(engine._worker, output)

    with (
        Path(sys.argv[1]).open("x") as output,
        patch.object(sys, "argv", [sys.argv[0], *sys.argv[2:]]),
        patch.object(QwenEngine, "start", monitored),
    ):
        server.main()


if __name__ == "__main__":
    main()
