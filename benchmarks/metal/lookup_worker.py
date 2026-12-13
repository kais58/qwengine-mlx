"""Count decode work for the isolated file tests on an MLX worker.

Supply an unused JSONL path, then normal server arguments. Only one
active decoder is supported. Records contain counts, never prompt text.
"""

from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch


def monitor(queue, output, stack):
    add, decode, drop = queue.add, queue.decode, queue.drop
    work = None

    def admit(generation, **kwargs):
        nonlocal work
        if work is not None:
            raise RuntimeError("overlapping requests in the file benchmark")
        work = dict(
            requests=1,
            prompt=len(generation.request.tokens),
            computed=generation.num_computed + 1,
            cached=generation.num_cached,
            steps=0,
            draft_rounds=0,
            draft_proposed=0,
            draft_accepted=0,
            lookup_rounds=0,
            lookup_proposed=0,
            lookup_accepted=0,
        )
        return add(generation, **kwargs)

    def step():
        for i, item in enumerate(decode()):
            if i == 0 and item[0].num_generated:
                work["steps"] += 1
            yield item

    def finish(generation):
        nonlocal work
        work["committed"] = generation.num_generated - 1
        print(json.dumps(work), file=output, flush=True)
        work = None
        return drop(generation)

    if hasattr(queue, "lookup_width"):
        # Also support the original worker, which predates speculation.
        from qwengine_mlx.speculative import VerifiedRow

        block = VerifiedRow._block

        def record(row, i, room, lookup):
            result = block(row, i, room, lookup)
            source = "lookup" if lookup else "draft"
            work[source + "_rounds"] += 1
            work[source + "_proposed"] += row.verify.width - 1
            work[source + "_accepted"] += len(result) - 1
            return result

        stack.enter_context(patch.object(VerifiedRow, "_block", record))
    queue.add, queue.decode, queue.drop = admit, step, finish


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return

    from qwengine_mlx import server
    from qwengine_mlx.chat import QwenEngine

    start = QwenEngine.start

    async def monitored(engine):
        await start(engine)
        if engine.config.decode_concurrency != 1:
            raise ValueError("use a single active decoder")
        monitor(engine._worker._decoding, output, stack)

    with (
        ExitStack() as stack,
        Path(sys.argv[1]).open("x") as output,
        patch.object(sys, "argv", [sys.argv[0], *sys.argv[2:]]),
        patch.object(QwenEngine, "start", monitored),
    ):
        server.main()


if __name__ == "__main__":
    main()
