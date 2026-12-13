"""Record how many proposals each source supplies on a one-decoder worker.

Use a new JSONL destination as the first argument followed by ordinary
server options. Run this separately from the throughput measurements.
The log contains only positions, widths and accepted lengths.
"""

import json
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return

    from qwengine_mlx import server
    from qwengine_mlx.history import Repetitions
    from qwengine_mlx.speculative import VerifiedRow

    propose = Repetitions.propose
    block = VerifiedRow._block
    advance = VerifiedRow.advance

    def suggest(self, tokens, room):
        prediction = propose(self, tokens, room)
        self._last_prediction = prediction
        return prediction

    def verify(self, i, room, lookup):
        result = block(self, i, room, lookup)
        width = self.verify.width
        if lookup:
            previous = getattr(self.repetitions, "_last_prediction", None)
            source = "period" if lookup is previous else "prompt"
            if width != len(lookup) + 1:
                raise ValueError("lookup proposal width changed")
        else:
            source = "extended" if width > self.draft_width else "draft"
        self._measured = source, width
        return result

    def record(self):
        start = len(self.tokens) - self.start
        self._measured = "single", 1
        kept = advance(self)
        source, width = self._measured
        if not 1 <= len(kept) <= width <= self.generation.max_tokens - start:
            raise ValueError("invalid retained length")
        record = dict(start=start, source=source, width=width, kept=len(kept))
        print(json.dumps(record), file=f, flush=True)
        return kept

    with (
        Path(sys.argv[1]).open("x") as f,
        patch.object(sys, "argv", [sys.argv[0], *sys.argv[2:]]),
        patch.object(Repetitions, "propose", suggest),
        patch.object(VerifiedRow, "_block", verify),
        patch.object(VerifiedRow, "advance", record),
    ):
        server.main()


if __name__ == "__main__":
    main()
