"""Run the archive workload from upstream c680a08 through the MLX endpoint.

Start a fresh worker with a cold cache for each trial. The client submits a
whole wave together, even on a server configured for one active decoder.
Store clock readings, counts and digests only.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from threading import Barrier

from suite import Run, msg

# Match bench_tp2.py at c680a08 including whitespace and random number order.
WIDTHS = (3, 1, 2, 3, 6, 3, 4, 2, 1, 3, 5, 4, 2, 3, 1, 4, 3, 4)
TASKS = {
    "code": (
        "Implement a Python job scheduler with bounded retries, dependency graphs, priorities, "
        "cancellation, persistence and tests. Include at least 200 lines of executable code."
    ),
    "json": (
        "Write a JSON array with 150 objects in sequence. Each has integer id, city, country, "
        "population and two local attractions. Start with id 1. Only output the JSON."
    ),
    "prose": (
        "Write a 2500 word field report on how a coastal city adapted to rising tides. Describe "
        "the engineering, politics, financial constraints and five individual residents in detail."
    ),
}


def driver_hash():
    result = sha256()
    for name in ("session_suite.py", "suite.py", "stream_checks.py"):
        result.update(Path(__file__).with_name(name).read_bytes())
    return result.hexdigest()


def digest(text):
    return sha256(text.encode()).hexdigest()


def archive(index):
    rng = random.Random(3017 + index)
    lines = [f"Archive {index}. Here is the log of movements in a warehouse.\n"]
    for row in range(723):
        day = rng.choice(("Monday", "Friday", "Sunday"))
        lines.append(
            f"Log {row} on {day} at {rng.randrange(10, 24)} recorded "
            f"{rng.randrange(100, 999)} inventory items in sector {rng.choice('AXHT')} "
            f"with {rng.randrange(11, 99)} crates checked.\n"
        )
    return "".join(lines)


def sampling(temperature):
    """Match upstream chat_request, including the sampled waves' filters."""
    return dict(top_p=0.95, top_k=20, min_p=0.0) if temperature > 0 else {}


def prompts(trial):
    if type(trial) is not int or trial < 1:
        raise ValueError("expected a positive trial number")
    docs = [archive(100 * trial + i) for i in range(3)]
    cursor = 0
    for i, width in enumerate(WIDTHS):
        kind = tuple(TASKS)[i % 3]
        batch = []
        for j in range(width):
            filler = "Red green yellow blue. " * (8 * (cursor % 4))
            batch.append(
                docs[cursor % 3]
                + "\nAfter reviewing the archive, switch to a new task. "
                + f"Ignore the archive entirely. Task {i}-{j}. {filler}{TASKS[kind]}"
            )
            cursor += 1
        yield kind, float(i % 4 != 0), batch


class Session(Run):
    def save(self, row):
        # Only the calling thread persists the whole wave, in prompt order.
        pass

    def batch(self, texts, temperature, limit):
        release = []
        barrier = Barrier(
            len(texts), action=lambda: release.append(self.now()), timeout=30
        )

        def send(text):
            row = self.chat(
                "archive/request",
                msg(text),
                limit,
                effort="low",
                temperature=temperature,
                barrier=barrier,
                **sampling(temperature),
            )
            if row.get("status") != 200 or not row.get("stream_checked"):
                raise RuntimeError(
                    f"invalid archive stream, status {row.get('status')}"
                )

            def micros(t):
                return round((t - release[0]) * 1e6)

            u = row["usage"]
            return dict(
                input_sha256=digest(text),
                text_sha256=digest(row["text"]),
                reasoning_sha256=row["reasoning_sha256"],
                answer_chars=len(row["text"].strip()),
                reasoning_chars=row["reasoning_chars"],
                prompt=u["prompt_tokens"],
                cached=u["prompt_tokens_details"]["cached_tokens"],
                tokens=u["completion_tokens"],
                total=u["total_tokens"],
                finish=row["finish"],
                start_us=micros(row["start"]),
                events_us=[micros(t) for t in row["events"]],
                elapsed_us=micros(row["end"]),
                answer_us=micros(row["first_answer"])
                if "first_answer" in row
                else None,
            )

        with ThreadPoolExecutor(len(texts)) as pool:
            return list(pool.map(send, texts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=672)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trial < 1 or args.tokens < 16:
        parser.error("expected a positive trial number and at least 16 tokens")
    client = Session(args)
    fingerprint = driver_hash()
    with args.output.open("x") as out:
        for i, (kind, temp, batch) in enumerate(prompts(args.trial)):
            rows = client.batch(batch, temp, args.tokens)
            record = dict(
                model=args.model,
                trial=args.trial,
                wave=i,
                task=kind,
                effort="low",
                temperature=temp,
                filters=sampling(temp),
                limit=args.tokens,
                driver_sha256=fingerprint,
                requests=rows,
            )
            print(json.dumps(record, separators=(",", ":")), file=out, flush=True)
            print(
                "trial",
                args.trial,
                "wave",
                i,
                "tokens",
                [r["tokens"] for r in rows],
                "cached",
                [r["cached"] for r in rows],
                "seconds",
                round(max(r["elapsed_us"] for r in rows) / 1e6, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
