"""Measure a cached reply arriving during an unrelated long prompt read."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
import time

from suite import PROMPTS, Run, msg
from summarize import cached, ttft

QUESTION = (
    "Give the three signed passwords in ALPHA, BRAVO, CHARLIE order. No explanation."
)


def continuation(tokenizer, messages, tail):
    if not tail:
        return messages

    def render(values):
        return tokenizer.apply_chat_template(
            values,
            add_generation_prompt=True,
            enable_thinking=None,
            reasoning_effort="off",
        )

    def follow(n):
        return [
            *messages,
            {"role": "assistant", "content": "Received."},
            *msg("Ignore this padding." + " pad" * n + "\n" + QUESTION),
        ]

    prompt = render(messages)
    query = render(follow(0))
    common = next(
        (i for i, (a, b) in enumerate(zip(prompt, query)) if a != b),
        min(len(prompt), len(query)),
    )
    # The checkpoint omits one token at the shared boundary. Decode also
    # owns the last prompt token, so those two adjustments cancel here.
    pad = tail - (len(query) - common)
    if pad < 0:
        raise ValueError("tail is too short")
    result = follow(pad)
    if len(render(result)) - common != tail:
        raise ValueError("unexpected prompt template or tokenizer")
    return result


def run(client, *, length=16384, with_stream=False, two_steps=False):
    tails = (192, 0, 192) if with_stream else (513, 0, 513)
    if two_steps:
        if not with_stream:
            raise ValueError("two steps require an active decoder")
        tails = (512, 257, 384)
    for trial, tail in enumerate(tails):
        prefix = f"turn/{trial}"
        history, keys = client.ledger(4096, 4801 + trial, question=QUESTION)
        warm = continuation(client.tokenizer, history, tail)
        scan, other = client.ledger(length, 5801 + trial, question=QUESTION)
        seed = client.chat(prefix + "/seed", history, 64, expected=keys)
        barrier = Barrier(2)
        with ThreadPoolExecutor(3) as pool:
            if with_stream:
                ready = Event()
                active = pool.submit(
                    client.chat,
                    prefix + "/live",
                    msg(f"Trial {7801 + trial}. " + PROMPTS["code"]),
                    192,
                    first_event=ready,
                )
                if not ready.wait(30):
                    raise ValueError("no output from active decoder")
            first = pool.submit(
                client.chat, prefix + "/scan", scan, 64, barrier=barrier, expected=other
            )
            barrier.wait(30)
            time.sleep(1)
            small = client.chat(prefix + "/reply", warm, 64, expected=keys)
            large = first.result()
            if with_stream:
                live = active.result()
                overlapped = (
                    live["events"][0] <= large["start"] < small["start"] < live["end"]
                )
                if (
                    not live.get("stream_checked")
                    or live.get("finish") != "length"
                    or not overlapped
                ):
                    raise ValueError("missing active stream")
        for r in (seed, small, large):
            if (
                r.get("status") != 200
                or not r.get("stream_checked")
                or r["hits"] != [True] * 3
            ):
                raise ValueError(f"failed {r['case']}")
        if not large["start"] < small["start"] < large["events"][0]:
            raise ValueError("reply did not arrive during the scan")
        remaining = small["usage"]["prompt_tokens"] - 1 - cached(small)
        if remaining != tail or cached(large) or cached(seed):
            raise ValueError(
                f"unexpected cache hit, remaining={remaining}, wanted {tail}"
            )
        print(
            prefix,
            cached(small),
            "cached,",
            remaining,
            "unread, time to first event in seconds",
            round(ttft(small), 3),
            "for the reply and",
            round(ttft(large), 3),
            "for the scan",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--with-stream",
        action="store_true",
        help="Use three clients and 192-token tails",
    )
    parser.add_argument(
        "--two-steps",
        action="store_true",
        help="Use three clients with 512, 257 and 384 unread tokens",
    )
    args = parser.parse_args()
    run(
        Run(args),
        with_stream=args.with_stream or args.two_steps,
        two_steps=args.two_steps,
    )
