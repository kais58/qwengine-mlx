"""Check large source rewrites and small edits after long document histories."""

import argparse
from pathlib import Path
import subprocess

from edit_suite import Edits, SOURCE, edit_case
from suite import msg

LENGTHS = (33792, 120832)


def sources(repo):
    for path, old, new in (
        ("src/kernels/gdn/recurrent.cuh", "kOutputScale", "kResultScale"),
        (
            "tests/test_ple_and_kernels.cu",
            "test_ngram_hashing",
            "test_ple_ngram_hashing",
        ),
    ):
        text = subprocess.check_output(
            ["git", "-C", repo, "show", f"{SOURCE}:{path}"], text=True
        ).rstrip("\n")
        if old not in text or new in text:
            raise ValueError(f"Bad source for rename in {path}")
        prompt = (
            f"Replace every occurrence of `{old}` with `{new}`. Preserve every other character. "
            "Return the complete updated file as a single fenced cpp code block. "
            f"Do not omit any lines. No explanation.\n\n```cpp\n{text}\n```"
        )
        yield (
            "bigfiles/" + Path(path).stem,
            msg(prompt),
            18432,
            "```cpp\n" + text.replace(old, new) + "\n```",
        )


def ledger_edit(length):
    return edit_case(128, 173 + length, "rename" if length < 100000 else "update")


def ledgers(client):
    for length in LENGTHS:
        messages, _ = client.ledger(
            length,
            5721 + length,
            question="Acknowledge receipt of the shipping ledger.",
        )
        prompt, expected = ledger_edit(length)
        question = messages + [{"role": "assistant", "content": "Received."}] + prompt
        for mode in ("cold", "warm"):
            yield f"longedits/{length}/{mode}", question, 4352, expected


def run(client, repo, **options):
    client.expected = None
    client.chat("warmup", msg("List the integers between one and twenty."), 24)
    for group in (sources(repo), ledgers(client)):
        for name, messages, limit, expected in group:
            client.expected = expected
            client.chat(name, messages, limit, **options)
    client.expected = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fast", action="store_true", help="Use the fast override on a matching server"
    )
    args = parser.parse_args()
    run(Edits(args), args.repo, **({"match_greedy": False} if args.fast else {}))
