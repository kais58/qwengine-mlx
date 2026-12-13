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


def file_pairs(repo):
    """Two independent instructions after each file, without a learning pass."""
    for path, old, first, second in (
        ("benchmarks/metal/summarize.py", "tps(", "decode_rate(", "output_rate("),
        ("benchmarks/metal/suite.py", "ledger(", "build_ledger(", "make_ledger("),
        (
            "src/kernels/gdn/recurrent.cuh",
            "kOutputScale",
            "kResultScale",
            "kValueScale",
        ),
    ):
        language = "cpp" if path.endswith(".cuh") else "python"
        original = subprocess.check_output(
            ["git", "-C", repo, "show", f"{SOURCE}:{path}"], text=True
        ).rstrip("\n")
        prefix = (
            "Apply the instruction after the file. Preserve every other character. "
            f"Return the entire file as a single fenced {language} code block. "
            f"No explanation or omissions.\n\n```{language}\n{original}\n```\n\n"
        )
        for number, name in enumerate((first, second)):
            if old not in original or name in original:
                raise ValueError(f"Bad source for rename in {path}")
            yield (
                f"pairs/{Path(path).stem}/{number}",
                msg(prefix + f"Replace every occurrence of `{old}` with `{name}`."),
                18432 if language == "cpp" else 8192,
                f"```{language}\n" + original.replace(old, name) + "\n```",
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


def run(client, repo, *, pairs=False, **options):
    client.expected = None
    client.chat("warmup", msg("List the integers between one and twenty."), 24)
    for group in (file_pairs(repo),) if pairs else (sources(repo), ledgers(client)):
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
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument(
        "--pairs", action="store_true", help="Two independent edits after each file"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fast", action="store_true", help="Use the fast override on a matching server"
    )
    args = parser.parse_args()
    if not args.pairs and not args.tokenizer:
        parser.error("ledger tests require --tokenizer")
    run(
        Edits(args),
        args.repo,
        pairs=args.pairs,
        **({"match_greedy": False} if args.fast else {}),
    )
