"""Replay proposed file spans against independent edits without loading the model.

Only the first requested token is supplied up front. The target here is the
desired file, not the model's response. This test covers predictor behavior,
including rejected edits, and makes no claim about speed or model accuracy.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from edit_suite import edit_case, revision_cases, source_cases
from edit_variants import cases as changes, rename_pairs
from lookup_suite import cases
from suite import msg


def files(repo):
    for extra in (False, True):
        for _, messages, target in source_cases(repo, extra):
            yield "cold", messages, target
    for seed in range(93, 96):
        for size in (64, 192):
            for kind in ("rename", "update"):
                yield "cold", *edit_case(size, seed, kind)
    for trial in range(1, 9):
        for _, _, text, target in cases(trial):
            yield "upstream", msg(text), target
    for label, group in (
        ("followup", revision_cases),
        ("renames", rename_pairs),
        ("changes", changes),
    ):
        for _, messages, target in group(repo):
            yield label, messages, target


def replay(lookup, prompt, answer):
    """Correct a mismatch immediately and continue from that exact prefix."""
    tokens = prompt + answer[:1]
    counts = Counter(files=1, remaining=len(answer) - 1)
    i = 1
    while i < len(answer):
        # Leave enough budget to expose predictions past the end.
        guess = lookup.propose(tokens, len(answer) - i + 64)
        if not guess:
            counts["single"] += 1
            accepted = answer[i : i + 1]
        else:
            matched = 0
            for token, expected in zip(guess, answer[i:]):
                if token != expected:
                    break
                matched += 1
            counts["proposed"] += len(guess)
            counts["matched"] += matched
            counts["blocks"] += 1
            if matched < len(guess):
                if i + matched < len(answer):
                    counts["miss"] += 1
                else:
                    counts["overrun"] += len(guess) - matched
            accepted = answer[i : i + matched + 1]
            counts["bonus_or_correction"] += len(accepted) - matched
            lookup.observe(guess, accepted)
        tokens.extend(accepted)
        i += len(accepted)
    if (
        counts["remaining"]
        != counts["single"] + counts["matched"] + counts["bonus_or_correction"]
    ):
        raise ValueError("unaccounted positions")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer")
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from qwengine_mlx.speculative import Lookup

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    totals = {}
    for name, messages, target in files(args.repo):
        prompt = tokenizer.apply_chat_template(
            messages,
            enable_thinking=None,
            reasoning_effort="off",
            add_generation_prompt=True,
            return_dict=False,
        )
        answer = tokenizer.encode(target, add_special_tokens=False)
        for width in (128, 768):
            stats = replay(Lookup(prompt, width, tokenizer), prompt, answer)
            totals.setdefault((name, width), Counter()).update(stats)
    for (name, width), c in totals.items():
        print(json.dumps(dict(group=name, width=width, **c), sort_keys=True))


if __name__ == "__main__":
    main()
