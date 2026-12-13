"""Full source rewrites with instructions for more than a single substitution."""

import argparse
import ast
from pathlib import Path
import re
import subprocess

from edit_suite import Edits, SOURCE, edit_prompt


def transformations():
    yield (
        "reasoning",
        "remove-comment",
        (
            "Remove the two full-line comments containing 'the answer needs room' and 'Earlier turns'. Remove each complete line including its newline. Keep the other comments."
        ),
        [
            (
                "    # The close delimiter uses a token, and the answer needs room to start.\n",
                "",
            ),
            (
                "        # Inspect only generated tokens. Earlier turns may contain either delimiter.\n",
                "",
            ),
        ],
    )
    yield (
        "server",
        "defaults",
        (
            "Change the default port to 8081, the default prompt cache entries to 16, and the default prompt cache MiB to 8192. Leave every other default alone."
        ),
        [
            ("default=8080", "default=8081"),
            ("default=8,", "default=16,"),
            ("default=4096,", "default=8192,"),
        ],
    )
    yield (
        "mapped",
        "class",
        (
            'Rename the MappedTables class to PackedTables. Insert the exact indented line \'    LAYOUT = "affine"\' and a blank line immediately before the constructor. Replace the comparison against the string "affine" with a comparison against self.LAYOUT.'
        ),
        [
            ("class MappedTables:", 'class PackedTables:\n    LAYOUT = "affine"\n'),
            ('!= "affine"', "!= self.LAYOUT"),
        ],
    )
    yield (
        "cli",
        "validation",
        (
            "Give positive and nonnegative a return annotation of int. Change the first error text to 'must be positive' and the second to 'must be at least zero'. Do not annotate the parameters."
        ),
        [
            ("positive(value):", "positive(value) -> int:"),
            ("nonnegative(value):", "nonnegative(value) -> int:"),
            ("expected a positive integer", "must be positive"),
            ("expected a nonnegative integer", "must be at least zero"),
        ],
    )
    yield (
        "backend",
        "cache",
        (
            "After the DEFAULT_CONTEXT definition, add the exact line 'KERNEL_CACHE_SIZE = 4'. Replace the hard-coded value in @lru_cache(maxsize=2) with KERNEL_CACHE_SIZE. Rename _kernel to _metal_kernel everywhere, including the definition and all calls."
        ),
        [
            (
                "DEFAULT_CONTEXT = 131072",
                "DEFAULT_CONTEXT = 131072\nKERNEL_CACHE_SIZE = 4",
            ),
            ("maxsize=2", "maxsize=KERNEL_CACHE_SIZE"),
            (" _kernel(", " _metal_kernel("),
        ],
    )
    yield (
        "chat",
        "fields",
        (
            "In both the GenerationParams and ChatRequest classes rename the field thinking_budget to reasoning_budget. Update every reference to that field in this file. Also rename _budget_tokenizer to _reasoning_tokenizer everywhere."
        ),
        [
            ("thinking_budget", "reasoning_budget"),
            ("_budget_tokenizer", "_reasoning_tokenizer"),
        ],
    )
    yield (
        "reasoning",
        "inline",
        (
            "Insert the following two lines immediately before the line that tests whether requested is None. Use the same indentation as that test for the if statement and four extra spaces for the return.\n    if max_tokens < 3:\n        return 0"
        ),
        [
            (
                "    if requested is None:",
                "    if max_tokens < 3:\n        return 0\n    if requested is None:",
            )
        ],
    )
    positive = 'def positive(value):\n    n = int(value)\n    if n < 1:\n        raise argparse.ArgumentTypeError("expected a positive integer")\n    return n\n\n\n'
    nonnegative = 'def nonnegative(value):\n    n = int(value)\n    if n < 0:\n        raise argparse.ArgumentTypeError("expected a nonnegative integer")\n    return n\n\n\n'
    yield (
        "cli",
        "move",
        (
            "Move the complete nonnegative function above the positive function. Keep two blank lines between top-level definitions. Leave the body of each function unchanged."
        ),
        [(positive + nonnegative, nonnegative + positive)],
    )


def cases(repo):
    for name, task, instruction, edits in transformations():
        path = f"metal/qwengine_mlx/{name}.py"
        original = subprocess.check_output(
            ["git", "-C", repo, "show", f"{SOURCE}:{path}"], text=True
        ).rstrip("\n")
        updated = original
        for initial, replacement in edits:
            if initial not in updated:
                raise ValueError(f"Missing {initial!r} in {name} for {task}")
            updated = updated.replace(initial, replacement)
        if updated == original:
            raise ValueError(f"No changes to {name} for {task}")
        ast.parse(updated)
        yield "changes/" + task, *edit_prompt(instruction, original, updated)


def rename_pairs(repo):
    """Use six files and identifiers absent from the initial change suite."""
    for path, a, b, c, d in [
        (
            "qwengine_mlx/prefix_cache",
            "checkpoint",
            "last_hit",
            "matched",
            "match_length",
        ),
        (
            "tests/test_decode_buffers",
            "limits",
            "read_limits",
            "decoding",
            "decode_queue",
        ),
        ("tests/test_kernels", "mults", "multipliers", "histories", "input_histories"),
        ("tests/test_mapped", "weight_map", "parameter_map", "tables", "all_tables"),
        ("tests/test_prefix_cache", "reference", "baseline_trie", "expected", "wanted"),
        (
            "tests/test_reasoning",
            "forced",
            "forced_scores",
            "ordinary",
            "normal_scores",
        ),
    ]:
        original = subprocess.check_output(
            ["git", "-C", repo, "show", f"{SOURCE}:metal/{path}.py"], text=True
        ).rstrip("\n")
        instruction = (
            f"Rename {a} to {b}. Also change {c} to {d}. "
            "Use these changes on every occurrence of the two whole identifiers."
        )
        updated = original
        for name, replacement in [(a, b), (c, d)]:
            updated, changed = re.subn(r"\b" + name + r"\b", replacement, updated)
            if changed < 2:
                raise ValueError(f"Expected multiple uses of {name} in {path}")
        ast.parse(updated)
        yield (
            "renames/" + path.split("/")[-1],
            *edit_prompt(instruction, original, updated),
        )


def run(client, repo, *, extra=False, **options):
    from suite import msg

    client.expected = None
    client.chat("warmup", msg("List the integers from one to twenty."), 24)
    for group in (cases, rename_pairs) if extra else (cases,):
        for case, messages, expected in group(repo):
            client.expected = expected
            client.chat(case, messages, 4096, **options)
    client.expected = None


class OverrideCheck(Edits):
    """Run fast edits followed by unmodified open-ended requests on one server."""

    def chat(self, case, *args, **kwargs):
        if case == "warmup" or case.startswith(("source/", "edits/")):
            kwargs["match_greedy"] = False
        return super().chat(case, *args, **kwargs)

    def exercise(self, repo):
        for extra in (False, True):
            self.source_edits(repo, extra=extra)
        self.edits([64, 192], 3, ["rename", "update"])
        self.decode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--extra",
        action="store_true",
        help="Include six pairs of whole-word renames on other files",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--override-check",
        action="store_true",
        help="Run the 18 original cold edits in fast mode followed by 18 default prompts",
    )
    modes.add_argument(
        "--fast", action="store_true", help="Override a matching default for edits only"
    )
    args = parser.parse_args()
    if args.override_check:
        if args.extra:
            parser.error("--extra is for the multi-part suite")
        OverrideCheck(args).exercise(args.repo)
    else:
        run(
            Edits(args),
            args.repo,
            extra=args.extra,
            **({"match_greedy": False} if args.fast else {}),
        )
