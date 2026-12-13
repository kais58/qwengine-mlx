"""Single-request file edits. Score the entire generated file against the actual edit."""

import argparse
import hashlib
import random
import subprocess
from pathlib import Path

from suite import PROMPTS, Run, msg


SOURCE = "7fb00d9eee1000b95dbb3e7180fc0b872f63360d"


# The first group already used the singleton shortcut. The other four
# exercise mixed filtering and the unique-maximum case with temperature > 0.
FILTERS = {
    "nucleus": (0.95, 0, 0.0),
    "nucleus-k": (0.95, 20, 0.0),
    "combined": (0.95, 20, 0.05),
    "minimum-k": (1.0, 20, 0.05),
    "one": (1.0, 1, 0.0),
}


def source_cases(repo, extra=False):
    standard = [
        (
            "metal/qwengine_mlx/backend.py",
            "row_ids",
            "ngram_rows",
            "Rename the function row_ids to ngram_rows, including its call site.",
        ),
        (
            "metal/qwengine_mlx/chat.py",
            "32_768",
            "24_576",
            "Change just the numeric literal 32_768 to 24_576.",
        ),
        (
            "scripts/download_model.py",
            "min(8, os.cpu_count()",
            "min(6, os.cpu_count()",
            "Change only the ThreadPoolExecutor max_workers cap from 8 to 6.",
        ),
    ]
    additional = [
        (
            "metal/qwengine_mlx/cli.py",
            "default=512",
            "default=640",
            "Raise just the --max-new default from 512 to 640.",
        ),
        (
            "benchmarks/metal/summarize.py",
            "tps(",
            "decode_rate(",
            "Rename the tps function and all its call sites to decode_rate.",
        ),
        (
            "benchmarks/metal/suite.py",
            "ledger(",
            "build_ledger(",
            "Rename the ledger method to build_ledger and update all calls to that method.",
        ),
    ]
    for path, old, new, task in additional if extra else standard:
        original = subprocess.check_output(
            ["git", "-C", repo, "show", f"{SOURCE}:{path}"], text=True
        ).rstrip("\n")
        assert old in original
        messages, expected = edit_prompt(task, original, original.replace(old, new))
        yield Path(path).stem, messages, expected


def revision_cases(repo):
    """Independent alternatives to the same file, with the instruction last."""
    for path, changes in [
        (
            "metal/qwengine_mlx/backend.py",
            [
                ("DEFAULT_CONTEXT = 131072", "DEFAULT_CONTEXT = 65536"),
                ("maxsize=2", "maxsize=6"),
                ("min(256, width)", "min(128, width)"),
                ("MetalGatedResidual", "MetalResidualMixer"),
                ("stream_mix", "mix_streams"),
                ("MetalNGramEmbedding", "MetalTokenTables"),
            ],
        ),
        (
            "scripts/download_model.py",
            [
                ("SPACE_MARGIN = 1 << 30", "SPACE_MARGIN = 2 << 30"),
                ("target_directory", "resolve_target"),
                ("previous_directory", "backup_directory"),
                ("SPACE_MARGIN", "DISK_HEADROOM"),
                ("set_aside", "move_aside"),
                ("min(8, os.cpu_count()", "min(4, os.cpu_count()"),
            ],
        ),
    ]:
        original = subprocess.check_output(
            ["git", "-C", repo, "show", f"{SOURCE}:{path}"], text=True
        ).rstrip("\n")
        prefix = (
            "Edit this Python file. Preserve every other character. Return the complete "
            "updated file as a single fenced Python code block. Do not omit any lines. "
            f"No explanation.\n\n```python\n{original}\n```\n\n"
        )
        for i, (old, new) in enumerate(changes):
            assert old in original
            messages = msg(
                prefix + f"Replace every occurrence of `{old}` with `{new}`."
            )
            expected = f"```python\n{original.replace(old, new)}\n```"
            yield f"{Path(path).stem}/{i}", messages, expected


def edit_case(size, seed, detail):
    rng = random.Random(seed)
    kinds = [
        "oak",
        "ash",
        "elm",
        "cedar",
        "spruce",
        "willow",
        "maple",
        "beech",
        "hazel",
        "alder",
    ]
    rows = [
        "from dataclasses import dataclass",
        "",
        "",
        "@dataclass(frozen=True)",
        "class Plot:",
        "    name: str",
        "    height_cm: int",
        "    age: int",
        "",
        "",
        "PLOTS = {",
    ]
    for i in range(size):
        rows.append(
            f'    "R{i:04d}": Plot("{rng.choice(kinds)}", {rng.randint(30, 2400)}, {rng.randint(2, 91)}),'
        )
    rows.extend(
        ["}", "", "", "def get_plot(key: str) -> Plot:", "    return PLOTS[key]"]
    )
    original = "\n".join(rows)
    if detail == "rename":
        task = "Rename the constant PLOTS to SURVEY in the declaration and in get_plot."
        expected = original.replace("PLOTS", "SURVEY")
    elif detail == "update":
        key = f"R{size // 2:04d}"
        task = f'Change just the value for "{key}" to Plot("pine", 405, 17).'
        expected = "\n".join(
            f'    "{key}": Plot("pine", 405, 17),' if f'"{key}"' in r else r
            for r in rows
        )
    else:
        raise ValueError(detail)
    return edit_prompt(task, original, expected)


def edit_prompt(task, original, expected):
    prompt = f"{task} Preserve every other character. Return the complete updated Python file as a single fenced Python code block. Do not omit any lines. No explanation.\n\n```python\n{original}\n```"
    return msg(prompt), f"```python\n{expected}\n```"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Edits(Run):
    expected = None

    def save(self, row):
        if self.expected is not None:
            row.update(
                correct=row["text"].strip() == self.expected,
                expected_sha256=digest(self.expected),
                actual_sha256=digest(row["text"].strip()),
            )
        super().save(row)
        if len(row.get("events", ())) < 2 or row.get("error"):
            raise RuntimeError(f"Failed request {row['case']}")
        n = row["usage"]["completion_tokens"]
        print(
            row["case"],
            row["usage"]["prompt_tokens"],
            n,
            row.get("correct"),
            row["finish"],
            "tps",
            round((n - 1) / (row["end"] - row["events"][0]), 2),
            "ttft",
            round(row["events"][0] - row["start"], 3),
            "total",
            round(row["end"] - row["start"], 3),
            flush=True,
        )

    def edits(self, sizes, repeats, details, *, seed=93):
        self.expected = None
        self.chat("warmup", msg("List integers one through twenty."), 24)
        for repeat in range(seed - 93, seed - 93 + repeats):
            for size in sizes:
                for detail in details:
                    messages, self.expected = edit_case(
                        size, seed=93 + repeat, detail=detail
                    )
                    self.chat(
                        f"edits/{detail}/{size}/{repeat}",
                        messages,
                        limit=32 * size + 256,
                    )
        self.expected = None

    def source_edits(self, repo, extra=False, repeats=1):
        self.expected = None
        self.chat("warmup", msg("List integers one through twenty."), 24)
        for case, messages, self.expected in source_cases(repo, extra):
            for i in range(repeats):
                suffix = f"/repeat{i}" if i else ""
                self.chat(
                    f"source/{case}{suffix}", messages, limit=8192 if extra else 4096
                )
        self.expected = None

    def revisions(self, repo):
        self.expected = None
        self.chat("warmup", msg("List integers one through twenty."), 24)
        for name, messages, self.expected in revision_cases(repo):
            self.chat(f"revision/{name}", messages, limit=4096)
        self.expected = None

    def sampled_copies(self):
        """Four independent edits at a common non-greedy setting."""
        for detail in ("rename", "update"):
            for seed in (126, 127):
                messages, self.expected = edit_case(128, seed, detail)
                self.chat(
                    f"sampling/{detail}/128/{seed}",
                    messages,
                    limit=4352,
                    temperature=0.7,
                    top_p=0.95,
                )
        self.expected = None

    def filtered_copies(self):
        """Compare filters with the same four files. Disable the server cache."""
        self.chat("warmup", msg("List integers one through twenty."), 24)
        for i, (detail, seed) in enumerate(
            (("rename", 126), ("update", 126), ("rename", 127), ("update", 127))
        ):
            messages, self.expected = edit_case(128, seed, detail)
            order = list(FILTERS)
            if i % 2:
                order.reverse()
            for name in order:
                top_p, top_k, min_p = FILTERS[name]
                self.chat(
                    f"filters/{name}/{detail}/{seed}",
                    messages,
                    limit=4352,
                    temperature=0.7,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    match_greedy=False,
                )
        self.expected = None

    def sampling(self):
        """Smoke-test target sampling. The same settings can yield different text."""
        self.expected = None
        self.chat("warmup", msg("List the days of the week."), 24)
        for temp, top_p in [(0.2, 1.0), (0.7, 0.95)]:
            for kind in ("code", "prose", "json"):
                self.chat(
                    f"sampling/{kind}/{temp}",
                    msg(PROMPTS[kind]),
                    256,
                    temperature=temp,
                    top_p=top_p,
                )
            messages, self.expected = edit_case(64, 97, "rename")
            self.chat(
                f"sampling/edits/{temp}", messages, 2048, temperature=temp, top_p=top_p
            )
            self.expected = None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="qwen4")
    p.add_argument(
        "--reply-model", help="expected model ID when a proxy remaps the request"
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--sizes", nargs="+", type=int, default=[64, 192])
    p.add_argument("--seed", type=int, default=93, help="first generated-file seed")
    p.add_argument(
        "--details",
        nargs="+",
        choices=["rename", "update"],
        default=["rename", "update"],
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="new seeds on generated files, same prompt on repository files",
    )
    p.add_argument(
        "--extra", action="store_true", help="use the second set of source edits"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--sampling", action="store_true", help="sample at two temperatures"
    )
    group.add_argument(
        "--sampled-copies", action="store_true", help="run four cold top-p file edits"
    )
    group.add_argument(
        "--filtered-copies", action="store_true", help="compare five sampling filters"
    )
    group.add_argument(
        "--revisions", type=Path, help="Git clone for alternative edits to shared files"
    )
    group.add_argument(
        "--source",
        type=Path,
        help="run edits on three files from this Git clone instead",
    )
    args = p.parse_args()
    run = Edits(args)
    if args.sampling:
        run.sampling()
    elif args.sampled_copies:
        run.sampled_copies()
    elif args.filtered_copies:
        run.filtered_copies()
    elif args.revisions:
        run.revisions(args.revisions)
    elif args.source:
        run.source_edits(args.source, args.extra, args.repeats)
    else:
        run.edits(args.sizes, args.repeats, args.details, seed=args.seed)
