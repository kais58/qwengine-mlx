"""Generate new, repetitive text from a short description with one example.

Use a fresh worker and disable the prompt cache. Each output has a known
answer. Score the full text, including the last line and closing fence.
The server receives only the instruction, never the reconstructed answer.
"""

import argparse
from pathlib import Path

from edit_suite import Edits, digest
from suite import msg

LIMIT = 6144


def problem(kind, start, end, *, exception=None):
    if kind == "options":
        language = "html"
        task = (
            "Write the option elements for a warehouse bay selector, one per line. "
            "Include only the options, without indentation. Use the bay number for "
            "the value and show it with three digits in the label."
        )

        def line(i):
            extra = " selected" if i == exception else ""
            return f'<option value="{i}"{extra}>Bay {i:03d}</option>'

        if exception:
            task += f" Add the selected attribute just before the closing angle bracket of the opening tag on bay {exception} only."
    elif kind == "constants":
        language = "python"
        task = (
            "Write Python integer constants for every meeting room. Use one assignment "
            "per line with no type annotations. Pad the suffix to three digits and "
            "use an ordinary decimal integer as the value."
        )

        def line(i):
            return f"ROOM_{i:03d} = {i}"

    elif kind == "seats":
        language = "sql"
        task = (
            "Generate one SQL INSERT statement per line to create all the seats "
            "for a theatre. The numeric primary key and the seat number must agree. "
            "Use a three-digit number in the seat label."
        )

        def line(i):
            return f"INSERT INTO seats (id, label) VALUES ({i}, 'Seat {i:03d}');"

    elif kind == "inventory":
        language = "csv"
        task = (
            "Create a CSV inventory of numbered exhibits, one per line without a header. "
            "Use a four-digit tag number, a three-digit shelf number matching the tag, "
            "and the word ready in the final field."
        )

        def line(i):
            state = "reserved" if i == exception else "ready"
            return f"EX-{i:04d},shelf_{i:03d},{state}"

        if exception:
            task += f" For exhibit {exception} only, replace ready with reserved."
    else:
        raise ValueError("unknown problem")
    instruction = (
        f"{task} Start at {start} and end at {end} inclusive, increasing by one each "
        f"line. The first line must be exactly `{line(start)}`. Follow that format "
        f"throughout. Print every line in a single fenced {language} code block. "
        "No blank lines, comments, ellipses or explanations."
    )
    body = "\n".join(line(i) for i in range(start, end + 1))
    return instruction, f"```{language}\n{body}\n```"


def problems():
    sizes = {"options": 224, "constants": 384, "seats": 176, "inventory": 240}
    for start in (1, 401):
        for kind, count in sizes.items():
            yield f"series/{kind}/{start}", *problem(kind, start, start + count - 1)
    # Exceptions deliberately interrupt otherwise regular spans.
    for kind in ("options", "inventory"):
        yield f"exceptions/{kind}/101", *problem(kind, 101, 300, exception=173)


class Series(Edits):
    prompt_hash = None

    def save(self, row):
        if self.prompt_hash:
            row["input_sha256"] = self.prompt_hash
            if self.args.fast:
                row["match_greedy"] = False
        super().save(row)

    def run(self):
        self.chat("warmup", msg("List the days of the week."), 24)
        options = {"match_greedy": False} if self.args.fast else {}
        cases = list(problems())
        if self.args.reverse:
            cases.reverse()
        for key, prompt, self.expected in cases:
            self.prompt_hash = digest(prompt)
            self.chat(key, msg(prompt), LIMIT, **options)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="qwen4")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--reverse", action="store_true")
    Series(p.parse_args()).run()


if __name__ == "__main__":
    main()
