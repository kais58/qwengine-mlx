"""Audit fixed-length greedy answers and target work on an isolated MLX worker.

The assignments, numbering and accounting test come from check_spec.py
in totally-tim/qwengine-dual-sparks at ab5085e (Apache-2.0). The MLX worker
has no TP2 metrics endpoint. Count admissions, steps and verified rows at
the worker instead. This is a correctness test, separate from timed HTTP.
"""

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

TOKENS = 512
TASKS = (
    "Implement a Rust library for iterating over a sparse spreadsheet, supporting a lazily "
    "computed arithmetic expression graph and cycle detection. Include at least 180 lines of "
    "complete source and tests.",
    "Invent a botanic garden dataset as a valid JSON array of 150 objects in accession order. "
    "Include accession number, common name, Latin name, native habitat, and two care notes. Start "
    "at accession 604 and return just the array.",
    "Write an illustrated field guide of 3,000 words explaining how a printmaker recognizes paper "
    "fibers, inks, binding damage and the traces left by a previous owner. Use concrete "
    "observations and describe each imagined illustration in detail.",
    "Produce a JSON array with 150 entries describing individual switches in a miniature railway "
    "model. Each needs an incrementing integer starting at 75, a route label, two adjacent "
    "stations, a boolean for manual control, and a reason for inclusion. Return JSON only.",
    "Schreibe einen Essay mit 3.000 Wörtern über die Entwicklung der Stadtbibliotheken im "
    "Ruhrgebiet. Verknüpfe die Lebensläufe von vier fiktiven Personen mit der Geschichte ihrer "
    "Bibliotheken.",
    "Write a complete Go command line program to reconcile package manifests, detect duplicate "
    "names, and output a stable diff. Include a table-driven test suite and several examples. "
    "Provide at least 200 lines of code.",
    "Write a story in 3,500 words about a retired cartographer and a ceramicist who exchange jobs "
    "for a winter. Include detailed scenes of each craft and believable dialogue about the trade.",
    "Create a minimal, well-tested SQLite-backed bookmark manager in Python. Implement import and "
    "export, nested tag filtering and rollback on invalid URLs. Write all source files and tests, "
    "at least 175 lines of code.",
    "Generate a valid JSON array covering 160 instrument rentals for a fictional music school, "
    "ordered by an integer rental_id beginning with 934. For each provide the instrument, "
    "student, integer weeks, weekly price, and a short inspection note. Only print JSON.",
    "川沿いの古い駅を地域の図書館に改修する計画について、日本語で六千字の報告書を書いてください。"
    "保存する建具、採光、雨の日の動線、子どもの読書室の設計を具体的に説明してください。",
    "বাংলায় তিন হাজার শব্দের একটি ভ্রমণকাহিনি লেখো। বর্ষার শুরুতে নদীপথে ঢাকা থেকে "
    "বরিশাল যাওয়ার সময় নৌকার মাঝি, একজন শিক্ষক ও একজন ফেরিওয়ালার চোখে দেখা "
    "দৃশ্য আর তাঁদের কথোপকথন তুলে ধরো।",
    "اكتب بالعربية مقالا من ثلاثة آلاف كلمة عن تاريخ صناعة الورق في المدن المطلة "
    "على البحر المتوسط. تتبع مراحل صنع الورق يدويا وقدم أمثلة على الأدوات التي "
    "استخدمها الحرفيون وعلى طرق حفظ المخطوطات.",
)


def prompts(trial, *, legacy=False):
    if type(trial) is not int or trial < 1:
        raise ValueError("expected a positive trial")
    # The upstream trial ID includes the size of the prompt set.
    tasks = TASKS[:9] if legacy else TASKS
    return [
        f"Assignment {trial * len(tasks) + i}. {task}" for i, task in enumerate(tasks)
    ]


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def new_counts():
    return dict(
        requests=0,
        computed_prompt=0,
        steps=0,
        draft_rows=0,
        draft_accepted=0,
        lookup_rows=0,
        lookup_accepted=0,
    )


def validate(rows, trial, *, speculative, legacy=False):
    expected = prompts(trial, legacy=legacy)
    if len(rows) != len(expected):
        raise ValueError("missing or extra output")
    for i, (prompt, row) in enumerate(zip(expected, rows, strict=True)):
        work = row["work"]
        if not (
            work.keys() == new_counts().keys()
            and all(type(n) is int and n >= 0 for n in work.values())
            and all(type(row[k]) is int for k in ("cached", "prompt", "tokens"))
            and row["prompt_sha256"] == digest(prompt)
            and row["answer_sha256"] == digest(row["text"])
            and row["text"]
            and row["trial"] == trial
            and row["cached"] == row["thinking"] == 0
            and row["tokens"] == TOKENS
            and row["finish"] == "length"
            and 0 < row["first_s"] < row["elapsed_s"] < math.inf
            and work["requests"] == 1
            and work["computed_prompt"] == row["prompt"] > 0
        ):
            raise ValueError(
                f"invalid request, cache reuse or wrong prompt at task {i}"
            )
        accepted = 0
        for source in ("draft", "lookup"):
            count, hits = work[source + "_rows"], work[source + "_accepted"]
            if hits > count or (count and not speculative):
                raise ValueError(f"invalid {source} accounting at task {i}")
            accepted += hits
        # The final input token in the prompt produces the first output.
        if not (work["steps"] and work["steps"] + accepted == TOKENS - 1):
            raise ValueError(f"unaccounted steps at task {i}")
        if speculative and not work["draft_rows"]:
            raise ValueError(f"no neural proposals at task {i}")


def compare(reference, rows, trial, *, legacy=False):
    validate(reference, trial, speculative=False, legacy=legacy)
    validate(rows, trial, speculative=True, legacy=legacy)
    for i, (a, b) in enumerate(zip(reference, rows, strict=True)):
        if a["prompt"] != b["prompt"] or a["answer_sha256"] != b["answer_sha256"]:
            raise ValueError(f"greedy text or prompt length changed at task {i}")


async def collect(
    checkpoint,
    draft,
    trial,
    lookup=0,
    *,
    match_greedy=False,
    legacy=False,
    draft_head="full",
):
    import mlx.core as mx
    from mlx_lm.server_v2.chat.rendering import from_messages
    from mlx_lm.server_v2.settings import EngineConfig

    from qwengine_mlx.backend import load_engine
    from qwengine_mlx.chat import GenerationParams, QwenEngine
    from qwengine_mlx.draft import Drafter
    from qwengine_mlx.speculative import VerifiedRow

    model, tokenizer, ctx = load_engine(checkpoint, "gpu")
    mx.set_cache_limit(1024**3)

    class Unsupplemented(Drafter):
        def supplement(self, tokens):
            return None

    # These controls use the local token-ID shortlist, not a TP2 frequency
    # map. The full target and its normalization are identical in all runs.
    drafter = None
    if draft:
        kind = Unsupplemented if draft_head == "short" else Drafter
        drafter = kind(model, draft, vocab=248320 if draft_head == "full" else 49152)
    engine = QwenEngine(
        model,
        tokenizer,
        config=EngineConfig(
            context_length=min(ctx, 131072),
            max_tokens=TOKENS,
            decode_concurrency=1,
            prefill_step_size=1024,
            prompt_cache_size=0,
            prompt_cache_bytes=0,
        ),
        gpu_ple=True,
        drafter=drafter,
        lookup_width=lookup,
    )

    rows = []
    await engine.start()
    try:
        queue = engine._worker._decoding
        admit, decode, block = queue.add, queue.decode, VerifiedRow._block

        def admission(generation, **kwargs):
            counts["requests"] += 1
            counts["computed_prompt"] += generation.num_computed + 1
            return admit(generation, **kwargs)

        def step():
            first = True
            for entry in decode():
                if first and entry[0].num_generated:
                    counts["steps"] += 1
                first = False
                yield entry

        def record(row, pos, room, proposal):
            tokens = block(row, pos, room, proposal)
            source = "lookup" if proposal else "draft"
            counts[source + "_rows"] += row.verify.width - 1
            counts[source + "_accepted"] += len(tokens) - 1
            return tokens

        with (
            patch.object(queue, "add", admission),
            patch.object(queue, "decode", step),
            patch.object(VerifiedRow, "_block", record),
        ):
            for text in [
                "Warm-up. Write at length about violin making.",
                *prompts(trial, legacy=legacy),
            ]:
                warm = not rows and text.startswith("Warm-up.")
                counts = new_counts()
                request = from_messages(
                    tokenizer,
                    [dict(role="user", content=text)],
                    params=GenerationParams(
                        temperature=0.0,
                        max_tokens=80 if warm else TOKENS,
                        match_greedy=match_greedy,
                    ),
                    template_kwargs={
                        "enable_thinking": None,
                        "reasoning_effort": "off",
                    },
                    parse_tool_calls=False,
                )
                answer = []
                n = thought = 0
                first = None
                start = time.perf_counter()
                handle = engine.submit(request)
                async for update in engine.updates(handle):
                    for ev in update.events:
                        if first is None and ev.delta.content:
                            first = time.perf_counter() - start
                        answer.append(ev.delta.content)
                        thought += len(ev.delta.reasoning)
                        n += len(ev.token_ids)
                if warm:
                    continue
                elapsed = time.perf_counter() - start
                if update.end is None or n != update.end.usage.completion_tokens:
                    raise ValueError(
                        "missing finish event or inconsistent streaming usage"
                    )
                usage = update.end.usage
                content = "".join(answer)
                rows.append(
                    dict(
                        trial=trial,
                        prompt_sha256=digest(text),
                        text=content,
                        answer_sha256=digest(content),
                        prompt=usage.prompt_tokens,
                        cached=usage.cached_tokens,
                        tokens=n,
                        thinking=thought,
                        finish=update.end.reason.value,
                        first_s=first,
                        elapsed_s=elapsed,
                        work=counts,
                    )
                )
    finally:
        await engine.close()
    validate(rows, trial, speculative=draft is not None, legacy=legacy)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--dflash-dir", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--prompt-lookup", type=int, default=0)
    p.add_argument("--match-greedy", action="store_true")
    p.add_argument(
        "--draft-head",
        choices=("full", "short", "supplemented"),
        default="full",
        help="Use the full head or a 49,152-token shortlist without or with prompt tokens",
    )
    p.add_argument(
        "--legacy-nine",
        action="store_true",
        help="Reproduce the nine assignments and trial numbering at 6ad31f5",
    )
    p.add_argument("--trial", type=int, default=1)
    args = p.parse_args()
    prompts(args.trial, legacy=args.legacy_nine)
    if args.reference and not args.dflash_dir:
        p.error("--reference requires --dflash-dir")
    if args.draft_head != "full" and not args.dflash_dir:
        p.error("--draft-head requires --dflash-dir")
    if args.match_greedy and not args.dflash_dir:
        p.error("--match-greedy requires --dflash-dir")
    if args.prompt_lookup and (
        not args.dflash_dir or not 2 <= args.prompt_lookup <= 1024
    ):
        p.error("--prompt-lookup requires a draft and a width of 2 to 1024")
    if args.reference:
        ref = [json.loads(line) for line in args.reference.read_text().splitlines()]
        validate(ref, args.trial, speculative=False, legacy=args.legacy_nine)
    answers = asyncio.run(
        collect(
            args.checkpoint,
            args.dflash_dir,
            args.trial,
            args.prompt_lookup,
            match_greedy=args.match_greedy,
            draft_head=args.draft_head,
            legacy=args.legacy_nine,
        )
    )
    for row in answers:
        print(json.dumps(row))
    rate = statistics.median(
        (TOKENS - 1) / (r["elapsed_s"] - r["first_s"]) for r in answers
    )
    print(f"{len(answers)} checked requests, {rate:.2f} median tok/s", file=sys.stderr)
    if args.reference:
        compare(ref, answers, args.trial, legacy=args.legacy_nine)
        print("Every greedy answer matches", file=sys.stderr)
