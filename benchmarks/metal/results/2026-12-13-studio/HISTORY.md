# Generating regular output from a short prompt

[Upstream 34f8126](https://github.com/totally-tim/qwengine-dual-sparks/commit/34f81266048773e7d9febf8aaae416f585517f33) reuses the token history to make longer guesses. The Mac worker already checked 128 positions in matching mode or 768 in fast mode when a file was available. These changes also let it propose a sequence that was **never supplied in full**.

1. [Detect a cycle](https://github.com/kais58/qwengine-mlx/commit/60796fd2594b15d86db3e82d2a243fccb905057d) in up to 512 committed output tokens. Require at least three repetitions and 16 symbols. Decimal fields can stay fixed or progress by a constant step. Begin with at most 64 positions, then grow after a full match.
2. [Extend a confident seven-token draft](https://github.com/kais58/qwengine-mlx/commit/bc5a08ef288b37f4c8d47aadadfb68d2787f03e2) when three previous continuations agree. The whole step can then cover up to 32 positions.
3. [Retry a paused draft](https://github.com/kais58/qwengine-mlx/commit/84998d79b77b3aaf070957e28dc3105bf8e75efd) once near the end of an answer if it helped earlier and the writing becomes repetitive.

In each case the target scores every proposed token. At a disagreement, the worker keeps the matching prefix and the target’s choice, then discards the remaining proposals. A counter can therefore advance by one on every line while the model still makes a different choice for a specific entry.

## Ten short descriptions

Fast mode passed **10× on all ten sequences for decode and nine of ten for the full request**. Each worker returned the exact requested text and emitted a total of 36,488 tokens, including stops. The checker compares the entire expected file with the received text, including the fences and whitespace. Two prompts request an exception to the pattern on exactly one line. Both were correct.

The [client](../../series_suite.py) supplied an instruction and a single example line. It asked for HTML options, Python constants, SQL inserts and CSV records. Each request had 121–156 input tokens and emitted 3,005–4,229 tokens. The workers ran with temperature zero, reasoning off, prompt caching disabled and a 6,144-token budget. Each group used a fresh, warmed-up process on the [same Studio](../2026-12-12-studio/). The two earlier speculative runs used [the preceding build](UPDATE.md), and the two new runs used [84998d7](https://github.com/kais58/qwengine-mlx/commit/84998d79b77b3aaf070957e28dc3105bf8e75efd).

| Worker | Correct | Median tok/s | Pooled tok/s | Decode gain | Median total s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original 06a7e62](series-base.jsonl.gz) | 10/10 | 95.66 | 95.64 | — | 37.820 | — |
| [Earlier matching](series-prior.jsonl.gz) | 10/10 | 268.01 | 227.31 | 2.80× | 13.657 | 2.77× |
| [Earlier fast](series-oldfast.jsonl.gz) | 10/10 | 327.11 | 276.59 | 3.42× | 11.239 | 3.37× |
| [New matching](series-latest.jsonl.gz) | 10/10 | 541.03 | 486.44 | 5.66× | 6.786 | 5.57× |
| [New fast](series-fast.jsonl.gz) | 10/10 | 1,236.81 | 1,185.30 | 12.93× | 3.185 | 11.88× |

Gains divide the medians by the corresponding original measurements, reversing the ratio for wall time. Decode counts output tokens minus one from the first nonempty event through stream termination. The pooled rate adds the counts and durations separately. For the eight uninterrupted sequences, fast generation reached 1,239.90 tokens/s and median total time fell from 38.732 to 3.085 seconds. For the two with exceptions, fast mode reached 985.67 tokens/s and total time fell from 32.412 to 3.282 seconds. The slowest individual decode gain was 10.012×, close enough that a repeat could land below 10×. The longest pause between nonempty events grew from 96 ms on the original to 254 ms in matching mode and 538 ms in fast mode.

[Extra matching requests](series-latest-probe.jsonl.gz) and [fast requests](series-fast-probe.jsonl.gz) used a [separate observer](../../history_audit.py). It saw [495 matching steps](series-latest-steps.jsonl.gz) and [163 fast steps](series-fast-steps.jsonl.gz). In fast mode the target accepted 35,805 of 40,703 tokens guessed by repeating a sequence. It accepted 70 guesses copied from the prompt and 450 from the draft. Add one target choice per step to account for all 36,488 output tokens. These extra runs are excluded from the timing table.

The [matching trace](series-latest-steps.jsonl.gz) also explains the two slower SQL requests at 408.66 and 315.22 tokens/s. On 72 occasions the next step after a fully accepted cycle tried to copy an earlier example. The position and wording fit but the numbers in the example were out of date. The [follow-up comparison](SEQUENCES.md) measures the fix and checks twelve additional requests.

## New code, prose and JSON

On the [original 18 HTTP requests](../2026-12-12-studio/before.jsonl.gz), the ordinary worker reached 102.33 tokens/s. The [earlier matching build](UPDATE.md#temperature-zero) reached 149.99. Each row below combines two new runs in matching mode. The three variants ran in the order shown, then in reverse, with a new worker each time. The six direct and high-reasoning prompts ran three times per worker. They reused 602 input tokens per run. All 108 replies agreed with the original text, reasoning digest, output count and finish reason.

| Variant and runs | Median tok/s | Pooled tok/s | Code with high reasoning | JSON | Prose | Median total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle detection [1](history-period-a.jsonl.gz), [2](history-period-b.jsonl.gz) | 151.61 | 151.68 | 125.65 | 209.95 | 122.16 | 2.650 |
| Also extend drafts [1](history-extend-a.jsonl.gz), [2](history-extend-b.jsonl.gz) | 150.77 | 152.96 | 125.72 | 219.58 | 122.06 | 2.667 |
| Also retry [1](history-retry-a.jsonl.gz), [2](history-retry-b.jsonl.gz) | 154.72 | 154.63 | 132.48 | 219.66 | 121.68 | 2.584 |

The three task columns give median decode tokens/s. Extending guesses helped JSON. The later retry helped code with high reasoning. Prose barely moved. This is a small set of prompts, so the comparison does not predict how every program or essay will respond.

A [separate instrumented run](history-open-probe.jsonl.gz) recorded [1,100 steps](history-open-steps.jsonl.gz) for 2,304 output tokens. The draft was extended 20 times, all in JSON. The target accepted 109 of the 130 additional proposals beyond the original seven. None of these six prompts used a full periodic continuation. That shortcut requires more regularity than most open-ended answers provide.

## Separate generation checks

The [multilingual assignments](../../check_greedy.py) use 512 output tokens per answer and no prompt cache. This client times generation directly and checks the answer and target work. Each pair of trial IDs covers 24 requests. The second pair uses different IDs. Both comparisons include prompts in Japanese, Bengali and Arabic.

| Trial IDs | Worker | Same answer | Median tok/s | Pooled tok/s |
| --- | --- | ---: | ---: | ---: |
| 1–2 | [Ordinary](multilingual-ordinary.jsonl.gz) | — | 129.60 | 129.54 |
| 1–2 | [Earlier matching](fold-prompts.jsonl.gz) | 24/24 | 128.13 | 140.06 |
| 1–2 | [Cycle detection](history-period-prompts.jsonl.gz) | 24/24 | 127.61 | 139.97 |
| 1–2 | [Also extend](history-extend-prompts.jsonl.gz) | 24/24 | 127.74 | 140.31 |
| 1–2 | [Also retry](history-retry-prompts.jsonl.gz) | 24/24 | 126.25 | 140.13 |
| 3–4 | [Ordinary](history-ordinary-hold.jsonl.gz) | — | 129.29 | 129.16 |
| 3–4 | [Earlier matching](history-prior-hold.jsonl.gz) | 24/24 | 126.65 | 138.49 |
| 3–4 | [All three changes](history-retry-hold.jsonl.gz) | 24/24 | 126.05 | 140.43 |

The new worker was slower than ordinary decoding at the median on both sets. It completed the combined output faster because the time saved on easier-to-predict answers outweighed the extra work on others. The 10× result is specific to long regular sequences.

## Indexing the input file

The [new index](https://github.com/kais58/qwengine-mlx/commit/44254a1c5680e766bd62e3974ea59dfabd94fb10) keeps just the latest position after each six-token sequence. After an edit it searches at most 24 positions on either side of the predicted location and preserves the earlier occurrence on a tie. The [comparison](../../check_index.py) includes both successful and unsuccessful queries. All 768 answers agreed, with 215 matches on the archive and 226 on the ledger.

| Input | Tokens | Build time, old → new | 384 queries, old → new | Live Python memory, old → new |
| --- | ---: | ---: | ---: | ---: |
| Archive | 20,950 | 2.008 → 1.521 ms | 0.302 → 0.562 ms | 2.51 → 1.34 MB |
| Ledger | 123,948 | 12.175 → 9.234 ms | 0.862 → 0.577 ms | 13.54 → 6.80 MB |

These [CPU timings](history-index.jsonl.gz) are medians of 16 paired measurements with alternating order. A separate pass traces live Python allocations using decimal MB. The compact index took longer to search on the archive. For construction and all queries together the medians fell from 2.314 to 2.081 ms on the archive and from 13.038 to 9.814 ms on the ledger. The model and its GPU cache are outside these measurements.

## Recheck the measurements

Use a full Git clone and the [benchmark environment](../../README.md). The optional local tokenizer enables independent checks of the input and output lengths and reconstructs both index workloads.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
.venv/bin/python "$r/verify_history.py" --check-edits "$CHECKPOINT"
.venv/bin/python "$b/check_index.py" "$CHECKPOINT"
```

To repeat the [sequence tests](../../README.md#regular-output-from-one-example), use the client at the current checkout and the worker at the listed version. For each speculative worker, pass `--ple gpu --dflash-dir "$DRAFT" --prompt-lookup 768 --match-greedy`. Test the earlier matching build in reverse task order, then the new matching build in forward order, new fast in reverse and earlier fast in forward order. Test the ordinary worker in forward order. To record step counts, launch the separate observer with `.venv/bin/python "$b/history_audit.py" steps.jsonl` followed by the same server flags. Use a fresh output path for each launch.

For the short code, prose and JSON trials, run `suite.py --output open.jsonl decode` with 32 cache entries and 16,384 MiB. The six-request observer run used an empty cache and only the first pass through the prompts. The [greedy comparison](../../README.md#greedy-comparisons) uses a separate in-process client.
