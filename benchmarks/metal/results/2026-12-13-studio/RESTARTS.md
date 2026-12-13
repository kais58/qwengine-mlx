# Cold file edits and new text over six launch orders

On the 64 GB M4 Max, **fast mode returned every file exactly at a median 1,386.97 tokens/s**, up from 91.47 on the original engine. The 15.16× gain during decoding became 8.94× from request to completion. For new writing, the matching default preserved every answer and reasoning digest at 154.90 tokens/s. The faster setting changed all 108 visible answers.

## A fresh original in every order

We ran [06a7e62](https://github.com/kais58/qwengine-mlx/commit/06a7e6215fb47967278319009af75f879f9f3d70) and both modes of [3498ace](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e) in all six orders. Each worker started in a fresh process and handled one request at a time. We used the [same Q4 checkpoint](../2026-12-12-studio/#paired-http-results) and GPU-resident embeddings throughout. The updated worker used `--match-greedy --prompt-lookup 768` and DFlash2. Only the fast requests sent `"match_greedy":false`. Greedy decoding was on for all requests.

For each launch the [client](../../restart_suite.py) sent one unmeasured warm-up, 18 complete file edits, one more warm-up and 18 open-ended requests. The model was loaded and **the prompt cache was disabled**. All 648 measured HTTP streams reported zero cached input tokens. [Recorded counters, hashes and clocks](restarts.jsonl.gz) are sufficient to recompute the following table.

| Workload | Worker | Matched | Files correct | Decode tok/s | Decode gain | Total s | Wall gain | Minimum gain across orders |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold edits | Original | 108/108 | 108/108 | 91.47 | — | 22.245 | — | — |
| Cold edits | Matching | 108/108 | 108/108 | 608.28 | 6.65× | 4.188 | 5.31× | 5.96× |
| Cold edits | Fast | 108/108 | 108/108 | 1,386.97 | 15.16× | 2.487 | 8.94× | 13.62× |
| New text | Original | 108/108 | — | 102.08 | — | 3.867 | — | — |
| New text | Matching | 108/108 | — | 154.90 | 1.52× | 2.607 | 1.48× | 1.13× |
| New text | Fast | 0/108 | — | 192.46 | 1.89× | 2.092 | 1.85× | 1.17× |

Throughput divides completion tokens minus one by time from the first nonempty streamed event through termination. Total time includes prompt processing and the first event. Each column uses the median across 108 requests and each gain divides medians before rounding. Agreement requires the same answer, reasoning, output count and finish reason. Correct files must also match the independently edited text, have no reasoning and end normally.

### What the gain covers

The [six source files](../../edit_suite.py) come from [7fb00d9](https://github.com/kais58/qwengine-mlx/commit/7fb00d9eee1000b95dbb3e7180fc0b872f63360d). The other twelve edits change names or values in generated files of 64 or 192 rows. The worker returns the entire file, so unchanged lines contribute to the **298,524 output tokens per mode**, including 108 final stops. The predictor copies pieces from the input and the target checks them in blocks. On [more complicated edits](RELEASE.md#harder-edits-and-long-prompts), matching the original has also meant repeating its mistakes.

Every fast edit exceeded 10× for decode. The most conservative comparison pairs the fastest original for each task with its slowest fast run across the six orders. The checker shortens each original interval by 1 µs and lengthens each candidate interval by 1 µs for clock rounding. Among all 18 × 6 × 6 comparisons, the smallest gain was `11414049 / 837467` for the change to the CLI default. The table rounds this minimum down. No paired edit reached 10× for total elapsed time.

The six launch-level median decode gains in fast mode were 15.03×, 15.11×, 15.19×, 15.07×, 15.18× and 15.03×. Under a fair independent sign model the two-sided probability of six orders on the same side of 10× is 2/64. The six wall gains all fell below 10×. These are repeated measurements on one computer with the same prompts. The 648 cross-comparisons reuse those measurements.

| File results | Original | Matching | Fast |
| --- | ---: | ---: | ---: |
| Median decode on repository files, tok/s | 91.93 | 604.93 | 1,368.61 |
| Median decode on generated files, tok/s | 90.97 | 608.90 | 1,393.31 |
| Pooled decode across all files, tok/s | 90.86 | 608.38 | 1,400.32 |
| Median wait for first content, s | 1.299 | 1.115 | 1.120 |
| Longest gap after first content through termination, ms | 42.68 | 253.72 | 570.80 |
| Time through first content across 108 files, s | 194.666 | 169.004 | 169.163 |
| Remaining time across 108 files, s | 3,284.460 | 490.510 | 213.105 |

### Where is 10× end to end?

The target median was **2.2244725 seconds**. Fast mode reached 2.487 seconds. Keep each request’s time through first content fixed and the remaining phase must run at least `911306 / 736009` times as fast, about 23.82% faster. Keep the remaining time fixed and the first phase needs `2240918 / 1715027`, about 30.66% faster. The [median calculation](../../README.md#how-much-faster-would-a-whole-request-have-to-get) allows different requests to set the median as those times change.

The total of the 108 fast requests fell from 3,479.126 to 382.268 seconds, a 9.10× gain. For a 10× saving on that total, the corresponding one-phase improvements are 19.22% after first content or 25.49% through first content. These thresholds hold the rest of the measured work fixed. They do not predict the effect of a particular kernel change.

## Writing new text

We used one prompt each for code, prose and JSON with reasoning off and high. Each of these six combinations ran three times in each order. All 108 requests per mode reached 384 completion tokens. The table shows median decode speed for each group of 18 repetitions.

| Prompt | Reasoning | Original tok/s | Matching tok/s | Fast tok/s |
| --- | --- | ---: | ---: | ---: |
| Code | Off | 102.17 | 176.84 | 207.96 |
| Prose | Off | 102.11 | 124.83 | 122.50 |
| JSON | Off | 102.06 | 250.12 | 274.01 |
| Code | High | 102.09 | 133.97 | 176.48 |
| Prose | High | 102.10 | 120.59 | 120.52 |
| JSON | High | 101.94 | 198.64 | 237.83 |

Pooling the 41,472 completion tokens per mode and subtracting the first token of each stream gave 101.33, 156.14 and 172.62 tokens/s. Fast mode changed the visible text in every case. A change in wording alone tells us little about quality. For repeatable results on this workload, keep matching enabled. For a full-file replacement, consider the fast override on just that request and review the diff.

## Verify

Use Python 3.11 or later and the full Git history. The checker compares all prompts, clocks, builds, agreement and expected file hashes. The final command uses the pinned tokenizer to recheck input and file completion lengths. Omit `--table` to see per-launch gains, exact fractions and phase budgets.

```sh
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
base=$(mktemp -d)
git archive 3498ace -- metal/qwengine_mlx | tar -x -C "$base"
python3 -IS "$b/compare_restarts.py" "$r/restarts.jsonl.gz" --candidate "$base/metal" --table
.venv/bin/python "$b/compare_restarts.py" "$r/restarts.jsonl.gz" --candidate "$base/metal" --tokenizer "$CHECKPOINT"
```

The [progress suite](../../README.md#track-a-new-mac-studio-build) starts new workers to repeat the experiment.
