# Mac Studio progress on 12–13 December 2026

**File edits crossed 10× in a single stream.** The combined profile reached a median **1,194.82 tokens/s** on 18 cold edits. Open-ended generation reached **185.77 tokens/s**, or **145.57 tokens/s** when matching the original greedy replies. The 10× open-ended target is 1,023.33 tokens/s.

The reference is [06a7e62](https://github.com/kais58/qwengine-mlx/commit/06a7e6215fb47967278319009af75f879f9f3d70). The candidate is [ba3bdbb](https://github.com/kais58/qwengine-mlx/commit/ba3bdbb912e0cd3b8972759467163aad3e97c66d). Both ran the same [4-bit Qwen4-35B-A3B checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f) on a 40-core M4 Max with 64 GB of unified memory. The server used GPU-resident embeddings, a single decoder, 1,024-token prefill chunks, a 131,072-token context and at most 32 prompt checkpoints in 16 GiB.

## Paired HTTP results

| Single-stream workload | Identical | Before tok/s | After tok/s | Gain | Before s | After s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold file edits, matching greedy | 18/18 | 92.40 | 268.69 | 2.91× | 22.068 | 8.238 | 2.68× |
| Cold file edits, fast | 18/18 | 92.40 | 1,194.82 | 12.93× | 22.068 | 2.780 | 7.94× |
| Cached original, matching greedy | 8/8 | 92.73 | 275.87 | 2.98× | 21.365 | 6.788 | 3.15× |
| Cached original, fast | 8/8 | 92.73 | 1,264.02 | 13.63× | 21.365 | 1.566 | 13.64× |
| New text, ordinary kernels | 18/18 | 102.33 | 129.88 | 1.27× | 3.785 | 2.975 | 1.27× |
| New text, matching greedy | 18/18 | 102.33 | 145.57 | 1.42× | 3.785 | 2.743 | 1.38× |
| New text, fast verification | 0/18 | 102.33 | 185.77 | 1.82× | 3.785 | 2.126 | 1.78× |
| Larger contexts, automatic fallback | 6/6 | 83.16 | 108.44 | 1.30× | 3.213 | 2.593 | 1.24× |

The rate is the median of `(completion_tokens − 1) / (stream_end − first_nonempty_event)`. The wall columns give median seconds from request submission to stream termination, including prompt processing. Both figures exclude initial model loading. Each gain is the ratio of medians. Identical answers have the same text, reasoning digest, token counts and finish reason.

- **Cold file edits** started with the model loaded and zero cached prompt tokens. The [client](../../edit_suite.py) sent a change request followed by the full original file. One example renames `row_ids` to `ngram_rows` in both the definition and the call. All six real source files and twelve seeded Python files matched their independently generated targets. Every edit exceeded 10× decode speed in fast mode. The smallest fast-mode gain was 10.52×. The longest pause between bursts grew from 39 to 569 ms.
- **Independent edits of a cached original** put the file first and the instruction last. Six requests per file each started from the same original. The first two let the engine identify the shared prefix. The table reports the next four per file. The new engine reused 1,493 input tokens for `backend.py` or 2,337 for `download_model.py`, about 98–99% of each prompt. The original engine recorded zero cache hits. All eight instructions were different. Each response had to reproduce the whole file with only the requested change.
- **What counts as output** includes every unchanged line in both tests. The decoder can propose a long run of tokens from the input and check it in one pass. Prompt caching separately reduces time spent reading the file. These results describe full-file rewrites with small substitutions. A short patch or new implementation has much less text to copy.
- **New text** used code, JSON and prose prompts with reasoning off and high, three repeats each and 384 tokens per response. Checking multiple rows changes floating-point rounding. The fast profile changed the answer or reasoning on every one of these prompts. On a longer prose test it returned 16 paragraphs when asked for eight.
- **Long context** used three ledger sizes, each cold and warm. All six requests recovered all three keys. At 127,869 input tokens, cached decode rose from 60.63 to 91.73 tokens/s. Cold request time fell from 92.00 to 80.69 seconds.
- **Concurrent clients** were measured separately at [5de4dac](https://github.com/kais58/qwengine-mlx/commit/5de4dacfc3e33924e00ae38731f6bd22a296bec6). At 96 clients, aggregate throughput including queueing and prefill rose from 407.53 to 429.83 tokens/s. The median stream rose from 5.42 to 5.70 tokens/s.

## Changes and remaining limits

Metal now combines recurrent and residual operations, shares expert weights across short blocks and keeps sparse attention reductions independent across requests. The combined profile uses `--prompt-lookup 768 --dflash`. The full target checks each prediction. Matching mode adds `--match-greedy` and adapts the number of rows it verifies. On two additional sets of nine 512-token assignments, adaptive verification beat fixed-width verification on all 18 with the same greedy answers.

The [performance limits and certificates](LIMITS.md) explain exactly what the data prove. With perfect guesses through eight rows, the fastest schedule in the measured greedy timing table achieved **293.75 tokens/s** in the table and **292.82 tokens/s** in replay. With measured agreement lengths these rates were **216.77** and **211.47**. These tests supply predictions for free. They give no absolute hardware limit. [The weight model](../../traffic.py) and [independent checker](../../check_bound.py) can certify the minimum transfer cost for a specified set of routes, forecast lengths, cache credits and allowed blocks. They cannot exclude a different predictor, representation or algorithm. [The timing experiment](../../verify_schedule.py) separately computes an exact optimum for a measured table of blocking operations.

This checkpoint includes upstream work through [1aa5bbd](https://github.com/totally-tim/qwengine-dual-sparks/commit/1aa5bbd). Experiments with [3f582f4](https://github.com/totally-tim/qwengine-dual-sparks/commit/3f582f4), which skips masked vocabulary tiles, are separate from these timings.

The [13 December follow-up](../2026-12-13-studio/) tests both modes on one worker, longer blocks of supplied input, multi-part edits and the added multilingual tasks from [ab5085e](https://github.com/totally-tim/qwengine-dual-sparks/commit/ab5085e).

## Mac Studio service

The [live comparison](EXPERIMENTS.md#check-through-the-usual-service) used [f10798b](https://github.com/kais58/qwengine-mlx/commit/f10798b) and matching greedy answers by default. Send `"temperature":0,"match_greedy":false` in one request to enable long copies for that request. The 3,045-token update took **35.60 s before**, **12.46 s with matching** and **4.17 s with the override**. The following two requests both returned to the original greedy answers.

## Verify the paired data

See the [full experiments](EXPERIMENTS.md) for per-file rates, adaptive verification, rejected alternatives, tools, sampling, [upstream changes](EXPERIMENTS.md#changes-taken-from-upstream) and [reproduction commands](EXPERIMENTS.md#reproducing-or-checking-the-results). The [offline verifier](verify_results.py) rechecks the tables, tool calls, token accounting and both types of bounds.

From a full clone, point `CHECKPOINT` at the pinned local model directory. Omit `--check-edits` to compare the captured streams without the tokenizer.

```bash
b=benchmarks/metal
r="$b/results/2026-12-12-studio"
.venv/bin/python "$r/verify_results.py" --check-edits "$CHECKPOINT"
.venv/bin/python "$b/compare_speed.py" --require-checked \
  --before "$r/before.jsonl.gz" "$r/edits-before.jsonl.gz" \
  --after "$r/verified.jsonl.gz" "$r/edits-verified.jsonl.gz" \
  --check-edits "$CHECKPOINT"
.venv/bin/python "$b/compare_speed.py" --require-checked \
  --before "$r/before.jsonl.gz" --after "$r/ordinary.jsonl.gz"
```

The [matching edit run](edits-precision.jsonl.gz) includes the same 18 cold edits and all twelve independent changes. The matching profile's [18 short streams](precision.jsonl.gz) use the same case IDs as the non-context rows in [the reference](before.jsonl.gz). The [adaptive](hold-adaptive.jsonl.gz), [fixed](hold-fixed.jsonl.gz) and [ordinary](hold-ordinary.jsonl.gz) worker trials include acceptance counts, token usage and answer hashes. The [concurrent reference](distinct-before.jsonl.gz) and [candidate](distinct-after.jsonl.gz) each contain 201 distinct cold requests.
