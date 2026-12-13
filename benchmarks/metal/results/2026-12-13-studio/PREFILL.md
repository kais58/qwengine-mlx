# Reading long prompts on the Studio

The [new indexer](https://github.com/kais58/qwengine-mlx/commit/83f886d5681f3ed41f2037c59a14e3406f4972c7) submits groups of 256 queries without waiting between them. For the final three full chunks of a 123,948-token ledger, this reduced time from **2,012 to 1,988 ms**. The change won all six paired comparisons there and used **72 MiB more** peak MLX memory. This is a gain of about 1.2% on that span. It affects the time to read a prompt before replying.

## Splitting the score matrix

Each of the ten full-attention layers projects the queries and keys, ranks blocks of previous tokens and uses the selected positions for attention. The [upstream GPU change](UPSTREAM.md) reused storage between steps. It prompted two tests on the M4 Max. Both split queries while keeping the full key dimension for each matrix product.

The [first comparison](score-memory-m4-max.jsonl.gz) tried waiting for 256 or 512 queries to finish before submitting the next group. On a single synthetic index with 1,024 queries ending at position 123,948, groups of 256 reduced median time from 17.33 to 8.42 ms and peak extra allocation from 762 to 211 MiB. Waiting lost **all 18 paired comparisons** for groups of 256 in the complete model. The next table gives the medians for three consecutive 1,024-token chunks in each trial.

| End position | Single matrix ms | 256 queries, ms | 512 queries, ms | Single matrix MiB | 256 queries, MiB | 512 queries, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 68,608 | 1,885.14 | 1,993.31 | 2,016.85 | 3,159 | 2,972 | 3,037 |
| 101,376 | 1,971.92 | 2,166.58 | 2,160.21 | 4,235 | 3,815 | 3,889 |
| 123,904 | 2,026.88 | 2,293.94 | 2,401.72 | 4,917 | 4,382 | 4,502 |

The [second comparison](score-queued-m4-max.jsonl.gz) used 256 queries per group again. The lazy version let MLX schedule the entire graph. The queued version used `mx.async_eval` for all groups except the last. Each comparison used its own single-matrix control. Memory numbers measure the peak increase over active MLX allocations just before the span began.

| End position | Single matrix ms | Lazy ms | Queued ms | Queued wins | Single matrix MiB | Queued MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 68,608 | 1,878.60 | 1,882.47 | 1,873.86 | 3/6 | 3,159 | 3,338 |
| 101,376 | 1,966.33 | 1,978.27 | 1,955.98 | 4/6 | 4,235 | 4,276 |
| 123,904 | 2,011.98 | 2,042.17 | 1,987.50 | 6/6 | 4,917 | 4,989 |

The implementation keeps one matrix for smaller prompts. It queues work only for 1,024-row chunks whose four raw FP32 score planes exceed 384 MiB. This corresponds to more than 24,576 key blocks of four tokens each. The shorter 768-row component tests have no corresponding full-model control, so that shape keeps its previous behavior.

Each test rotated and reversed the order after warm-up. The full model used the same prefix state for the three variants in each comparison. Every timed pass matched the baseline on 6,291,456 hidden values and 102 active state arrays. These runs exclude the earlier prefix, copying input state, compilation, the output projection and network traffic. Each isolated index test compared both returned arrays across 12 repetitions. The [M4 laptop control](score-memory-m4.jsonl.gz) and [second laptop trial](score-queued-m4.jsonl.gz) cover only the index.

## Recurrent updates

Upstream `cebe075` uses groups of 768 positions in a two-GPU DeltaNet implementation. We [tested](../../check_recurrence.py) splitting the MLX recurrence into successive calls with the state carried forward. We also varied how many GPU lanes work together on one value row in a [separate kernel](../../recurrence.metal). Each variant first had to reproduce the BF16 output and FP32 state byte for byte. The inputs were synthetic, with the model's head counts and dimensions. No weights or model forecasts were timed.

| Positions | Native µs, first / repeat | Throughput ratio with 768-position groups | Best alternate row packing |
| ---: | ---: | ---: | ---: |
| 64 | 72.11 / 72.45 | — | 1.053× / 1.076× |
| 128 | 132.30 / 135.36 | — | 1.022× / 1.045× |
| 256 | 257.70 / 257.17 | — | 1.044× / 1.045× |
| 768 | 683.47 / 701.20 | — | 0.991× / 0.997× |
| 1,024 | 902.60 / 892.58 | 0.961× / 0.952× | 0.970× / 0.955× |
| 2,048 | 1,664.31 / 1,680.81 | 0.957× / 0.969× | 0.933× / 0.941× |

The [trial](recurrence-trial.jsonl.gz) and [repeat](recurrence-repeat.jsonl.gz) each shuffled the implementations and took 12 measurements after warm-up. Times divide the median duration by the number of independent recurrences in that launch group. The last column selects the best of six alternatives for each row in each run. The Studio keeps the existing MLX recurrence. Splitting the 1,024-token prefill step cost time, and on short blocks the gains amount to a few microseconds per layer before counting the rest of the model.

## Reproduce

The first two commands use standard Python. The remaining commands measure the current MLX build on an idle Mac. For the historical controls, the worker was at [056479f](https://github.com/kais58/qwengine-mlx/commit/056479fcd9bbf6754966dba08008d06dc2e7daf9). Use `check_score_memory.py` from that revision and `check_queued.py` from [c274b91](https://github.com/kais58/qwengine-mlx/commit/c274b91) with that worker. The current driver combines both options.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
python3 -IS "$r/verify_score_memory.py"
python3 -IS "$r/verify_recurrence.py"
.venv/bin/python "$b/check_score_memory.py" "$CHECKPOINT" > waits.jsonl
.venv/bin/python "$b/check_score_memory.py" "$CHECKPOINT" --nonblocking > queued.jsonl
.venv/bin/python "$b/check_recurrence.py" > recurrence.jsonl
```
