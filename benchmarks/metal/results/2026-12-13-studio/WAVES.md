# What happens when 32 people ask for code?

At 32 clients the updated batch worker delivered **513 tokens/s** in total, or **17.28 tokens/s** on the median stream after its first text. The matching queue repeated every answer across restarts. Its 95th-percentile wait for first text was **75.75 seconds**.

The [upstream concurrency report](https://github.com/totally-tim/qwengine-dual-sparks/commit/c679a4366c6e328cc50443593e3d29954a6c4a72) includes a Python scheduler task. The [Mac client](../../code_waves.py) sends it with project numbers 1 through N, across waves of 1, 2, 3, 4, 8, 16, 24 and 32 clients. Each fresh worker handles all eight waves in order with a 32-entry, 16 GiB prompt cache. The 90 requests include 32 distinct prompts. Each response reached a limit of 384 tokens with reasoning off and visible text. The task asks for 200 lines, so these are **partial code samples**. The comparison measures throughput and repeatability. It gives no score for code correctness.

Two ordinary workers allow 32 active decoders, prefill 256 tokens at a time and use no drafter. One runs [the original build](https://github.com/kais58/qwengine-mlx/commit/06a7e6215fb47967278319009af75f879f9f3d70), the other the [updated build](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e). The third uses the Studio's matching settings, prefill chunks of 1,024, one active decoder, DFlash2 and lookup. All three receive the same *concurrent* submissions. Each ran six times in the six orders of the three workers, for 1,620 HTTP streams and 622,080 output tokens.

## Combined HTTP throughput

The clock starts when the client releases the group and runs until its last reply finishes. Rates in tok/s include waits for a turn, prompt work and client overhead. The size rows show medians over launches. The final row divides all tokens by all group seconds. Paired gains compare each updated batch run with the corresponding original run, then take the median ratio. The two count columns compare the same client between these batch runs. A matching cache count includes cases where both were zero.

| Clients | Original batch | Updated batch | Paired gain | Batch wins | Same code | Same cache count | Matching queue |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 79.61 | 102.18 | 1.278× | 6/6 | 6/6 | 6/6 | 154.32 |
| 2 | 133.11 | 166.24 | 1.250× | 6/6 | 2/12 | 12/12 | 161.49 |
| 3 | 171.32 | 207.26 | 1.208× | 6/6 | 15/18 | 18/18 | 158.24 |
| 4 | 201.56 | 235.55 | 1.168× | 6/6 | 7/24 | 24/24 | 158.50 |
| 8 | 309.38 | 347.54 | 1.124× | 6/6 | 22/48 | 48/48 | 157.33 |
| 16 | 416.27 | 450.35 | 1.081× | 6/6 | 14/96 | 96/96 | 155.18 |
| 24 | 436.34 | 477.30 | 1.096× | 6/6 | 8/144 | 108/144 | 154.18 |
| 32 | 471.97 | 512.98 | 1.087× | 6/6 | 7/192 | 140/192 | 152.05 |
| all | 357.43 | 400.81 | 1.124× | 6/6 | 81/540 | 452/540 | 154.36 |

The updated batch worker won all 48 comparisons across the eight group sizes. Pooling the eight sizes within each launch gives six paired wins. The two-sided sign-test probability under independent even odds was 0.03125. This tests consistency across launches of the same prompts. The workers did different amounts of cache reuse and produced different code.

## Waiting for code at 32 clients

| Worker | First text p95 | Per stream tok/s | Longest gap p95 | Worst gap |
| --- | ---: | ---: | ---: | ---: |
| Original batch | 2.821 s | 15.92 | 468.9 ms | 915.8 ms |
| Updated batch | 2.650 s | 17.28 | 429.3 ms | 840.1 ms |
| Matching queue | 75.751 s | 159.84 | 43.0 ms | 54.5 ms |

The first event carried visible text for every reply. Per-stream speed is the median of 383 tokens divided by time from that event to completion. The gap column takes the largest pause between consecutive events on each stream before finding the 95th percentile. It excludes the initial queue wait. The matching worker gives one client its whole decoder while others wait. Batching shares most of the waiting time across clients.

## Does the same prompt produce the same code?

The [checker](../../compare_code_waves.py) reads [all streams](code-waves.jsonl.gz) and compares the hash of the entire visible reply. Within a worker type, it compares each pair of different launches once. That gives 15 comparisons for each of the 90 request positions. These comparisons share responses. They describe repeatability without assuming 1,350 independent trials.

| Clients | Worker | Same reply | With equal cache counts | Both cold |
| ---: | --- | ---: | ---: | ---: |
| all | Original batch | 235/1,350 | 228/1,124 | 126/712 |
| all | Updated batch | 299/1,350 | 291/1,162 | 164/701 |
| all | Matching queue | 1,350/1,350 | 1,096/1,096 | 743/743 |
| 32 | Original batch | 38/480 | 36/346 | 36/318 |
| 32 | Updated batch | 47/480 | 41/358 | 36/329 |
| 32 | Matching queue | 480/480 | 340/340 | 325/325 |

Across the original and updated batch workers, 78 of 452 pairs with equal cache counts matched. In the subset where neither worker reused a token, 40 of 280 matched. The batch workers also vary when compared with themselves. A zero cache count alone does not fix the grouped inputs or the order of floating-point sums. The reference for matching mode is ordinary [single-stream generation](RESTARTS.md).

## Recheck the HTTP streams

```sh
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
base=$(mktemp -d)
git archive 3498ace -- metal/qwengine_mlx | tar -x -C "$base"
python3 -IS "$b/compare_code_waves.py" --candidate "$base/metal" --table "$r/code-waves.jsonl.gz"
.venv/bin/python "$b/compare_code_waves.py" --candidate "$base/metal" \
  --tokenizer "$CHECKPOINT" "$r/code-waves.jsonl.gz"
```
