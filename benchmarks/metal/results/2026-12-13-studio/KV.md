# Masked values and the order of cache reads

Upstream [623163a](https://github.com/totally-tim/qwengine-dual-sparks/commit/623163a16febee5b83d2e855b981af976a082cac) corrected a problem with two **time positions** sharing work on GB10. An invisible value scale or an extra key from the second position could change rounding for the first one. The Mac reads BF16 cache entries directly. The [Metal kernel](../../../../metal/qwengine_mlx/qsa_partial.metal) shares a load between two **heads at the same time position**. Each position has its own selected indices, mask and 128 fixed reduction slots. Invalid entries are skipped before reading the key or value.

The [regression tests](../../../../metal/tests/test_attention.py) now alter the keys and values used by a second query. They check that the second result changes and that every bit of the first remains unchanged. The tests also put NaNs in inaccessible entries, cover empty and partially filled partitions and compare the sparse index and output after replacing or removing the rest of a verification block. The tests cross the two thresholds where the top-512 selector can change. They cover nine counts of visible keys and four truncations, including a 65-position prefix of a 128-position block.

We also tried two ways to overlap cache reads using the [same arithmetic](../../check_kv_loads.py). One stages two sets of key and value vectors before consuming them. The other loads one set ahead while consuming the preceding set. The benchmark substitutes only the first sparse attention kernel and counts kernel lookups outside the timer. All three versions use the original [reduction](../../../../metal/qwengine_mlx/qsa_reduce.metal).

The isolated test measures [M4](kv-local.jsonl.gz) and [M4 Max](kv-max.jsonl.gz) at 4,095, 20,971 and 131,072 cache positions, each with 1, 8, 32 or 128 queries. Twelve timed trials per case cover all six orders twice after a warm-up. Each trial compares the BF16 output bits. The [full model](kv-model.jsonl.gz) receives 128 supplied tokens at those four widths after either 4,095 or 20,971 prompt tokens. It runs each of the six orders once, comparing every greedy choice and all active state arrays to a single-token execution. These timings exclude the initial prompt, cache copy and generation of proposals. Ratios divide current time by the alternative time in each trial.

All eight attention tests passed for each implementation on the Studio. The [masked-query test](../../../../metal/tests/test_attention.py) also checks upstream [30f78b6](https://github.com/totally-tim/qwengine-dual-sparks/commit/30f78b65536a600f91f03dfd3ce671639cb40926). It fills padded queries with NaNs at five widths. The output for each of those queries must be zero, and every visible query must keep its original bits.

| Test | Stage two sets, median ratio | Wins | Read one ahead, median ratio | Wins |
| --- | ---: | ---: | ---: | ---: |
| M4 attention | 0.739× | 0/144 | 0.996× | 63/144 |
| M4 Max attention | 0.690× | 1/144 | 0.989× | 54/144 |
| M4 Max full model | 0.959× | 2/48 | 0.997× | 12/48 |

The isolated tests checked 99,090,432 BF16 elements on each device. The full model matched all 18,432 greedy choices across the three schedules and all 102 active state arrays after every trial. The table below shows median **milliseconds to score the same 128 positions**, including all the calls needed at the specified width.

| Prompt tokens | Width | Current | Stage two | Read one ahead |
| ---: | ---: | ---: | ---: | ---: |
| 4,095 | 1 | 1,796.52 | 1,945.71 | 1,836.63 |
| 4,095 | 8 | 395.76 | 407.26 | 395.83 |
| 4,095 | 32 | 234.24 | 245.60 | 234.93 |
| 4,095 | 128 | 193.02 | 203.43 | 193.72 |
| 20,971 | 1 | 1,746.64 | 1,786.43 | 1,773.08 |
| 20,971 | 8 | 404.09 | 415.76 | 405.37 |
| 20,971 | 32 | 238.98 | 250.07 | 239.19 |
| 20,971 | 128 | 197.39 | 206.94 | 196.78 |

Reading one set ahead saved about 0.62 ms on the longest prompt at width 128, but increased median time in the other seven cases. Keep the current reads.

Run the [checker](verify_kv.py) with standard Python. The following two commands run the GPU tests and the model comparison on an M4 Max.

```sh
b=benchmarks/metal
python3 -IS "$b/results/2026-12-13-studio/verify_kv.py"
.venv/bin/python "$b/check_kv_loads.py" --tests --isolated > kv-attention.jsonl
.venv/bin/python "$b/check_kv_loads.py" --model "$CHECKPOINT" > kv-model.jsonl
```
