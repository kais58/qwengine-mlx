# Combining the shared expert projection with the routed experts

[Upstream 4ead38a](https://github.com/totally-tim/qwengine-dual-sparks/commit/4ead38a786869e13af136054b2cd0e5705e09c14) prompted a [Metal implementation](https://github.com/kais58/qwengine-mlx/commit/08c472e2f04859261022ce5915054ad058b70147). Each group projects 16 rows by eight output channels, rounds to BF16 and blends the result with eight routed experts. Keeping the intermediate rounding matters. The test leaves products through 128 positions on the original path because MLX uses a different reduction there. This includes every matching verification step.

## Component and full model

The [first run](shared-down-first.jsonl.gz) used [a7e3d19](https://github.com/kais58/qwengine-mlx/commit/a7e3d194629fdf599dabb29d1d9b26722df4235c). The [repeat](shared-down.jsonl.gz) used [3498ace](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e), with identical Metal code. The [test](../../check_shared.py) compared every eligible width from 129 to 1,024 on three synthetic sets, including one with powers of two spanning several orders of magnitude. All **3,173,646,336** BF16 outputs per run were bit-identical. The complete model returned identical output bytes and 102 matching active cache arrays at every tested width.

Using five real layers with synthetic input, the combined operation won **166 of 168** measured pairs with a median speedup of **25.12%**. Over all 40 layers of the complete model it won **34 of 84** active pairs, with a median ratio of **0.9993×**. All trials alternate which version runs first and exclude the warm-up. The table combines both runs, giving the median time in milliseconds and the number of pairs the combined operation won.

| Positions | Five projections, separate → combined | Wins / 24 | Full model, separate → combined | Wins / 12 |
| ---: | ---: | ---: | ---: | ---: |
| 129 | 0.461 → 0.442 | 22 | 125.566 → 126.113 | 2 |
| 256 | 0.491 → 0.421 | 24 | 167.223 → 166.888 | 6 |
| 384 | 0.763 → 0.549 | 24 | 266.112 → 264.584 | 12 |
| 511 | 1.004 → 0.712 | 24 | 306.364 → 306.098 | 9 |
| 513 | 0.982 → 0.750 | 24 | 313.935 → 314.729 | 0 |
| 768 | 1.094 → 0.974 | 24 | 496.055 → 497.152 | 0 |
| 1,024 | 1.554 → 1.177 | 24 | 574.983 → 575.026 | 5 |

The complete model read 2,048 tokens first, outside the timing. Each trial restored that state and processed another block. Widths 129, 384 and 768 also scored every output position. The others evaluated hidden states and the cache. The 128-position control left both paths unchanged and recorded a 0.34% median difference across twelve pairs. Differences of a few tenths of a percent need a separate check under decoding conditions.

## Three consecutive verification blocks

The [follow-up test](../../check_shared_decode.py) uses the fast verifier and the larger decode buffers on this Studio. It reads a 4,607-token file-edit request once, then supplies tokens from the requested answer in three blocks of the same width. It scores the complete vocabulary, evaluates the greedy choices and commits the full blocks. This isolates the verifier. It excludes prediction costs, network time and rejected guesses.

The [54 pairs](shared-consecutive.jsonl.gz) agreed on all decisions and 102 active cache arrays. The combined kernel won 31 pairs with a median gain of **0.51%**. At 768 positions, the median paired gain was 1.45%. The worker keeps this path on eligible M4 Max blocks. The component results alone would greatly overstate its contribution to overall speed.

| Width | Three blocks, separate ms | Three blocks, combined ms | Median paired gain | Wins / 6 |
| ---: | ---: | ---: | ---: | ---: |
| 160 | 413.120 | 408.530 | 0.73% | 3 |
| 256 | 588.399 | 585.854 | 1.21% | 4 |
| 320 | 710.041 | 704.724 | 1.20% | 5 |
| 384 | 833.014 | 822.426 | 1.27% | 4 |
| 448 | 933.433 | 935.608 | −0.21% | 3 |
| 512 | 1,062.661 | 1,052.461 | 0.90% | 3 |
| 640 | 1,288.727 | 1,293.326 | −0.52% | 2 |
| 768 | 1,534.650 | 1,510.730 | 1.45% | 4 |
| 896 | 1,744.617 | 1,745.457 | 0.14% | 3 |

Each width uses one unmeasured warm-up followed by six randomized, alternating pairs. The timing columns give medians of each implementation. The gain column takes the median of the six separate-to-combined ratios and subtracts one. The gain can differ from a ratio of the medians.

## Shared input projections during matching

[Upstream 39d539c](https://github.com/totally-tim/qwengine-dual-sparks/commit/39d539c030f31b410e89ff6790f9814723345799) changed the shape of two FP8 projections. Our [experiment](../../check_shared_gate.py) uses the same Q4 kernel as the routed experts to compute the shared gate, activation and up projection together. This affects the input of the shared expert in the matching verifier. The earlier experiment on this page affected its output in larger blocks.

For each width from 2 to 128, the two methods produced identical BF16 bits on three synthetic inputs. That covers **12,679,680** elements. A second test checks the actual weights from all 40 layers and times those projections together. A third runs the entire target on another 128 supplied tokens after a 3,411-token prefix. Each implementation matched single-token execution on **1,334,968,320** logits over 42 measured trials and 102 active cache arrays in each trial.

| Width | 40 layers, separate → joint ms | Full model, separate → joint ms | Full model, median paired gain | Full model wins / 6 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.652 → 0.500 | 982.05 → 967.02 | 1.53% | 4 |
| 4 | 0.686 → 0.555 | 608.82 → 592.97 | 3.38% | 4 |
| 8 | 0.831 → 0.675 | 397.47 → 398.84 | 1.42% | 4 |
| 16 | 1.217 → 0.887 | 286.63 → 280.63 | 2.24% | 5 |
| 32 | 1.746 → 1.368 | 236.95 → 231.93 | 2.03% | 6 |
| 64 | 2.713 → 2.280 | 213.97 → 212.78 | 0.63% | 4 |
| 128 | 4.561 → 4.047 | 192.68 → 194.05 | −0.25% | 2 |

The [42 measured pairs](shared-gate.jsonl.gz) gave the joint projection a 24.68% median throughput gain in isolation and 1.53% over the full model. It won every isolated pair and 29 full-model pairs. At width 8 the median paired gain is positive even though the separate medians favor the original kernel. The table keeps the paired and unpaired statistics distinct.

## Does the faster projection improve HTTP generation?

The [HTTP comparison](../../check_gate_streams.py) alternates which worker runs first in eight pairs. Both use the matching profile from [3498ace](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e) and disable prompt caching. One worker also uses the joint projection for matching blocks of 2–32 positions. The test confirmed this kernel ran during warm-up. Each worker then handled six 384-token requests for code, prose and JSON with reasoning off and high, followed by two full edits of Python files with 64 and 192 records. We rotated the order of the first six tasks.

All [64 pairs of replies](shared-streams.jsonl.gz) agreed on the answer, reasoning digest, finish and token count. Each side returned 67,000 tokens including the first token of every reply. All 16 edits per profile matched the requested files. To time decode we removed the first token and the wait for first content from every stream. The whole-request columns include both.

| Requests | Pooled decode tok/s, separate → joint | Decode gain | Faster pairs / 8 | Two-sided p | Total seconds, separate → joint | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New text | 156.79 → 157.33 | +0.34% | 7 | 0.0703 | 121.869 → 121.483 | +0.32% |
| File edits | 606.98 → 608.26 | +0.21% | 4 | 1.0000 | 107.229 → 107.087 | +0.13% |
| Combined | 339.36 → 340.35 | +0.29% | 5 | 0.7266 | 229.098 → 228.569 | +0.23% |

For each pair, compare the sum of decode times for the indicated requests. The [sign test](../../summarize.py) treats a pair of worker launches as one observation. The gains divide the total time on the existing worker by the total time with the joint projection, then subtract one. For the six new-text cases, the per-reply median actually fell from 157.00 to 156.87 tokens/s. Across all requests, the joint projection saved 0.53 seconds out of 229.10. The service keeps the existing input projection. The HTTP results give little evidence of a consistent benefit from the extra code.

## Repeat the checks

Check the [output](verify_shared.py) and [input](verify_gate.py) data with standard Python. To make new measurements, use the [Studio environment](../2026-12-12-studio/) with the specified worker revision. The full verification test needs the M4 Max decode settings without external buffer overrides.

```bash
b=benchmarks/metal
python3 -IS "$b/results/2026-12-13-studio/verify_shared.py"
python3 -IS "$b/results/2026-12-13-studio/verify_gate.py"
.venv/bin/python "$b/check_shared_gate.py" --model "$CHECKPOINT"
.venv/bin/python "$b/check_shared.py" "$CHECKPOINT" --synthetic
.venv/bin/python "$b/check_shared_decode.py" "$CHECKPOINT"
```

For the HTTP test, check the saved streams against the worker source with standard Python. Extract the measured engine from Git history in a full clone. To repeat one pair, provide the pinned checkpoint and draft directories. Run trials 1 through 8 with a new output file for each. Concatenate in trial order and compress with gzip for the same check.

```bash
r=benchmarks/metal/results/2026-12-13-studio
base=$(mktemp -d)
git archive 3498ace -- metal/qwengine_mlx | tar -x -C "$base"
python3 -IS benchmarks/metal/check_gate_streams.py --candidate "$base/metal" \
  --check "$r/shared-streams.jsonl.gz"
.venv/bin/python benchmarks/metal/check_gate_streams.py --candidate "$base/metal" \
  --checkpoint "$CHECKPOINT" --draft "$DRAFT" --trial 1 --output pair-1.jsonl
```

## Two more ways to save GPU work

We also inspected two proposed changes outside the merged mlx-serve code. [PR 1710](https://github.com/ddalcu/mlx-serve/pull/1710) reuses a prepared activation across projections with the same input. [PR 1697](https://github.com/ddalcu/mlx-serve/pull/1697) schedules a gated shared expert alongside the routed experts. We tested both ideas in the [Mac ordered projection](../../expert_nine.py) on the updated engine.

**Reuse** keeps only the most recent activation and its affine sums. It requires the identical input array object within a single forward and clears that reference afterward. The worker already precomputes these sums for 16 or more positions. **Skipped sums** counts avoided computations per forward. Shorter blocks compute the sum inside the projection.

**Nine** adds tiles for the common expert to the same two GPU launches used for the selected experts. There are still eight choices per token. The extra tiles read the shared weights from the original arrays and write their results after the eight routed slots. This avoids copying weights into a larger bank. The output gate and the combination of weights use the original arithmetic. **Both** enables the two experiments together.

The [test](../../check_expert_nine.py) first compares the outputs of all 40 feed-forward layers for random BF16 inputs. A change in any bit disqualifies the combined kernel at that width. For each eligible method it then verifies whole blocks following an identical 4,101-token prefix. Every pass compares all vocabulary scores and 102 active state arrays as bytes with the original. The clock includes normalized argmax and full acceptance. It excludes cloning and predicting the guesses. Width one uses the verification harness without pipelining. Base ms uses the median time per pass. Ratios compare times within each of eight balanced rounds. Parentheses count the wins.

| Width | Different values | Base ms | Skipped sums | Reuse | Nine | Both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 9.266 | — | — | 0.991× (0/8) | — |
| 2 | 0 | 10.584 | — | — | 0.981× (0/8) | — |
| 4 | 0 | 13.810 | — | — | 0.965× (0/8) | — |
| 8 | 0 | 19.834 | — | — | 0.967× (0/8) | — |
| 16 | 0 | 30.273 | 161/565 | 1.001× (5/8) | 0.978× (0/8) | 0.979× (0/8) |
| 32 | 0 | 53.434 | 161/565 | 1.001× (6/8) | 0.973× (0/8) | 0.973× (0/8) |
| 64 | 0 | 103.911 | 161/565 | 0.997× (3/8) | 1.004× (6/8) | 1.004× (5/8) |
| 128 | 0 | 189.514 | 161/565 | 0.998× (3/8) | 0.979× (0/8) | 0.981× (0/8) |

Joining the experts preserved all **20,889,600 layer outputs** in the isolated checks. The complete blocks matched on 109,260,800 logits and 816 active state arrays across one pass over the eight widths. The combined expert launch lost all eight pairs at seven widths and won six at width 64. Reuse alone skipped 161 of 565 sum calculations per pass but changed the median paired speed by at most 0.3%. We kept both changes out of the service.

The [raw observations](expert-nine.jsonl) include exact orders, peak allocations, layer comparisons and counts of reused activations. [Local tests](../../../../metal/tests/test_expert_nine.py) include 15 widths, repeated experts, a final partial group and the change to compact routes at 64 positions.

```sh
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
python3 -IS "$b/check_expert_nine.py" --candidate metal --input "$r/expert-nine.jsonl"
out=$(mktemp -d)
PYTHONPATH="$PWD/metal" .venv/bin/python "$b/check_expert_nine.py" --checkpoint "$CHECKPOINT" > "$out/expert-nine.jsonl"
python3 -IS "$b/check_expert_nine.py" --candidate metal --input "$out/expert-nine.jsonl"
```
