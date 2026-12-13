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

## Repeat the checks

Check the saved data with [standard Python](verify_shared.py). To make new measurements, use the [Studio environment](../2026-12-12-studio/) with the specified worker revision. The full verification test needs the M4 Max decode settings without external buffer overrides.

```bash
b=benchmarks/metal
python3 -IS "$b/results/2026-12-13-studio/verify_shared.py"
.venv/bin/python "$b/check_shared.py" "$CHECKPOINT" --synthetic
.venv/bin/python "$b/check_shared_decode.py" "$CHECKPOINT"
```
