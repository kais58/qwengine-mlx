# Which Metal changes helped the M4 Max?

A [separate shared expert test](SHARED.md) found a 25% gain on an isolated projection and a 0.51% gain over three consecutive verification blocks.

The same 4-bit weights feed several different operations. When a prompt spans hundreds of tokens, many of them can use the same expert. When the worker checks a handful of guesses, each expert might see just one or two rows. Both cases benefit from skipping unused rows before processing any weights.

All timings below come from the [same Mac Studio](../2026-12-12-studio/). They exclude model loading and first compilation. The paired full-model tests use identical inputs for both variants, warm up each width once, randomize the width order and alternate which variant goes first for six measured pairs. Rates divide the number of supplied positions by the median elapsed time at that width. Gains are medians of the six ratios of earlier time to later time. These are **positions processed per second**. An actual request also spends time predicting tokens, correcting mistakes and sending the result.

## Preparing prompts and checking long proposals

The [new expert kernel](https://github.com/kais58/qwengine-mlx/commit/b9db83f7441f6942ebf9858a647e6528077312cd) groups up to 16 rows for one expert and runs just the first eight when possible. The previous worker always ran eight rows for widths through 384 and 16 above that. In [30 paired tests](adaptive-prefill.jsonl.gz) the new version won all 30. The median speedup was **2.51%**.

| Positions per step | Steps | Work | Earlier positions/s | New positions/s | Median gain |
| ---: | ---: | --- | ---: | ---: | ---: |
| 128 | 6 | Score output | 1,208.61 | 1,227.55 | 1.57% |
| 256 | 4 | Read prompt | 1,542.42 | 1,597.45 | 3.60% |
| 512 | 4 | Score output | 1,495.62 | 1,548.58 | 3.54% |
| 768 | 4 | Score output | 1,531.30 | 1,570.07 | 2.54% |
| 1,024 | 3 | Read prompt | 1,779.49 | 1,820.34 | 2.31% |

The [test](../../check_prefill.py) starts a fresh state each time. The scoring cases choose a token from the full vocabulary at every position and commit entire blocks. The prompt cases evaluate hidden states and caches without the vocabulary projection. The paired runs compared every output and 102 active state arrays. A separate comparison against ordinary MLX expert projections at eight widths from 128 to 1,024 found zero differences in **904,629,760 logits** and in all active state arrays. All 40 layers took the grouped path.

## Keeping the same greedy decision

For the matching path through 128 positions we changed three parts of the projection.

1. [Unpack 4-bit fields](https://github.com/kais58/qwengine-mlx/commit/387683bb43688a274366dd5c95ff3c317d43300a) on eligible wide inputs with constant masks and exact powers of two. The largest masked field, 61,440, has four significant bits. It fits exactly in half precision, as does the smallest multiplier, 2⁻¹². The [projection tests](../../../../metal/tests/test_ordered.py) exercise all 65,536 packed halfwords.
2. [Reduce eight outputs together](https://github.com/kais58/qwengine-mlx/commit/8daf7ea9405fe42740cd3bba03aecbe096550a6f) on tested M4 devices. The kernel preserves the order of additions within each result, including cancellations. This follows [upstream 870bdaf](https://github.com/totally-tim/qwengine-dual-sparks/commit/870bdaf10bd98a7d3d91f73a0e93a5b0016b4748).
3. [Count active rows once](https://github.com/kais58/qwengine-mlx/commit/056479fcd9bbf6754966dba08008d06dc2e7daf9) before the inner loop. In a routed group with space for four rows, this lets the compiler emit the right calculation for one, two, three or four rows.

For each timing, the [client](../../check_blocks.py) restores the same 3,411-token prefix before starting the clock. It supplies 384 positions in blocks of 8–128, or 840 positions in blocks of 2–8. Both series check each prediction and the complete active state against width eight. The supplied sequence is fixed input and can differ from the model’s prediction. The [separate sweep](LIMITS.md) follows the actual greedy output.

The [first two changes together](fields-pairs.jsonl.gz) won 40 of 42 pairs with a median speedup of 7.58%. At width 128, the median rate went from 600.02 to 640.71 positions/s. [Changing only the reduction](fields-stripes.jsonl.gz) won 36 of 42 pairs with a median speedup of 2.57%. The [separate correctness check](fields-blocks.jsonl.gz) covered 22 full and partial commits, including crossings into sparse attention and discarded suffixes. All 129,623,040 retained logits and 2,244 active state arrays matched single-token execution.

With [all three changes](adaptive-lookup.jsonl.gz) every pair improved. Compared with the initial kernel at [3fba9dc](https://github.com/kais58/qwengine-mlx/commit/3fba9dc17220579bf64291532a6448c9c3ed6cc3) the median gain across 42 pairs was **9.29%**. The ten wide correctness checks matched all 113,730,560 retained logits.

| Width | Initial positions/s | All three positions/s | Median paired gain |
| ---: | ---: | ---: | ---: |
| 8 | 305.72 | 315.44 | 3.15% |
| 16 | 403.34 | 438.74 | 8.87% |
| 24 | 455.76 | 503.80 | 10.43% |
| 32 | 488.04 | 541.99 | 11.10% |
| 64 | 552.38 | 598.49 | 8.41% |
| 96 | 582.63 | 638.61 | 9.31% |
| 128 | 583.92 | 646.39 | 9.89% |

Each comparison gets a fresh baseline. The timing for the same kernel can vary between runs, so subtracting percentages across experiments does not isolate a change.

### Effect of counting active rows

In the [direct comparison](adaptive-verification.jsonl.gz) with the first two changes already present, selecting active rows in advance won **36 of 42** pairs across the 8–128 range and **31 of 42** pairs across the 2–8 range. The median paired gains were 1.35% and 1.04%. The remaining twelve boundary checks matched all 15,892,480 retained logits. Together with the wide cases, that covers the same 22 full and partial commits as the earlier build.

| Draft width | Earlier positions/s | New positions/s | Wins out of six |
| ---: | ---: | ---: | ---: |
| 2 | 104.62 | 105.38 | 4 |
| 3 | 156.37 | 156.53 | 3 |
| 4 | 205.22 | 206.79 | 6 |
| 5 | 226.45 | 226.13 | 1 |
| 6 | 255.65 | 258.36 | 6 |
| 7 | 284.09 | 286.89 | 6 |
| 8 | 314.27 | 317.87 | 5 |

Width five lost five pairs. In the wider series the 96-position rate also fell slightly, from 619.75 to 617.68 positions/s by median duration. The paired time ratio at that width improved by 0.90% because the ordering of the individual measurements differs. Most of the gain on wide blocks came from the first two changes.

## Three smaller experiments

The [component test](../../check_shortcuts.py) uses the real model weights and fixed synthetic BF16 inputs. All returned arrays matched in every comparison. The [observations](fields-shortcuts.jsonl.gz) record 12 alternating pairs per width. These measurements isolate operations, so the percentages cannot be added to the full-model results.

| Alternative | Widths tested | Wins | Outcome |
| --- | ---: | ---: | --- |
| Compute only index keys while attention is dense | 7 | 83/84 | Keep for eligible projections through 2,048 positions |
| Compute the shared expert on another GPU stream | 8 | 26/96 | Keep the single stream |
| Pack expert weights in 16-channel by 128-input tiles | 10 | 8/120 | Keep the row layout |

- Across ten index layers the median fell from 483 to 450 microseconds for a single row and from 1,143 to 640 microseconds for 128 rows. A wide, ordinary prefill retains the full projection because changing its shape can change the stored keys. See [upstream b1f2895](https://github.com/totally-tim/qwengine-dual-sparks/commit/b1f289556330d9ae4ae5e1a2dc5f15b97e6743fc).
- The extra stream raised the median from 1.088 to 1.420 ms for one row over ten expert layers. It helped at width 64, with a median improvement of 1.74%, and made almost no difference at 128.
- The [alternate packing](https://github.com/totally-tim/qwengine-dual-sparks/commit/fc5f34ebf7b93868927312a7b85dcf82e9f474ca) lost at every width by median elapsed time, even excluding conversion. This comparison uses one layer and repeats its projections up to 16 times for narrow inputs.

## Recheck the results

Run the [saved-data checker](verify_adaptive.py) from a full checkout with the [benchmark environment](../../README.md). The verifier checks kernel digests, input and output dimensions, state counts, trial order and timings.

```bash
b=benchmarks/metal
.venv/bin/python "$b/results/2026-12-13-studio/verify_adaptive.py"
```

For a fresh test, use a separate checkout at `d13702b` for the first two changes and at `056479f` for all three. In each, install the corresponding engine and run the relevant commands below. Use a trusted checkout, since the comparison compiles the supplied Metal source.

```bash
tmp="$(mktemp -d)"
k=metal/qwengine_mlx
git show 3fba9dc:$k/verify_qmv.metal > "$tmp/initial.metal"
git show 387683b:$k/verify_qmv.metal > "$tmp/masked.metal"
git show 8daf7ea:$k/verify_qmv.metal > "$tmp/reduced.metal"
git show 8daf7ea:$k/expert_qmm.metal > "$tmp/fixed.metal"
py=.venv/bin/python
b=benchmarks/metal

# Both checkouts
"$py" "$b/check_blocks.py" "$CHECKPOINT" --wide --time --previous-qmv "$tmp/initial.metal"

# d13702b
"$py" "$b/check_blocks.py" "$CHECKPOINT"
"$py" "$b/check_blocks.py" "$CHECKPOINT" --wide --time --previous-qmv "$tmp/masked.metal"
"$py" "$b/check_shortcuts.py" "$CHECKPOINT"

# 056479f
"$py" "$b/check_blocks.py" "$CHECKPOINT" --time --draft-time --previous-qmv "$tmp/reduced.metal"
"$py" "$b/check_prefill.py" "$CHECKPOINT" --previous-qmm "$tmp/fixed.metal"
```
