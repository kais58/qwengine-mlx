# Sampling on copied files and retaining partial guesses

On a loaded M4 Max with the prompt cache disabled, median generation speed rose from **870.21 to 1,312.60 tokens/s** across five sampling settings. Median time for the whole request fell from **5.27 to 4.10 seconds**. Both workers returned **39 of 40** correct files. The error moved from one request to another. In each case the model wrote `SURVEYS` where the instruction called for `SURVEY`.

These are fast-mode trials at temperature 0.7. For day-to-day use with reproducible greedy output, keep the [matching profile](RELEASE.md#what-to-use) and temperature zero. The [upstream change](https://github.com/totally-tim/qwengine-dual-sparks/commit/630edb892e1130310427a0a0081b125dde2682bc) suggested two separate ways to save work. The first reduces vocabulary sorting when a proposal almost certainly reproduces the input. The second reduces the cost of retaining state after a partial match.

## Five sampling settings

Each row uses the same four requests, two renames and two value updates in [generated Python files](../../edit_suite.py). Every reply returns the whole file, including unchanged lines. We compared [the earlier build](https://github.com/kais58/qwengine-mlx/commit/3fba9dc17220579bf64291532a6448c9c3ed6cc3) with [the new one](https://github.com/kais58/qwengine-mlx/commit/f8d0699bcccdc05ccae58d7edcc03e66b7e2da55). Both workers loaded the same 4-bit target and 8-bit draft, with `--match-greedy --prompt-lookup 768`. The client opted into fast verification on these edits. Each restarted worker received twenty requests after warm-up.

The order was [earlier](filters-previous-a.jsonl.gz), [new](filters-new-a.jsonl.gz), [new](filters-new-b.jsonl.gz), [earlier](filters-previous-b.jsonl.gz). A separate [original run](filters-original.jsonl.gz) used the ordinary worker at [06a7e62](https://github.com/kais58/qwengine-mlx/commit/06a7e62) with the same model and sampling settings. That worker ignores the fast option. The original column contains four observations per row, the other two columns eight each. Rates are medians of completion tokens minus one divided by the interval from first nonempty stream event through stream termination. We include incorrect files.

| Top p | Top k | Min p | Original tok/s | Earlier tok/s | New tok/s | Files correct, original / earlier / new |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.95 | 0 | 0 | 88.41 | 1,289.33 | 1,328.46 | 4 / 7 / 8 |
| 0.95 | 20 | 0 | 87.43 | 856.16 | 1,288.56 | 4 / 8 / 7 |
| 0.95 | 20 | 0.05 | 87.29 | 808.40 | 1,326.18 | 4 / 8 / 8 |
| 1 | 20 | 0.05 | 89.04 | 888.74 | 1,342.76 | 4 / 8 / 8 |
| 1 | 1 | 0 | 89.06 | 868.82 | 1,342.88 | 4 / 8 / 8 |
| All | — | — | **88.41** | **870.21** | **1,312.60** | **20 / 39 / 39** |

The original took 36.36 seconds per request at the median. Comparing each new run with that one original run gives **14.85× for decode** and **8.86× for the whole request** across all observations. All 39 correct replies were identical to their original counterparts. Their smallest individual decode gain was 14.45×. The longest pause between nonempty events increased from 30 to 545 ms. This small set of sampled files cannot establish a change in error probability.

Top p alone already used wide verification on the earlier build. For the other four rows, the old worker reduced the maximum block width to 128. The [new sampler](../../../../metal/qwengine_mlx/speculative.py) can process 768 positions when it can identify rows with only one possible token. Ties and uncertain cases go to MLX-LM. The overall rate pooled across tokens and time went from 914.62 to 1,322.05 tokens/s. The median wait for first content was 1.77 and 1.78 seconds respectively.

### Checking the shortcut

A [separate worker](../../audit_filters.py) applied the actual MLX-LM filters to **every row** seen by the shortcut. The observer counted how often just one token survived and compared its ID with the token selected directly. This measures agreement on the same scores, including speculative positions that may subsequently be rejected.

| Top p / top k / min p | Rows checked | Single survivor | Skipped sort | Wrong skips |
| --- | ---: | ---: | ---: | ---: |
| 0.95 / 0 / 0 | 12,264 | 12,254 | 12,250 | 0 |
| 0.95 / 20 / 0 | 12,264 | 12,254 | 12,250 | 0 |
| 0.95 / 20 / 0.05 | 12,264 | 12,255 | 12,250 | 0 |
| 1 / 20 / 0.05 | 12,414 | 12,401 | 12,401 | 0 |
| 1 / 1 / 0 | 12,264 | 12,264 | 12,264 | 0 |
| Total | 61,470 | 61,428 | 61,415 | 0 |

[All 105 blocks](filters-audit.jsonl.gz) used 248,320 scores per row. The sampler retained the standard path on 55 rows, including 13 that turned out to have a single survivor. The audit covers eligible blocks of at least 32 rows. [Nineteen of the 20 files](filters-audited.jsonl.gz) were correct on this extra run. It was excluded from timings. Sampling can consume random draws in a different order and fast mode can change the underlying scores. Matching the sole allowed choice on a row does not imply identical sampled replies.

## Retaining state after a partial match

When the model accepts the first part of a block, the [Metal kernel](../../../../metal/qwengine_mlx/delta_fold.metal) rebuilds the recurrent state for that part without regenerating discarded query outputs. The [replay](../../check_fold.py) starts after the same 3,411 input tokens with projected inputs available. It covers all 30 recurrent layers and their convolution windows. In [all 15 comparisons](fold-replays.jsonl.gz), the 60 active arrays agreed byte for byte. Each duration below is a median of 12 runs with alternating order.

| Proposed width | Positions kept | Standard ms | State only ms | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 0.757 | 0.593 | 1.28× |
| 8 | 7 | 0.861 | 0.640 | 1.35× |
| 128 | 63 | 2.138 | 1.432 | 1.49× |
| 128 | 127 | 3.656 | 2.392 | 1.53× |
| 768 | 64 | 2.176 | 1.377 | 1.58× |
| 768 | 767 | 19.084 | 12.674 | 1.51× |

The savings apply only when rebuilding a partially accepted block. The full target pass still has to run. [Twenty-two whole-model checks](fold-blocks.jsonl.gz) also matched all 129,623,040 compared logits and all 2,244 active state arrays.

## Temperature zero

The same candidate repeated the [earlier HTTP comparison](RELEASE.md#one-client-over-http). [Default mode](fold-matching.jsonl.gz) and the [fast override](fold-override.jsonl.gz) used different verification widths. The 18 new-text requests followed the fast edits on one worker and omitted the override. Every entry below reproduced the original replies, including the reasoning digests. Each row reports a median.

| Requests | Original tok/s | Candidate tok/s | Decode gain | Original s | Candidate s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 18 cold edits, default | 92.40 | 544.63 | 5.89× | 22.068 | 4.794 |
| 18 cold edits, fast | 92.40 | 1,289.51 | 13.96× | 22.068 | 2.696 |
| 8 shared-file follow-ups, default | 92.73 | 551.26 | 5.95× | 21.365 | 3.486 |
| 8 shared-file follow-ups, fast | 92.73 | 1,299.45 | 14.01× | 21.365 | 1.544 |
| 18 new replies, default | 102.33 | 149.99 | 1.47× | 3.785 | 2.679 |

A cold edit has no cached input. A shared-file follow-up changes the instruction at the end of the same original file. All 18 cold rewrites and all 12 shared-file rewrites were correct in both modes. The follow-up rows use the last four of six requests on each file.

Both modes reproduced the five mistakes on 14 harder changes. On [three other pairs in matching mode](fold-pairs-matching.jsonl.gz) and [in fast mode](fold-pairs-override.jsonl.gz), both reproduced the two mistakes in `summarize.py`. Both returned the six expected long-file or ledger edits. With 123,948 input tokens and an empty cache, fast decode reached 1,156.22 tokens/s. The request took 77.234 seconds, including 74.600 seconds before first content.

[Twenty-four separate assignments](fold-prompts.jsonl.gz) include Japanese, Bengali and Arabic. All 24 replies matched ordinary greedy output. The median rate was 128.13 tokens/s compared with 129.60 for ordinary generation. Pooling all tokens and times gave 140.06 compared with 129.54. The HTTP figures above use different prompts and a different clock. The command-line check reproduced the 16,785-token recurrent file at 564.3 tokens/s. All 150 tests at the measured revision passed on the Studio. The cancellation check also confirmed an older scan finished after its short interrupting request was cancelled.

## Recheck the results

Use the [benchmark environment](../../README.md) and a full clone. The optional tokenizer argument checks the lengths of the reconstructed prompts and encoded files against worker usage. The checker does not load model weights.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
.venv/bin/python "$r/verify_update.py" --check-edits "$CHECKPOINT"
```

To repeat the GPU tests, set `PYTHONPATH` to the `metal` directory of the tested revision. Run the client from this checkout once per fresh worker. Use the same local target and draft as in the [original study](../2026-12-12-studio/). The command for an observed worker includes the output file before the server options.

```bash
.venv/bin/python "$b/check_fold.py" "$CHECKPOINT"
.venv/bin/python "$b/check_blocks.py" "$CHECKPOINT"
.venv/bin/python "$b/check_blocks.py" "$CHECKPOINT" --wide
.venv/bin/python "$b/audit_filters.py" audit.jsonl --host 127.0.0.1 --port 8080 \
  --model-dir "$CHECKPOINT" --ple gpu --prompt-cache-entries 0 --prompt-cache-mib 0 \
  --match-greedy --prompt-lookup 768 --dflash-dir "$DRAFT"
```

From a second shell run `.venv/bin/python benchmarks/metal/edit_suite.py --filtered-copies --output sampled.jsonl`. For timing, replace `.venv/bin/python "$b/audit_filters.py" audit.jsonl` with `.venv/bin/qwengine-serve`. On the original worker also drop the final line of server options. Give each run a new output file.
