# Matching file edits on the M4 Max

**Matching mode reached 513.57 tokens/s** on the 18 cold edits, up from 493.88 in the [preceding build](LOOKUP.md) and 92.40 in the original. The per-request fast option repeated at **1,287.87 tokens/s**. All 18 files matched the independent edits in each mode. The next 18 open-ended replies omitted the override and reproduced the original text and reasoning digests. Those ran at 147.65 tokens/s.

## One stream on the Mac Studio

These are median HTTP rates and whole-request times on the 64 GB M4 Max. We kept the [original test setup](../2026-12-12-studio/README.md#paired-http-results) and used a wheel built from [8f05549](https://github.com/kais58/qwengine-mlx/commit/8f055490d19b00b6bd4fc5170b8df9bc34da65a4). Gains are ratios of medians. See the [matching streams](packed-matching.jsonl.gz) and [fast edits followed by matching replies](packed-override.jsonl.gz).

| Workload | Original tok/s | New tok/s | Gain | Original s | New s | Time gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold file edit, matching | 92.40 | 513.57 | 5.56× | 22.068 | 4.826 | 4.57× |
| Cold file edit, fast | 92.40 | 1,287.87 | 13.94× | 22.068 | 2.693 | 8.20× |
| Eight follow-ups, matching | 92.73 | 530.07 | 5.72× | 21.365 | 3.547 | 6.02× |
| New text, matching | 102.33 | 147.65 | 1.44× | 3.785 | 2.702 | 1.40× |

A cold edit has no cached input on an already loaded worker. Each mode produced 49,754 file tokens, including the unchanged lines. After the first event, the longest gap between events was 260 ms in matching mode and 560 ms in fast mode. All 18 fast edits exceeded 10× in decode rate, with a minimum of 10.96×. The sum of all counted tokens divided by their total decode time was 518.53 tokens/s for matching and 1,290.08 for fast.

The follow-up row uses instructions three through six on each of two files for comparability with earlier tests. A user sends the same original file, then changes only the instruction at the end. The second instruction already benefits from the [file checkpoint](CACHED.md#end-of-file-checkpoints), with median first content at 91 ms. All twelve files were correct. With [three further pairs](packed-pairs.jsonl.gz), the second edit of `recurrent.cuh` reused 16,832 prompt tokens. It started in 100 ms and finished in 31.54 seconds. The earlier matching worker without this checkpoint took 9.63 and 43.12 seconds. All six replies agreed with the control, including both incorrect renames in `summarize.py`.

Matching mode reproduced the original model's responses on all 14 [harder edits](LOOKUP.md#harder-edits), including five mistakes. The eight multi-part requests reached 440.53 tokens/s and the six paired renames reached 388.66. An independent CLI run on the larger kernel file generated 16,785 tokens at 533.3 tokens/s. Its byte content matched the requested file.

## What changed

The [matching projection](../../../../metal/qwengine_mlx/qmv.py) uses four input rows per tile when checking 16 or more positions. Complete tiles can skip their end checks. From 64 through 128 positions, [one threadgroup](../../../../metal/qwengine_mlx/compact_groups.metal) assigns the routes of each expert to groups of four. Their order can vary. Each route writes to its own original output location. The weighted reduction still sees the original expert order.

The table times 384 supplied positions after the same 3,411-token prefix. It measures target verification with all inputs known, excluding the prediction process. We shuffled the widths for each of three repetitions after warmup. The eight-row rate fell by 3% while every wider group improved. The [previous](lookup-blocks.jsonl.gz) and [current](packed-blocks.jsonl.gz) checks each compared 113,730,560 logits and 1,020 active cache arrays with single steps, including rejected suffixes. All matched. [Shorter blocks](packed-small.jsonl.gz) and [large prompt blocks](packed-prefill.jsonl.gz) also passed.

| Width | Previous positions/s | New positions/s |
| ---: | ---: | ---: |
| 8 | 296.59 | 287.73 |
| 16 | 378.47 | 400.18 |
| 24 | 427.15 | 442.87 |
| 32 | 461.28 | 473.70 |
| 64 | 507.11 | 535.52 |
| 96 | 531.99 | 562.91 |
| 128 | 541.43 | 577.11 |

## Larger matching edits

All six answers matched the [earlier files and ledger edits](LOOKUP.md#files-and-long-histories) and their expected outputs. The two repeats used exactly the same instruction and saved the prompt up to its final token. Each row is a single measurement. The cold 123,948-token request remained dominated by input processing.

| Input | Request | Original tok/s | New tok/s | Gain | First content s | Original s | New s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,850 | Recurrent kernel | 82.51 | 533.14 | 6.46× | 9.584 | 214.112 | 41.066 |
| 16,868 | Kernel tests | 82.40 | 533.49 | 6.47× | 9.631 | 214.562 | 41.122 |
| 36,899 | Cold | 68.50 | 549.48 | 8.02× | 21.140 | 68.123 | 26.687 |
| 36,899 | Repeat | 68.86 | 550.42 | 7.99× | 0.087 | 44.365 | 5.625 |
| 123,948 | Cold | 59.81 | 482.81 | 8.07× | 74.640 | 137.771 | 80.947 |
| 123,948 | Repeat | 60.28 | 483.32 | 8.02× | 0.274 | 50.788 | 6.574 |

## Check the data

Repeat the [file suites](../../README.md#full-file-edits), [longer workloads](../../README.md#larger-files-and-long-histories) and [controlled block tests](../../README.md#matching-verification-across-long-copies) on fresh workers. The [verifier](verify_lookup.py) checks both the earlier and current builds against the original requests. Run it from the repository root in a full clone. The second command uses the target tokenizer to recheck input and output lengths.

```bash
r=benchmarks/metal/results/2026-12-13-studio
.venv/bin/python "$r/verify_lookup.py"
.venv/bin/python "$r/verify_lookup.py" --check-edits "$CHECKPOINT"
```
