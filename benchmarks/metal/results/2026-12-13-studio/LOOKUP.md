# Larger matching blocks on the Mac Studio

The [updated engine](https://github.com/kais58/qwengine-mlx/commit/183f3ed45b0f5a80d5014044563243f68deb271d) checked 18 complete file rewrites at **494 tokens/s** with the same greedy arithmetic as single-token decoding. With the fast override those rewrites reached **1,294 tokens/s**. All 18 matched the expected files in both modes. On the next 18 open-ended prompts, the matching default ran at **148 tokens/s**.

## What the speedup measures

All results use the same 64 GB M4 Max, 40-core GPU, Q4 model, pinned DFlash2 checkpoint and HTTP streaming clock as the [original experiment](../2026-12-12-studio/). The reference is [06a7e62](https://github.com/kais58/qwengine-mlx/commit/06a7e62). We built the candidate wheel from the commit above and compared every packaged Python and Metal source file with Git. Tests ran on loopback on the idle Studio with GPU embeddings, one decoder and a 32-entry prompt cache capped at 16 GiB.

A **cold edit** means the model was already loaded but none of the input tokens came from the prompt cache. If a 2,000-token file changes in one place, returning the entire file counts all 2,000 output tokens, including the unchanged lines. A **shared-file follow-up** sends the same original file again and puts an independent new instruction at the end. The worker can reuse the state from reading the common beginning. It still generates the entire answer again.

Both modes send proposals through the target model. The matching mode tiles its projections to preserve the single-token reduction order. It can check up to 128 positions when copying from the prompt and up to eight when a neural draft proposes the next tokens. The fast override can use blocks of up to 768 for copying. Larger matrix operations in that mode can change rounding and subsequent answers. [Earlier open-ended tests](../2026-12-12-studio/EXPERIMENTS.md#new-text-and-long-prompts) saw this on all 18 requests. Keep matching enabled for general use.

**Decode rate** counts completion tokens after the first, divided by time from the first nonempty event to stream termination, including usage. **Request time** starts before sending the prompt. The table uses medians and divides medians for speedups.

| Workload | Mode | Original tok/s | New tok/s | Decode gain | Original seconds | New seconds | Time gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 cold edits | Matching | 92.40 | 493.88 | 5.35× | 22.068 | 5.031 | 4.39× |
| 18 cold edits | Fast | 92.40 | 1,294.37 | 14.01× | 22.068 | 2.700 | 8.17× |
| 8 shared-file follow-ups | Matching | 92.73 | 514.29 | 5.55× | 21.365 | 3.665 | 5.83× |
| 8 shared-file follow-ups | Fast | 92.73 | 1,293.19 | 13.95× | 21.365 | 1.523 | 14.03× |
| 18 open-ended replies | Matching after fast edits | 102.33 | 148.45 | 1.45× | 3.785 | 2.687 | 1.41× |

The [matching streams](lookup-matching.jsonl.gz) and [override streams](lookup-override.jsonl.gz) contain 49,754 cold-edit completion tokens each. The six real Python files reached 497.50 and 1,165.27 tokens/s in the respective modes. The 12 generated Python files reached 493.75 and 1,331.32. Every cold edit exceeded 10× decode in fast mode, with a minimum of **10.92×**. Matching had a minimum of 5.06×. The longest gap between consecutive content events was 285 ms with matching and 557 ms with fast verification.

The shared-file test used two source files with six edits each. In this build the first two requests on each file establish the common boundary. The remaining eight requests reused 15,320 input tokens altogether. The [next worker](CACHED.md#end-of-file-checkpoints) can reuse the file from the second request onward. All 12 answers matched the original and the independent expected files. On the same worker as the 18 fast cold edits, all 18 subsequent code, prose and JSON answers matched the reference, including reasoning digests. Those requests omitted the override.

## Harder edits

Changing multiple places reduces the length of uninterrupted copies. This version learns repeated whole-identifier changes and shortens the next two long probes after an early rejection. Every proposed token still needs target approval.

| Requests | Correct | Original tok/s | Matching tok/s | Fast tok/s | Matching gain | Fast gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight multi-part tasks | 6/8 | 98.47 | 403.90 | 726.37 | 4.10× | 7.38× |
| Six paired renames | 3/6 | 100.26 | 367.26 | 578.50 | 3.66× | 5.77× |

All three builds returned exactly the same 14 files. The [eight original tasks](README.md#changes-in-several-places) include moving a function and changing fields, comments and defaults. Each additional task asks for two independent whole-word renames, including occurrences in comments and strings. Three replies differed from that rule, in `prefix_cache.py`, `test_decode_buffers.py` and `test_reasoning.py`. We kept the errors in both medians. See [original multi-part replies](changes-before.jsonl.gz) and [original paired renames and long edits](lookup-before.jsonl.gz).

## Files and long histories

| Input and request | Output | Original tok/s | Matching tok/s | Fast tok/s | Matching gain | Fast gain | Original s | Matching s | Fast s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,850 · recurrent kernel | 16,785 | 82.51 | 500.56 | 1,407.85 | 6.07× | 17.06× | 214.112 | 43.117 | 21.503 |
| 16,868 · kernel tests | 16,801 | 82.40 | 501.71 | 1,361.88 | 6.09× | 16.53× | 214.562 | 43.124 | 21.954 |
| 36,899 · cold | 3,049 | 68.50 | 517.68 | 1,292.64 | 7.56× | 18.87× | 68.123 | 27.063 | 23.460 |
| 36,899 · repeat | 3,049 | 68.86 | 518.62 | 1,348.61 | 7.53× | 19.58× | 44.365 | 5.960 | 2.365 |
| 123,948 · cold | 3,046 | 59.81 | 457.64 | 1,159.32 | 7.65× | 19.38× | 137.771 | 81.387 | 77.232 |
| 123,948 · repeat | 3,046 | 60.28 | 457.43 | 1,152.84 | 7.59× | 19.13× | 50.788 | 6.935 | 2.887 |

The two large source requests rename one symbol throughout an actual C++ or CUDA file. Each uses a different input and starts without cached tokens. The four other requests edit a 128-row Python file after a synthetic shipping ledger. For each ledger, the second request **repeats exactly the same instruction** and reuses 36,898 or 123,947 prompt tokens. All six answers match both the reference and the independent file edits. Each entry is a single run per profile.

On the largest cold input, fast verification cut the time after the first event to about 2.63 seconds. Waiting for the first event still took 74.61 seconds. This produced a 19.38× decode gain and a 1.78× gain in total time. Reusing the prompt cut total time from 50.788 to 2.887 seconds, a 17.59× gain. Peak live MLX allocations over the six requests were 46.66 GB on the original, 47.75 GB on matching and 49.15 GB on fast. These figures exclude the operating system and use decimal GB.

**How far can faster generation alone go?** Hold the measured time to the first event fixed and let every remaining output token take zero time. The largest cold request still takes at least 74.605 seconds. Its original time was 137.771 seconds, so this idealization allows at most 1.85× end to end. For a 10× gain, the first event alone would have to arrive in under 13.78 seconds. On the 36,899-token cold request the analogous upper bound is 3.23×. Faster prompt processing or a cached prefix can change both bounds.

The supported 64 GiB M4 Max can now verify greedy lookups through 131,072 tokens, counting the prompt plus the requested completion allowance. The earlier limit was 32,768. Replies under 256 tokens to prompts over 2,048 still use ordinary decoding.

## Controlled checks

* [Wide lookup blocks](lookup-blocks.jsonl.gz) agreed with single-step decoding across **113,730,560 logits and 1,020 active cache arrays**. Tests include partial commits, the 2,048-key transition and a block after 16,416 tokens. [Shorter blocks](lookup-small.jsonl.gz) and [prompt processing](lookup-prefill.jsonl.gz) also passed.
* Given 384 input tokens in advance after the same 3,411-token prefix, eight-row blocks verified 296.59 positions/s and 128-row blocks verified 541.43. Both returned the same choices and final states. This measures known-input verification. The HTTP tables include prediction failures and actual output.
* [All 24 multilingual results](lookup-prompts.jsonl.gz) matched [ordinary generation](multilingual-ordinary.jsonl.gz). Across those twelve 512-token assignments run twice, the worker's median was 127.39 versus 129.60 tokens/s for ordinary decoding. Pooling all tokens and time gave 138.58 versus 129.54. The draft predicted 4,336 of 6,212 checked rows correctly.

## Reproduce and audit

The [client instructions](../../README.md#full-file-edits) describe the overrides, extra edit cases and long histories. For the 12 shared-file requests, use `edit_suite.py --revisions .` against a matching or fast worker. We restarted with an empty prompt cache for each suite. The override check is the exception, keeping the same worker for the 18 cold edits and 18 open-ended replies. All reference files come from [7fb00d9](https://github.com/kais58/qwengine-mlx/commit/7fb00d9eee1000b95dbb3e7180fc0b872f63360d).

Run the following from a full clone with that revision. The optional second command uses a local copy of the model tokenizer to check the prompts and count the output tokens independently. It needs Transformers. Neither command loads the model weights.

```bash
report=benchmarks/metal/results/2026-12-13-studio
.venv/bin/python "$report/verify_lookup.py"
.venv/bin/python "$report/verify_lookup.py" --check-edits "$CHECKPOINT"
```
