# What got faster on the M4 Max

A single stream crossed 10× on files the model could mostly copy from its prompt. **Open-ended generation did not reach 10×.** The first table separates the two. Each row compares the same requests and checkpoint with the previous server. The timing includes the first token in the wall columns only.

| Single-stream workload | Identical | Before tok/s | After tok/s | Gain | Before s | After s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold file edits, fast | 18/18 | 92.40 | 1,194.82 | 12.93× | 22.068 | 2.780 | 7.94× |
| Independent edits of a cached original, fast | 8/8 | 92.73 | 1,264.02 | 13.63× | 21.365 | 1.566 | 13.64× |
| New text, ordinary kernels | 18/18 | 102.33 | 129.88 | 1.27× | 3.785 | 2.975 | 1.27× |
| New text, matching greedy | 18/18 | 102.33 | 145.57 | 1.42× | 3.785 | 2.743 | 1.38× |
| New text, fast verification | 0/18 | 102.33 | 185.77 | 1.82× | 3.785 | 2.126 | 1.78× |
| Larger contexts, automatic fallback | 6/6 | 83.16 | 108.44 | 1.30× | 3.213 | 2.593 | 1.24× |

Every cold edit matched the expected file. **18 of 18** were at least 10× faster during generation. The smallest gain was 10.52×. These were long edits with little new text. Reading the input still took a median 1.21 s before the first response. The eight follow-ups in the second row reuse cached prefixes.

The short open-ended target was **1,023.33 tokens/s**. The fastest profile changed the greedy answer or reasoning on 18 of 18 runs and missed one long prose instruction. The matching profile preserved the text, reasoning hashes and counts on the 18 short runs and seven longer runs. Use `"match_greedy":true` with zero temperature when this matters. Use `"speculative":false` to run ordinary decoding.

[Check the measurements](verify_results.py) · [What can be proved](LIMITS.md) · [Upstream changes](#changes-taken-from-upstream) · [Reproduction commands](#reproducing-or-checking-the-results)

## How to read the numbers

The reference is [06a7e62](https://github.com/kais58/qwengine-mlx/commit/06a7e6215fb47967278319009af75f879f9f3d70), with the same inference code as [7fb00d9](https://github.com/kais58/qwengine-mlx/commit/7fb00d9eee1000b95dbb3e7180fc0b872f63360d). The rename changed links and installation paths. The main candidate is [ba3bdbb](https://github.com/kais58/qwengine-mlx/commit/ba3bdbb912e0cd3b8972759467163aad3e97c66d). A Mac Studio with M4 Max, 40 GPU cores and 64 GB unified memory ran both on macOS 27.2.1. The software was arm64 Python 3.12, MLX 0.32.5 and [MLX-LM 7b35ab5](https://github.com/ml-explore/mlx-lm/commit/7b35ab57159442082a64f0a8282ea61b4940cd17).

Both used the same [4-bit group-64 target](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f), GPU-resident PLE, one active decoder, a 131,072-token context, 1,024-token prefill chunks and a 32-entry prompt cache limited to 16 GiB. The combined profile adds `--prompt-lookup 768` and the pinned [DFlash2 model](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8). The draft uses 8-bit projections and shares the target’s packed 4-bit head across all 248,320 vocabulary rows. The draft scores 16 candidates per position conditioned on the preceding candidate. The target chooses each accepted output. A proposal never enters the response simply because it appeared in the input.

* **Decode tokens/s** is `(completion_tokens − 1) / (end − first_nonempty_event)`. The client times through the SSE terminator, including stop and usage. Empty deltas and roles do not start the clock. Reasoning counts toward output. It is hashed separately on matched prompts. The client measures tokens using the server's usage, never the number of HTTP chunks.
* **Whole request** runs from submission to the end of the HTTP stream, including prompt processing. Model loading and warm-up requests are excluded. **Cold** means zero reported prompt-cache hits on an already loaded worker. **Pooled** divides the counted tokens by the sum of the corresponding times. Each speedup compares medians over matched cases. No benchmark adds together parallel clients' tokens to claim a faster single stream.
* Each HTTP case has a stable name, relative monotonic timestamps, completion limit, effort, finish reason and usage. Paired tests require equal prompt and completion counts. Failed or incomplete streams fail comparison. The edit check also reconstructs each file, re-renders its prompt, re-encodes the entire response, adds the terminal token and checks the first delta length against the first token. The expected file comes from the fixture, independently of the server. No serving code consults the benchmark cases, saved responses or hashes.
* The timed requests use loopback on the Studio with one model worker running at a time. The separately labeled service check goes through the usual proxy. All inputs published here are synthetic prompts or public source files. Reply IDs and tool call IDs are checked transiently. No authentication headers or hidden reasoning text are stored in the published responses.

## Editing files

The [edit generator](../../edit_suite.py) asks for the entire file after a small change. Cold requests put the instruction first and supply the file in the same message. For example, rename `row_ids` to `ngram_rows` in the definition and the call. Six files came from the original engine revision. For generated data, two edits at two table sizes used three different seeds each. All 18 requests started on a loaded worker with zero cached prompt tokens.

The independent follow-ups put the file first and the instruction last. We made six different edits to each of two files. Every edit started from the original. After two setup requests per file, the candidate reused 1,493 tokens for `backend.py` and 2,337 for `download_model.py`. That accounts for 98–99% of each follow-up prompt. The reference reported zero cached tokens on the same requests.

All unchanged lines count toward generated tokens. The copy proposal lets the target check many of those lines together. The separate prefix cache reduces time to read the input. Writing a new feature or returning only a patch presents a different workload.

| Single-stream workload | Identical | Before tok/s | After tok/s | Gain | Before s | After s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source files | 6/6 | 92.87 | 1,053.51 | 11.34× | 21.362 | 2.719 | 7.86× |
| 64 generated rows | 6/6 | 93.55 | 1,164.88 | 12.45× | 17.607 | 2.320 | 7.59× |
| 192 generated rows | 6/6 | 90.37 | 1,306.45 | 14.46× | 53.001 | 6.155 | 8.61× |
| Source, repeated prompts | 12/12 | 92.82 | 1,087.60 | 11.72× | 20.155 | 1.626 | 12.40× |
| Edits with instructions last, all | 12/12 | 92.73 | 1,262.09 | 13.61× | 21.365 | 1.832 | 11.66× |
| First two per file | 4/4 | 92.73 | 1,238.95 | 13.36× | 21.380 | 2.664 | 8.03× |
| Four further changes per file | 8/8 | 92.73 | 1,264.02 | 13.63× | 21.365 | 1.566 | 13.64× |

The [old](edits-before.jsonl.gz) and [new](edits-verified.jsonl.gz) streams contain all 42 responses per build. The final two rows break down the 12 requests with the instruction at the end. The first table counts only new source prompts and generated edits as cold.

| Source from 7fb00d9 | Output tokens | Before tok/s | After tok/s | Gain | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| backend.py | 1441 | 94.34 | 1,081.43 | 11.46× | 7.31× |
| chat.py | 1213 | 96.20 | 1,021.97 | 10.62× | 6.79× |
| cli.py | 1115 | 97.49 | 1,025.60 | 10.52× | 6.73× |
| download_model.py | 2283 | 91.41 | 1,254.93 | 13.73× | 8.23× |
| suite.py | 4612 | 90.12 | 1,299.46 | 14.42× | 8.62× |
| summarize.py | 2621 | 90.88 | 1,001.09 | 11.02× | 7.30× |

Cold pooled decode rose from 91.42 to 1,235.10 tokens/s. The longest gap between nonempty events rose from 0.039 to 0.569 s. Large verified copies return in bursts. Use a smaller `--prompt-lookup` width if frequent updates matter more than completion time.

### Cost of preserving greedy answers on edits

With `--match-greedy`, the target scores up to eight rows per pass using its single-token arithmetic. The [30 matching runs](edits-precision.jsonl.gz) use the same 18 cold prompts and 12 independent revisions. The four setup requests are excluded from the cached follow-ups in this table.

| Single-stream workload | Identical | Before tok/s | After tok/s | Gain | Before s | After s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold, matching | 18/18 | 92.40 | 268.69 | 2.91× | 22.068 | 8.238 | 2.68× |
| Cold, fast | 18/18 | 92.40 | 1,194.82 | 12.93× | 22.068 | 2.780 | 7.94× |
| Cached original, matching | 8/8 | 92.73 | 275.87 | 2.98× | 21.365 | 6.788 | 3.15× |
| Cached original, fast | 8/8 | 92.73 | 1,264.02 | 13.63× | 21.365 | 1.566 | 13.64× |

### Check through the usual service

This check used [f10798b](https://github.com/kais58/qwengine-mlx/commit/f10798b3d257b3e2ab15e0fced248d98603b486b) with `--match-greedy --prompt-lookup 768` and the same draft. The build includes the short-block and prefill changes made after ba3bdbb. A request with `"match_greedy":false` selects fast verification for that request.

The [original](live-before.jsonl.gz), [new default](live-precision.jsonl.gz) and [fast override](live-after.jsonl.gz) used the usual model alias and the same proxy. They ran three open-ended prompts and a seeded update to a 128-row Python file. Each edit started with an empty prompt cache for that file. This single edit is separate from the 18-pair comparison. Two other aliases and 18 tool prompts were also tested with each launch. The tool calls use the server default. [Two further requests](live-restored.jsonl.gz) after the override reproduced both original responses. The fast override changed all three open-ended responses.

| Single-stream workload | Identical | Before tok/s | After tok/s | Gain | Before s | After s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Update, default | 1/1 | 90.78 | 285.69 | 3.15× | 35.601 | 12.461 | 2.86× |
| Update, fast override | 1/1 | 90.78 | 1,289.53 | 14.20× | 35.601 | 4.168 | 8.54× |
| Three prompts, default | 3/3 | 102.51 | 169.73 | 1.66× | 3.902 | 2.389 | 1.63× |
| Three prompts, fast override | 0/3 | 102.51 | 200.31 | 1.95× | 3.902 | 2.037 | 1.92× |

## New text and long prompts

The open-ended comparison uses the same [three assignments](../../suite.py) with reasoning off and high. We repeated each three times, for 384 output tokens each. The high setting allows 96 thinking tokens. The overall median uses the 18 streams. The four sources are the [reference](before.jsonl.gz), [ordinary kernels](ordinary.jsonl.gz), [matching verification](precision.jsonl.gz) and [fast verification](verified.jsonl.gz).

| Task | Before tok/s | Ordinary tok/s | Matching tok/s | Fast tok/s | Fast wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| code · high | 102.35 | 129.80 | 124.47 | 170.23 | 2.271 |
| code · off | 102.40 | 129.98 | 167.94 | 199.98 | 1.937 |
| json · high | 102.18 | 129.94 | 185.20 | 230.96 | 1.678 |
| json · off | 102.11 | 129.83 | 214.52 | 265.98 | 1.460 |
| prose · high | 102.31 | 129.96 | 119.93 | 118.56 | 3.262 |
| prose · off | 102.35 | 129.87 | 124.10 | 122.24 | 3.154 |

Pooled rates were 102.13, 129.86, 148.24 and 168.71 tokens/s, in the same order. The [switch test](switch.jsonl.gz) repeats six tasks with automatic verification, then speculation disabled, then automatic verification again. The two automatic sets reproduce the fast outputs. Disabling proposals reproduces all six original outputs.

### Context length

These streams requested 128 tokens. The one-token difference from each case label comes from prompt rendering. A second pass over the same prompt reuses all but the last token. The worker avoids speculative blocks for small replies to long prompts. These gains come from the underlying kernels and prompt handling.

| Prompt tokens | Cache | Before tok/s | After tok/s | First before s | First after s | After wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4097 | cold | 91.25 | 121.19 | 2.636 | 2.467 | 3.515 |
| 4097 | warm | 91.54 | 120.66 | 0.044 | 0.030 | 1.083 |
| 32011 | cold | 83.55 | 108.31 | 20.329 | 18.747 | 19.920 |
| 32011 | warm | 82.78 | 108.57 | 0.099 | 0.099 | 1.269 |
| 127869 | cold | 62.00 | 91.33 | 89.952 | 79.296 | 80.687 |
| 127869 | warm | 60.63 | 91.73 | 0.303 | 0.285 | 1.670 |

### Longer answers and instruction following

| Run | Before tokens | Fast tokens | Before s | Fast s | Matching s |
| --- | ---: | ---: | ---: | ---: | ---: |
| code · off | 8172 | 6540 | 88.17 | 32.32 | 46.15 |
| prose · off | 1695 | 1678 | 16.88 | 13.50 | 13.59 |
| json · off | 2382 | 2386 | 24.27 | 10.47 | 13.11 |
| code · high | 8192 | 8192 | 88.29 | 45.97 | 50.71 |
| prose · high | 3939 | 4967 | 41.34 | 41.73 | 32.75 |
| json · high | 3533 | 3978 | 36.93 | 16.52 | 18.95 |
| extended · code · high | 8596 | 8294 | 92.77 | 46.82 | 53.61 |

The [matching](complete-precision.jsonl.gz) profile reproduced every [original](complete-before.jsonl.gz) answer, including the [extended run](extended-precision.jsonl.gz). The seven runs totaled **36,509 tokens**. Their combined time fell from 388.64 s to 228.87 s and median decode rose from 95.51 to 161.82 tokens/s.

The [fast profile](complete-verified.jsonl.gz) produced different lengths. Its high-effort prose gave **16 paragraphs when asked for eight**. Original and matching runs returned eight. Each high-effort code answer hit the 8,192-token allowance, then stopped naturally with 16,384 available. The longer runs include the earlier prefix and are counted separately. Generated Python parsed and contained tests. All three profiles enclosed JSON in Markdown fences despite the request for a bare array. Each response contained all 80 records after removing the fence. These checks do not establish that generated programs work or that every instruction was followed.

## Numerical checks

Verifying a batch can change the floating-point reduction order. A near-tie at one position can alter everything after it. The fast path accepts the block target's own choices. In matching mode the short Q4 products use the same reductions as single-vector MLX. The final greedy step also subtracts the BF16 log normalizer, which can create ties.

* The [single-row audit](../../trace_decode.py) scores the actual token at each prefix one position at a time. The [ordinary](ordinary-audit.json) and [matching](precision-audit.json) streams each agree at **2,304 / 2,304** positions. The [fast stream](verified-audit.json) agrees at 2,218, with 7 ties among its disagreements. Replaying the accepted prefixes at the **original block widths** reproduced all choices on both profiles.
* The [boundary check](blocks.json) compared 15,892,480 logits and 1,224 active state arrays after complete and partial blocks. All matched the single-token computation. The matching trace also selected the same 737,280 expert IDs as ordinary execution on kept rows.
* Short and long text checks compare the answer, reasoning digest, finish and usage. They are finite tests on the pinned model and software. They give no universal guarantee across checkpoints, devices or future kernels.

### Adaptive greedy verification

The [original nine upstream assignments](../../check_greedy.py) selected with `--legacy-nine` demand 512 tokens each. Four trial numbers change the assignment identifiers. We disable the prompt cache, count target calls and keep the entire text. Each response must account for all 511 tokens after the first as a target step or a checked prediction. These are worker timings with instrumentation. Their prompts and clocks differ from the HTTP comparison.

| Trial | Ordinary tok/s | Fast tok/s | Matching tok/s | Fast same | Matching same |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 128.82 | 153.07 | 154.86 | 0/9 | 9/9 |
| 2 | 128.48 | 157.19 | 144.78 | 0/9 | 9/9 |

| Trial | Ordinary tok/s | Fixed matching tok/s | Adaptive matching tok/s | Fixed same | Adaptive same |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 128.90 | 139.95 | 161.90 | 9/9 | 9/9 |
| 4 | 129.33 | 125.76 | 141.59 | 9/9 | 9/9 |

Trials 3 and 4 follow the tuning experiments on 1 and 2. They reuse the same types of assignments. One trial ran [fixed width](hold-fixed.jsonl.gz) before [adaptive](hold-adaptive.jsonl.gz) and the other ran them in reverse, both after [ordinary](hold-ordinary.jsonl.gz). Adaptive verification beat fixed verification on 18/18 and ordinary on 11/18. Pooled rate rose from 134.65 to 145.48 tokens/s. Fixed width checked 9,292 draft rows for 4,190 hits. Adaptive checked 5,619 for 4,122 hits.

The [fixed control](https://github.com/kais58/qwengine-mlx/commit/5de4dacfc3e33924e00ae38731f6bd22a296bec6) uses an eight-row maximum and a rolling acceptance window. For matching mode with that maximum, the new policy estimates how many consecutive draft tokens are likely to match, then accounts for verification cost using the rows actually checked. The scores are a heuristic. They never decide whether to emit a token.

## Prefixes, tools and sampling

For 12 follow-ups after two requests established a shared branch, median cached tokens rose from 0 to 8,185. Median first output moved from 5.127 to 0.110 s and total request time from 5.386 to 0.306 s. These are prompt-reuse gains. The reference and candidate matched on every branch answer. Both included the expected terms on all 16 branches and all 16 session prompts. Only 5/16 branch answers satisfied strict formatting, and 9/13 unconstrained JSON answers matched the expected value. See the [before](checks-before.jsonl.gz) and [after](checks-verified.jsonl.gz) records for reasoning limits, short responses, stop strings, cancellation recovery and sampling controls.

The reference, ordinary, matching and fast profiles passed all 12 explicit weather calls each. On the six older trial prompts the counts were 6, 6, 6 and 6, respectively. [Six parallel-call requests](parallel.jsonl.gz) returned all 12 requested function names and argument sets, three of the requests over streaming HTTP. Only the calls were generated. The client never executed a function.

| Sampled 128-row edits | Correct | Median tok/s | Median wall s |
| --- | ---: | ---: | ---: |
| Original | 4/4 | 88.59 | 36.298 |
| Combined | 4/4 | 1,273.41 | 4.231 |

These four [sampled copies](sampled-verified.jsonl.gz) used temperature 0.7 and top-p 0.95. The seed selects input data. It does not lock the sampler. The worker samples the target at each proposed prefix and consumes draws only through the first mismatch. For long blocks it avoids sorting where one token necessarily occupies the nucleus. A separate [instrumented test](nucleus-audit.json) sent 13 of 12,306 long-block rows to the normal sampler. No distributional equivalence claim follows from four answers.

## Simultaneous HTTP clients

A separate server admitted up to 96 active requests with prompt caching disabled. Five waves sent **201 different prompts**, each with 128 generated tokens. Every stream completed. In each multi-client wave the last request started before the first finished. The aggregate includes queueing and prefill from the first start to the last terminator. Per-stream rates use the same decode clock as above. No proposal source ran here.

| Clients | Before per stream | After per stream | Before total tok/s | After total tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 83.41 | 106.37 | 78.24 | 98.58 |
| 8 | 40.92 | 45.50 | 262.59 | 289.17 |
| 32 | 14.83 | 15.79 | 377.02 | 403.51 |
| 64 | 7.82 | 8.49 | 398.23 | 429.07 |
| 96 | 5.42 | 5.70 | 407.53 | 429.83 |

The [original](distinct-before.jsonl.gz) and [updated](distinct-after.jsonl.gz) HTTP runs compare 06a7e62 with [5de4dac](https://github.com/kais58/qwengine-mlx/commit/5de4dacfc3e33924e00ae38731f6bd22a296bec6). Server scheduling can change batch composition. To isolate the kernel change, [check_batch.py](../../check_batch.py) replayed five identical mixed-length batches before and after the change, starting at 41462f8. [Digests](batch.json) agreed across 47,677,440 logits and 710 state arrays, including removals, reordered survivors and a 2,050-token history.

## Changes taken from upstream

Reviewed the [dual-Spark parent through ab5085e](https://github.com/totally-tim/qwengine-dual-sparks/commit/ab5085eb222b563906359b6c9aa3900599dd5fab) and the [original through c1a62a3](https://github.com/satellitedown/qwengine/commit/c1a62a3a3608133bd67b91aabde4379273b08288). The Mac implementation uses MLX arrays, Metal and the pinned MLX-LM worker. Linux setup, RDMA transport, separate CUDA graphs and multi-rank synchronization stay with the CUDA implementation.

| Parent change | What carried over to the Mac |
| --- | --- |
| [Include prompt vocabulary supplements in speculative trees](https://github.com/totally-tim/qwengine-dual-sparks/commit/ab5085e) | Adopted the new Japanese, Bengali and Arabic assignments. The Mac draft already scores all 248,320 target vocabulary entries by default. The separate shortlist experiment includes tokens from the current prompt. |
| [Skip vocabulary tiles outside every mask](https://github.com/totally-tim/qwengine-dual-sparks/commit/3f582f4) | Tested a compact Q4 output projection in the optional schema server. It combines each row’s mask to find live groups of 32 tokens. Each sampler then enforces its individual mask. The first trial reduced projection time but slowed a full structured response. Ordinary chat has no schema mask. |
| [Keep single-row reductions under batching](https://github.com/totally-tim/qwengine-dual-sparks/commit/1aa5bbd) | Metal reads native BF16 cache entries directly. Every sequence uses the same 128 partitions, even in a batch with shorter rows or padding. The indexer scores each row in isolation. Tests compare all output bits, including sequences with partially overlapping windows and a padded last sequence. |
| [Refill sparse windows across packed rows](https://github.com/totally-tim/qwengine-dual-sparks/commit/8971c01) | Ported the 19-row alternating-block fixture to MLX. Compare every width with isolated execution. |
| [Check complete parallel calls and local schema references](https://github.com/totally-tim/qwengine-dual-sparks/commit/1f02173) | Keep the group together until the last call closes. Distinguish EOS from cancellation, length and stop-string cutoffs. Check local parameter references and large integer IDs. |
| [Coordinate the two attention windows](https://github.com/totally-tim/qwengine-dual-sparks/commit/1a4ba6d) | The Mac keeps independent immutable position lists. Exercise overlapping, identical, disjoint and permuted rows. |
| [Compare greedy decoding against the original path](https://github.com/totally-tim/qwengine-dual-sparks/commit/6ad31f5) | Reused the nine assignments and counted verified steps, accepted tokens and cache hits. Repeated with fresh identifiers. Added single-token arithmetic for the matching profile and tested all logits and active cache tensors. |
| [Budget expensive extra verification rows](https://github.com/totally-tim/qwengine-dual-sparks/commit/4049738) | Measured different widths, score thresholds and time per accepted token. The fast path uses a rolling count of accepted predictions. Matching mode reads confidence for a narrower check and debits the cost of the actual width. |
| [Fix key partitions across speculative widths](https://github.com/totally-tim/qwengine-dual-sparks/commit/e2e0227) | Match the dense one-pass and two-pass thresholds, then use fixed sparse partitions and read selected keys in place, even across the 2,048-key transition. |
| [Check reply identity and mixed streaming tools](https://github.com/totally-tim/qwengine-dual-sparks/commit/338e2ec) | Check role, reply ID, model, choices, tool indexes, finish, final usage and the SSE terminator. Handle MLX’s paired reasoning fields without double counting. Exercise three streaming and three non-streaming tool clients together. |
| [Bypass an unused neural prediction](https://github.com/totally-tim/qwengine-dual-sparks/commit/d2de7ef) | Index six-token runs of this request's prompt. Probe up to 64 rows, extend a confirmed run and propose short repeated edits. A copy block goes directly to target verification. |
| [Choose sources before sampling](https://github.com/totally-tim/qwengine-dual-sparks/commit/f48d556) | Sample independent target rows conditioned on proposed prefixes. Consume only through the first mismatch. Route unsupported controls to MLX-LM. |
| [Keep normalized streams in registers](https://github.com/totally-tim/qwengine-dual-sparks/commit/71103c4) and [reuse normalization](https://github.com/totally-tim/qwengine-dual-sparks/commit/f3fc6b9) | Fuse Q4 projection and residual mixing, then inject the layer result while normalizing for the next mixer. Keep the BF16 rounding boundaries. |
| [Learn shared branches](https://github.com/totally-tim/qwengine-dual-sparks/commit/c38a48e) and [inspect a queued sibling](https://github.com/totally-tim/qwengine-dual-sparks/commit/eb00e4e) | Save one usable checkpoint. With the M4 Max lookup profile, replay just the recurrent prefix of the original chunk to keep the exact shared boundary. |
| [Reduce sparse indexer work](https://github.com/totally-tim/qwengine-dual-sparks/commit/02b7b27) | Score compressed keys directly from the cache and merge sorted runs of 512 block IDs with MLX’s tie order. |
| [Reconcile usage](https://github.com/totally-tim/qwengine-dual-sparks/commit/259ecff) and [time the entire prompt](https://github.com/totally-tim/qwengine-dual-sparks/commit/3856cf5) | Pair requests by case and verify token counts, prompt lengths, completion limits, cache usage, stop reasons and full edited files. Report end-to-end time alongside decode speed. |

The original project's [confidence gate](https://github.com/satellitedown/qwengine/commit/1455541) and [draft shaping](https://github.com/satellitedown/qwengine/commit/46f41a5) informed the acceptance experiments. Each policy tracks the work spent on recent predictions. A poorly predicted passage pauses the neural draft. A long greedy answer can retry after a profitable window of predictions. It reconstructs recent features with fresh draft keys and values.

We also tried [delaying the recurrent update](https://github.com/totally-tim/qwengine-dual-sparks/commit/0a904d5). The implementation passed numerical checks but didn't improve the end-to-end measurement. [Skipping the final prefill tail](https://github.com/totally-tim/qwengine-dual-sparks/commit/57e8a7a) largely overlaps MLX's lazy execution when only cache states are evaluated. The alternative FP32 router was slower in the measured decoder. Neural widths above the checkpoint's eight rows were slower in the test sweep.

We also reviewed open changes in the original project. [Grouped expert work](https://github.com/satellitedown/qwengine/pull/17) and [prefill and sparse attention](https://github.com/satellitedown/qwengine/pull/4) motivated experiments with register pressure, cache reads and reduction order. The [continuous batching proposal](https://github.com/satellitedown/qwengine/pull/18) informed the simultaneous-client tests. The Mac uses MLX-LM's scheduler and limits speculation to one active decoder. The [call recovery proposal](https://github.com/satellitedown/qwengine/pull/22) motivated a test for text between complete tool calls. [INT8 H64 projections](https://github.com/satellitedown/qwengine/pull/12) assume a different checkpoint representation. The [DMTP proposal](https://github.com/satellitedown/qwengine/pull/10) requires a different drafter.

## Reproducing or checking the results

From the root of a full clone, use the environment created by `bash setup.sh`. Set `CHECKPOINT` to the pinned local target directory and `DRAFT` to the directory holding the two pinned draft files. The checksum of the draft safetensors is `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`. Neither model is included.

### Check without running the model

The default verifier needs only Python 3.11+ and NumPy. Add `--check-edits "$CHECKPOINT"` to the first command for tokenizer checks using the pinned target, Transformers and the Git objects for the input files. The final two commands run the standalone proof checker. This checker does not use MLX, a model or the optimizer.

```bash
b=benchmarks/metal
r="$b/results/2026-12-12-studio"
.venv/bin/python "$r/verify_results.py"
.venv/bin/python "$b/compare_speed.py" --require-checked \
  --before "$r/before.jsonl.gz" "$r/edits-before.jsonl.gz" \
  --after "$r/verified.jsonl.gz" "$r/edits-verified.jsonl.gz"
.venv/bin/python "$b/check_bound.py" "$r/streaming.json" \
  "$r/weights.json" "$r/verified-routes.npz" --proposals "$r/agreement.npz" --gb-s 600
.venv/bin/python "$b/check_bound.py" "$r/precision-drafter.json" \
  "$r/weights.json" "$r/precision-routes.npz" --proposals "$r/precision-agreement.npz" \
  --draft-bytes 570163200 --gb-s 600
```

### Repeat the single-client HTTP runs

Start one worker at a time. Use a separate checkout for the reference worker so the current benchmark client and pinned Python environment stay the same. Omit the two proposal flags on the timed build for the ordinary comparison. Run a fresh server for each benchmark family. The model is loaded before timing. Use new output filenames on every run.

```bash
git worktree add --detach ../qwengine-before 06a7e62
git worktree add --detach ../qwengine-timed ba3bdbb
export PYTHONPATH="$PWD/../qwengine-timed/metal"
flags=(--port 8080 --model-dir "$CHECKPOINT" --ple gpu --max-running 1
       --ctx 131072 --prompt-cache-entries 32 --prompt-cache-mib 16384)
PYTHONPATH="$PWD/../qwengine-before/metal" .venv/bin/qwengine-serve "${flags[@]}"
# Stop the first server before starting the next one.
.venv/bin/qwengine-serve "${flags[@]}"
.venv/bin/qwengine-serve "${flags[@]}" --prompt-lookup 768 --dflash-dir "$DRAFT"
.venv/bin/qwengine-serve "${flags[@]}" --prompt-lookup 768 --dflash-dir "$DRAFT" --match-greedy
```

Use the current checkout for these client commands in a second terminal. The edit fixture always reads the original files with `git show 7fb00d9:<path>`. Repeats on generated files select new seeds. Repeats on source files reuse the identical prompt. The revision group changes the instructions after the file.

```bash
b=benchmarks/metal
tag=before   # restart and change to ordinary, verified or precision
.venv/bin/python "$b/suite.py" --tokenizer "$CHECKPOINT" --output "$tag-open.jsonl" \
  decode paired_tools tool_streams decode_context
.venv/bin/python "$b/suite.py" --tokenizer "$CHECKPOINT" --output "$tag-branches.jsonl" \
  branches sessions plain_json
.venv/bin/python "$b/suite.py" --output "$tag-complete.jsonl" complete extended_code
.venv/bin/python "$b/edit_suite.py" --source "$PWD" --repeats 3 --output "$tag-source.jsonl"
.venv/bin/python "$b/edit_suite.py" --source "$PWD" --extra --repeats 3 --output "$tag-extra.jsonl"
.venv/bin/python "$b/edit_suite.py" --sizes 64 192 --repeats 3 --output "$tag-generated.jsonl"
.venv/bin/python "$b/edit_suite.py" --revisions "$PWD" --output "$tag-revisions.jsonl"
.venv/bin/python "$b/edit_suite.py" --sampling --output "$tag-sampling.jsonl"
.venv/bin/python "$b/edit_suite.py" --sampled-copies --output "$tag-copies.jsonl"
# Only on the combined profile
.venv/bin/python "$b/suite.py" --output switch.jsonl switch
```

For timing the distinct-client workloads, use the same base server flags with `--max-running 96 --prompt-cache-entries 0 --prompt-cache-mib 0` and no proposal flags. Use 06a7e62 and 5de4dac as the two server versions, in turn. Run `suite.py --output "$tag-distinct.jsonl" distinct` in the client terminal. The separate cache comparison uses 41462f8 as the immediate predecessor of the batched kernels.

### Reproduce the worker comparisons

Stop the HTTP worker. The following commands use the current benchmark scripts with historical engine code, tested separately. The shell snippets here use Bash.

```bash
b=benchmarks/metal
git worktree add --detach ../qwengine-prebatch 41462f8
git worktree add --detach ../qwengine-batched 5de4dac
export PYTHONPATH="$PWD/../qwengine-timed/metal"
PYTHONPATH="$PWD/../qwengine-prebatch/metal" .venv/bin/python \
  "$b/check_batch.py" "$CHECKPOINT" > prebatch.jsonl
PYTHONPATH="$PWD/../qwengine-batched/metal" .venv/bin/python \
  "$b/check_batch.py" "$CHECKPOINT" --reference prebatch.jsonl > batched.jsonl
.venv/bin/python "$b/check_blocks.py" "$CHECKPOINT"
for trial in 1 2 3 4; do
  worker=("$b/check_greedy.py" "$CHECKPOINT" --legacy-nine --trial "$trial")
  draft=(--dflash-dir "$DRAFT" --prompt-lookup 768)
  .venv/bin/python "${worker[@]}" > "ordinary-$trial.jsonl"
  if [ "$trial" -ge 3 ]; then
    PYTHONPATH="$PWD/../qwengine-batched/metal" .venv/bin/python \
      "${worker[@]}" "${draft[@]}" --match-greedy \
      --reference "ordinary-$trial.jsonl" > "fixed-$trial.jsonl"
  else
    .venv/bin/python "${worker[@]}" "${draft[@]}" > "fast-$trial.jsonl"
  fi
  .venv/bin/python "${worker[@]}" "${draft[@]}" --match-greedy \
    --reference "ordinary-$trial.jsonl" > "matching-$trial.jsonl"
done
```

The timing runs reversed the fixed and adaptive order for trial 4. Omit `--legacy-nine` in every invocation to test the 12 prompts in the current upstream version.

### Regenerate the proofs

Keep the same `PYTHONPATH` pointing to ba3bdbb. The trace program loads one target on Metal, records the actual expert routes and separately checks each prefix. It runs outside the HTTP benchmark. Read-only replay needs roughly 20 GB of free memory with the full dataset. Without `--measure` it runs a small checksum test.

```bash
b=benchmarks/metal
out=$(mktemp -d)
.venv/bin/python "$b/traffic.py" --checkpoint "$CHECKPOINT" > "$out/weights.json"
.venv/bin/python "$b/trace_decode.py" "$CHECKPOINT" --audit "$out/ordinary-routes.npz"
for mode in verified precision; do
  extra=()
  prefix=""
  if [ "$mode" = precision ]; then
    extra=(--match-greedy)
    prefix=precision-
  fi
  stem="$out/$prefix"
  .venv/bin/python "$b/trace_decode.py" "$CHECKPOINT" --dflash-dir "$DRAFT" \
    "${extra[@]}" --audit --proposals "${stem}agreement.npz" \
    "$out/$mode-routes.npz" > "$out/$mode.log"
  .venv/bin/python -c 'import json,sys
print(json.dumps([json.loads(line) for line in sys.stdin
                  if line.startswith("{") and "proposals" not in line]))' \
    < "$out/$mode.log" > "$out/$mode-audit.json"
  args=(--inventory "$out/weights.json" --routes "$out/$mode-routes.npz")
  .venv/bin/python "$b/traffic.py" "${args[@]}" --widths 1 4 5 6 8 16 \
    --certificate "${stem}unrestricted.json"
  args+=(--widths 384 --credits 0 128 256 --proposals "${stem}agreement.npz")
  .venv/bin/python "$b/traffic.py" "${args[@]}" --certificate "${stem}predictions.json"
  .venv/bin/python "$b/traffic.py" "${args[@]}" --free-start 8 \
    --certificate "${stem}streaming.json"
  .venv/bin/python "$b/traffic.py" "${args[@]}" --free-start 8 --draft-bytes 570163200 \
    --certificate "${stem}drafter.json"
done
.venv/bin/python "$b/replay_traffic.py" --measure "$out"
.venv/bin/python "$b/bandwidth.py"
.venv/bin/python "$b/verify_schedule.py" "$out" --measure "$CHECKPOINT"
.venv/bin/python "$b/verify_schedule.py" "$out"
```
