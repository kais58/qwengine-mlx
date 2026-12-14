# Mac Studio checks on 13 and 14 December 2026

## 14 December release checkpoint

The [scheduling comparison](MLXSERVE.md) covers 192 HTTP streams in six pairs of fresh workers. In matching mode, starting GPU work at each expert layer raised the median paired decode rate by **15.4% on new text** and **10.1% on full-file edits**. Both modes retained their own answers in all 96 comparisons. The default still uses matching arithmetic. Send `"match_greedy":false` on an individual request for the wider fast path. New writing can change with that option.

The update also increases the GPU command buffer limit for eligible batches. The [shared document reader](SHARED-PREFIX.md) remains an offline experiment. Adding a second predictor and [joining the expert projections](SHARED.md#two-more-ways-to-save-gpu-work) provided little benefit. The [upstream review](UPSTREAM.md) covers Tim’s changes through `c679a43`.

The larger repeat of the entire benchmark suite and a new exhaustive timing sweep were deferred at this checkpoint. The [earlier limit](LIMITS.md) applies only to that worker and its measured operations. It does not give a hardware speed limit for the new release.

## Earlier measurements

Across [648 fresh requests](RESTARTS.md), fast mode returned 108/108 files exactly at **1,387 tokens/s**, up from 91.5. This was a **15.16×** decode gain and **8.94×** for the whole request. The matching default reached 608 tokens/s on files and 155 tokens/s on open-ended replies. It reproduced every original answer and reasoning trace.

In [twelve further tests](SEQUENCES.md#twelve-further-requests), fast mode reached **1,286 tokens/s** on new text generated from one example. Each exact answer arrived at least 10× faster than on the original worker. The matching default reached 583 tokens/s.

In the [first test of new sequences](HISTORY.md), each prompt supplies a single example. All ten complete outputs matched the requested text. Fast mode reached **1,237 tokens/s** and reduced median time from 37.82 to 3.185 seconds. On the [separate sampled file edits](UPDATE.md), fast mode reached **1,313 tokens/s** and returned 39 of 40 files correctly.

The [previous release](RELEASE.md) reached **543 tokens/s** in matching mode and **1,291 tokens/s** with the fast override on 18 cold file edits. All files were correct. The next 18 open-ended requests omitted the override and matched the original replies at **150 tokens/s**. With a shared original file and a different instruction, the fast option reduced median whole-request time from 21.36 to 1.54 seconds.

On [32 shorter files](FILES.md#does-it-help-to-put-the-instruction-last), putting the instruction after the source fixed all seven errors in both modes. The cache was off. All seven mistakes had changed every quoted prefix in a Python registry instead of the specified subset.

On [1,620 concurrent code streams](WAVES.md), the updated batch worker reached **513 tokens/s** across 32 clients. The matching queue gave each client a median 160 tokens/s after the first text arrived and repeated all 1,350 paired answers. Most of its waiting time came before that first text.

Across [432 requests with shared documents](SESSIONS.md), total throughput rose from 31.49 to 97.24 tokens/s including queueing. The updated cache kept a common prefix on all 408 follow-ups. All 120 deterministic replies matched the uncached control.

With [the public DGX Spark client](SPARK.md), the Mac raised median Python generation from 102.1 to 147.5 tokens/s. The first event after 43,135 input tokens arrived 3.69 seconds sooner. All 120 replies matched, including five retrieval misses.

The [extra chat checkpoint](TURNS.md) reduced the time for 50 one-token replies from 12.565 to 6.529 seconds. It changed five answers. With the option off, the same build reproduced all 400 original replies.

On [48 short edits during long reads](DISPATCH.md), median completion time dropped from 13.29 to 2.63 seconds. The longer requests took 3.08 seconds more. All 304 answers matched and overall throughput barely changed.

On a [repeated 123,948-token request](RENDER.md), reusing token IDs during a template check cut the first-event wait from 273 to 222 ms. The initial read still took about 76 seconds.

The [Metal projection tests](KERNELS.md) measured a 9.29% median gain over the initial matching kernel across 42 pairs. The tests check the same predicted tokens and the active state at each width. The separate prompt and long-block comparison improved by 2.51%.

The [full matching sweep](LIMITS.md) checked 12,881,571 positions. With perfect guesses and the tested block sizes, the best schedules reached a median **609.92 tokens/s**. Their fresh replays reached 607.92. The proof applies to the saved times.

The [service check](RELEASE.md#through-the-normal-service) confirmed that the override affects one request. The [forced token test](FORCED.md) applies the upstream change `ce2e042` to the optional schema endpoint. All 98 requests matched in each of four runs.

The [previous matching kernels](TUNING.md) reached **514 tokens/s** on 18 cold file edits and 530 on eight independent follow-ups. The fast override repeated at **1,288 tokens/s** on cold edits. The following 18 open-ended responses matched the originals at **148 tokens/s**.

The [larger matching blocks](LOOKUP.md) reached 494 tokens/s in matching mode and 1,294 with the fast override on the same 18 cold edits. That report also covers two 16,800-token source files, prompts through 123,948 tokens and six more paired renames.

The [next worker](CACHED.md) improved latency on cached replies and repeated edits. A short question using a saved prompt started in **0.46 s** instead of 8.86 s during a long read. With the same file and a new instruction, the second edit started in 85 ms in matching mode.

## Earlier worker build

**One worker can serve both modes.** The 18 file rewrites that opted into fast checking ran at **1,217.74 tokens/s**. All 18 following requests omitted the override and reproduced the original code, prose and JSON responses, including their reasoning digests. A second, harder suite found two instruction-following mistakes shared by all builds.

The [previous study](../2026-12-12-studio/) explains the M4 Max, checkpoint, baseline and timing method. This follow-up uses the same Studio, 4-bit target, 8-bit draft and HTTP settings. The [candidate](https://github.com/kais58/qwengine-mlx/commit/8b4edac33dad017af6d5b1b209000edc347dde2f) includes half-precision storage for the unpacked integers 0 through 15 in short Q4 products, plus shared expert projections for larger blocks. The service check at [f10798b](../2026-12-12-studio/EXPERIMENTS.md#check-through-the-usual-service) used the same engine code.

## Fast edits and matching replies on one worker

A loopback client sent `"match_greedy":false` on the edits and left this option out of the following prompts. The server ran with `--match-greedy --prompt-lookup 768 --dflash`. The [36 new streams](overrides.jsonl.gz) are paired with [the original files](../2026-12-12-studio/edits-before.jsonl.gz) and [original generation](../2026-12-12-studio/before.jsonl.gz) at [06a7e62](https://github.com/kais58/qwengine-mlx/commit/06a7e62). This run was separate from the proxy check.

| Workload | Same reply | Before tok/s | After tok/s | Gain | Before s | After s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All cold edits, explicit fast | 18/18 | 92.40 | 1,217.74 | 13.18× | 22.068 | 2.693 | 8.19× |
| Six repository files | 6/6 | 92.87 | 1,092.85 | 11.77× | 21.362 | 2.634 | 8.11× |
| Twelve generated files | 12/12 | 92.05 | 1,265.61 | 13.75× | 35.170 | 4.108 | 8.56× |
| New content, default | 18/18 | 102.33 | 149.09 | 1.46× | 3.785 | 2.690 | 1.41× |

Every file passed an independent full-text and token count check. All 18 edits exceeded 10× for decode, with a minimum of **10.98×**. They included 49,754 generated tokens, counting the unchanged code and final stop tokens. Pooled decode rose from 91.42 to 1,262.35 tokens/s. The longest stream pause was 556 ms. The open-ended prompts produced 6,912 tokens, with a pooled rate of 150.62 tokens/s. Both servers reused 602 prompt tokens across those 18 requests.

The tables use the median of `(completion tokens − 1) / (stream end − first nonempty event)` and the median time for the whole request. Speedups divide the medians. The worker was loaded before the test. A cold file had no cached input tokens. Prompt processing is included in whole-request time.

## Changes in several places

[Eight additional tasks](../../edit_variants.py) use real Python files at [7fb00d9](https://github.com/kais58/qwengine-mlx/commit/7fb00d9). Each asks for the entire updated file with every other character preserved. Each mode started on a fresh worker. No prompt tokens were cached. [Before](changes-before.jsonl.gz), [matching](changes-matching.jsonl.gz) and [fast](changes-fast.jsonl.gz) all produced exactly the same eight replies. Only **6/8** matched the independently edited files. The class change put a blank line on the wrong side of the new constant. The field rename also altered a comment and the module docstring.

| Task | Tokens | Correct | Before tok/s | Matching tok/s | Fast tok/s | Fast gain |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Remove comments | 314 | Yes | 101.59 | 270.29 | 484.23 | 4.77× |
| Update three defaults | 756 | Yes | 99.93 | 271.93 | 549.58 | 5.50× |
| Rename class and add constant | 756 | No | 99.53 | 281.28 | 870.90 | 8.75× |
| Change validation errors and annotations | 1,120 | Yes | 97.15 | 276.67 | 481.73 | 4.96× |
| Add a constant and rename a cached function | 1,451 | Yes | 93.90 | 277.56 | 495.32 | 5.28× |
| Rename fields and references | 1,216 | No | 94.57 | 270.53 | 454.71 | 4.81× |
| Insert a conditional | 362 | Yes | 101.21 | 276.68 | 771.56 | 7.62× |
| Move a function | 1,115 | Yes | 97.41 | 281.97 | 546.82 | 5.61× |

Counting all eight, median throughput was **98.47 → 276.68 → 521.07 tokens/s**. The matching gain was **2.81×** and the fast gain **5.29×**. Median wall times were 10.200, 3.967 and 2.314 seconds. Shorter outputs, interruptions to a copied span and rejected predictions all reduce the gain.

## Large blocks of supplied input

[check_prefill.py](../../check_prefill.py) switched only the routed expert projections. The Metal version sorts routes once for the gate, up and down projections. It combines the first two in one pass and writes the final rows in their original order. [All 904,629,760 scores and 816 active state arrays](prefill.jsonl.gz) matched across eight widths from 128 to 1,024. A separate [short verification test](blocks.jsonl.gz) matched logits and state after six full commits and six partial commits.

| Positions per block | Operation | MLX rows/s | Shared expert tiles, rows/s |
| ---: | --- | ---: | ---: |
| 128 | Score all rows | 1,065.36 | 1,213.83 |
| 256 | Prefill | 1,472.03 | 1,585.28 |
| 512 | Score all rows | 1,450.07 | 1,495.85 |
| 768 | Score all rows | 1,488.61 | 1,530.81 |
| 1,024 | Prefill | 1,770.11 | 1,818.54 |

Each rate uses five timed repetitions after warm-up, shuffling the order of the two builds within each repetition. Prefill evaluates cache states. Scoring also evaluates the full vocabulary and checks the resulting greedy choices. All tokens in this table were supplied in advance. Only the HTTP and generation trials measure actual output.

## Upstream vocabulary change

The [parent update](https://github.com/totally-tim/qwengine-dual-sparks/commit/ab5085eb222b563906359b6c9aa3900599dd5fab) adds prompt tokens to a reduced draft vocabulary and adds three multilingual prompts. We ran the 12 assignments twice with fresh trial IDs. Each generated 512 tokens in a single worker with caching disabled. We ran ordinary first, then the four other modes in opposite orders on the two trials. The worker counts verified predictions, single steps and prompt tokens. These clocks and assignments differ from the 384-token HTTP benchmark.

| Mode | Same as ordinary | Median tok/s | Pooled tok/s | Draft accepted / checked | New languages, median tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Ordinary](multilingual-ordinary.jsonl.gz) | 24/24 | 129.60 | 129.54 | — | 129.78 |
| [Matching, full](multilingual-matching.jsonl.gz) | 24/24 | 127.70 | 139.63 | 4,336 / 6,212 | 125.98 |
| [Fast, full](multilingual-fast.jsonl.gz) | 0/24 | 126.42 | 142.23 | 4,591 / 12,015 | 123.77 |
| [Matching, shortlist](multilingual-short.jsonl.gz) | 24/24 | 126.30 | 133.06 | 2,961 / 4,757 | 125.75 |
| [Matching, shortlist with prompt tokens](multilingual-supplemented.jsonl.gz) | 24/24 | 127.37 | 134.70 | 3,399 / 5,333 | 126.44 |

The full draft shares the 248,320-token target head. The two smaller versions use the first 49,120 IDs and 32 reserved IDs. The supplemented variant adds up to 512 missing prompt IDs. The 49,152 IDs match the [upstream two-GPU DFlash default](https://github.com/totally-tim/qwengine-dual-sparks/blob/ce2e04228076447fa83beb9ea6ecd86f8845803e/src/model/runtime.cpp#L123-L156) without a custom `draft-vocab.bin` or size override. In every case the target scores the full vocabulary.

The supplement helped the short draft on the new assignments. It accepted **77 of 177** predictions across Japanese, Bengali and Arabic, up from **18 of 100**. On the two Bengali requests this changed **0/27** into **20/51**. Ordinary decoding was still faster on all three languages. The full matching profile gave the best pooled rate among the modes with identical text, so the full head remains the default. The 18 assignments in the original nine categories saw a median of 150.01 tokens/s in matching mode. Including the three new categories brought that median below ordinary decoding. The pooled rate improved because faster coding and data-generation requests saved more total time than the slower ones lost.

## Repeat the checks

Use a full Git clone with the [benchmark environment](../../README.md). The first command requires Python 3.11 or later and the historical Git objects. The second also checks token counts using the local target tokenizer. Neither runs the model. Both re-create the expected contents of the eight additional edits.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
.venv/bin/python "$r/verify.py"
.venv/bin/python "$r/verify.py" --check-edits "$CHECKPOINT"
```

For the HTTP comparison, use the [worker flags](../2026-12-12-studio/EXPERIMENTS.md#reproducing-or-checking-the-results) and [edit commands](../../README.md#full-file-edits). Start a fresh worker before each file run. For the original, matching and fast changes, run the client without an override on 06a7e62 and then 8b4edac with and without `--match-greedy`. Stop the HTTP worker before running these direct tests. Use the latest benchmark scripts with the timed engine from the 8b4edac worktree. Set `CHECKPOINT` and `DRAFT` to the same pinned local directories as in the earlier study.

```bash
git worktree add --detach ../qwengine-followup 8b4edac
export PYTHONPATH="$PWD/../qwengine-followup/metal"
b=benchmarks/metal
.venv/bin/python "$b/check_prefill.py" "$CHECKPOINT" --time
.venv/bin/python "$b/check_blocks.py" "$CHECKPOINT"
for n in 1 2; do
  run=("$b/check_greedy.py" "$CHECKPOINT" --trial "$n")
  draft=(--dflash-dir "$DRAFT" --prompt-lookup 768)
  .venv/bin/python "${run[@]}" > "ordinary-$n.jsonl"
  modes=(full fast short supplemented)
  if [ "$n" -eq 2 ]; then modes=(supplemented short fast full); fi
  for mode in "${modes[@]}"; do
    opts=(--match-greedy --draft-head "$mode" --reference "ordinary-$n.jsonl")
    if [ "$mode" = fast ]; then opts=(); fi
    .venv/bin/python "${run[@]}" "${draft[@]}" "${opts[@]}" > "$mode-$n.jsonl"
  done
done
```
