# Cached replies during a long read

When a second client asked a question using a 4,096-token checkpoint, it received the first content in **0.46 seconds** instead of 8.86 seconds. The older request took 0.56 seconds longer to finish. These figures use the Studio's normal single decoder. All nine responses across the three trials were identical to the control.

The [upstream scheduler change](https://github.com/totally-tim/qwengine-dual-sparks/commit/5a9c4ecd036c1403877176fee99653c5204fd744) gives an unrelated cached continuation a turn between pieces of a long prompt. MLX has one prefill slot. The [Mac version](https://github.com/kais58/qwengine-mlx/commit/db96c10aea2278d84b8102e4add9b565e97c2812) lends it to **one** eligible continuation per long read. It keeps the suspended request's prompt state and branch checkpoint separate. Queued requests get one priority check. Learning a new checkpoint later does not let a waiting sibling overtake the request producing it.

The requested output limit must be at most 64 tokens and the prompt before its final token must fit within 32,768 positions. In this build the unread portion has to fit into one step, at most 1,024 tokens, and be shorter than half the remaining read. The reader must still have more than one step left. A single decoder finishes the short reply before resuming the read. With multiple decoders, the worker can resume the older read as soon as a slot is available.

## Two clients

The [test client](../../cached_turn.py) primes a short shipping ledger, starts a different 16,385-token scan and sends the smaller question one second later. The first and third trials add 513 tokens after the checkpoint. The second repeats the seed prompt. Each request asks for three signed ledger values, and all answers contained all three. These are medians of three trials on a fresh matching worker per build. Times run from each client's own submission.

| Request | First content before | First content after | Finish before | Finish after |
| --- | ---: | ---: | ---: | ---: |
| Cached question | 8.865 s | 0.463 s | 9.076 s | 0.663 s |
| Long scan | 9.212 s | 9.774 s | 9.524 s | 10.089 s |

The **19.13×** improvement measures waiting time. The decoder did not run 19 times faster. See [the previous build](turns-serial-before.jsonl.gz) and [the new build](turns-serial-after.jsonl.gz). A [release repeat](turns-serial-default.jsonl.gz) reproduced the same nine replies. Median first content on the cached question took 0.465 seconds, and the older scan finished in 10.087 seconds.

## Three clients

The [control](turns-mixed-before.jsonl.gz) and [experimental worker](turns-mixed-after.jsonl.gz) used three decode slots and 256-token prompt steps. A third client began a 192-token coding response before the long scan started. The two new questions add 192 tokens and the repeat adds none. Neural and file proposals were disabled for batching.

| Request | First content before | First content after | Finish before | Finish after |
| --- | ---: | ---: | ---: | ---: |
| Cached question | 10.675 s | 0.372 s | 11.119 s | 6.516 s |
| Long scan | 11.641 s | 11.750 s | 12.241 s | 12.215 s |
| Existing coding stream | 0.102 s | 0.101 s | 13.182 s | 13.142 s |

The cached question started **28.70×** sooner but still shared the GPU with the long scan. The longest gap between its output events rose from 17 ms to 184 ms. All nine ledger responses were identical. Two of three coding responses differed, with the same 192-token limit and usage. Moving the cached request changed which rows decoded together. Batched reductions can depend on this grouping, and prompt arrival timing can also vary between runs.

For that reason, [the release](https://github.com/kais58/qwengine-mlx/commit/900ef55f958ee98a749dacb8b987b82788962ff3) requires `--batch-cached-turns` for this behavior with `--max-running` above one. The ordinary single-decoder Studio profile needs no extra flag.

A repeat on the release confirmed the difference. The [batched default](turns-mixed-default.jsonl.gz) reproduced all 12 control responses. Its median time to first content on a cached request was 10.677 seconds. With [the flag enabled](turns-mixed-opt.jsonl.gz) that fell to 0.368 seconds. The same two coding responses changed in exactly the same way. The nine ledger responses stayed identical.

## Two prompt steps in a batch

[Upstream 3167f67](https://github.com/totally-tim/qwengine-dual-sparks/commit/3167f670b20e005c6bcb204e2e31a2eb4c860680) lets an active decoder keep a turn on both sides of a short read that interrupts a longer one. MLX already calls decode after each prefill step. The [Mac change](https://github.com/kais58/qwengine-mlx/commit/68ea485b2d9b984d10d11fb2011138527bcc483a) uses that ordering to let a cached request borrow **two** steps with a step for the older scan in between. The request stays in the queue until its prompt is ready. A one-step continuation gets preference.

This applies to batched workers with `--batch-cached-turns`. At the default batched step size of 256 tokens it raises the maximum unread input from 256 to 512. Other limits, including the 64-token reply cap, stay in effect. The single-decoder worker in the first experiment already handles this size in one step.

We ran the same three-client workload with 512, 257 and 384 unread tokens after the 4,096-token checkpoint. The [previous worker](split-before.jsonl.gz) and [new worker](split-after.jsonl.gz) both used `--max-running 3 --batch-cached-turns`. Times are medians in seconds over three trials.

| Request | First content before | First content after | Finish before | Finish after |
| --- | ---: | ---: | ---: | ---: |
| Cached question | 10.808 | 0.684 | 11.348 | 6.912 |
| Older scan | 11.643 | 11.905 | 12.358 | 12.379 |
| Existing coding stream | 0.102 | 0.101 | 13.298 | 13.305 |

First content arrived **15.81× sooner** on the cached question. Completion improved by **1.64×**. Once streaming began, the cached reply shared GPU time with the scan. Its median decode rate fell from 64.79 to 5.53 tokens/s and its longest gap between content events increased from 18 to 183 ms. The existing coding stream had a maximum gap of 362 ms in both runs. All nine ledger responses matched. The first two coding streams changed while all token counts stayed the same.

The [batched default](split-default.jsonl.gz) left the request in line and returned all 12 control responses. Median first content on that request was 10.820 seconds. We also repeated the original [two-client](split-serial.jsonl.gz) and [three-client](split-mixed.jsonl.gz) tests with the new worker.

Use `cached_turn.py --two-steps` as described in [the client instructions](../../README.md#cached-continuations-during-long-reads). Run [the earlier build](https://github.com/kais58/qwengine-mlx/commit/8f055490d19b00b6bd4fc5170b8df9bc34da65a4) with the new client for the control. [Scheduling tests](../../../../metal/tests/test_cached_turn.py) record the order of prompt and decode calls for tails of 0, 192, 256, 257 and 512 tokens. They also cancel the older scan or the queued continuation between its two steps.

## End of file checkpoints

A different change helps editors that put their instruction *after* a code block. When that block is long enough and the instruction is short, the worker can save the state after the closing fence on the first read. The next request can change the instruction immediately and reuse the file. Only input state is reused. Earlier instructions and generated edits are excluded.

In the original two-file experiment each file received six independent instructions. The new matching worker restored 1,488 tokens from `backend.py` and 2,332 from `download_model.py` from the second request onward. The previous implementation restored five extra tokens on each of the last four requests per file, after learning the exact divergence point. Both server modes returned all 12 expected files.

| Mode | Edit number on each file | First content before | First content after | Finish before | Finish after |
| --- | --- | ---: | ---: | ---: | ---: |
| Matching | First | 1.114 s | 1.126 s | 4.878 s | 4.948 s |
| Matching | Second | 1.140 s | 0.085 s | 4.868 s | 3.689 s |
| Matching | Third through sixth | 0.073 s | 0.074 s | 3.665 s | 3.678 s |
| Fast | First | 1.115 s | 1.124 s | 2.584 s | 2.595 s |
| Fast | Second | 1.159 s | 0.095 s | 2.620 s | 1.493 s |
| Fast | Third through sixth | 0.087 s | 0.085 s | 1.523 s | 1.550 s |

These medians use two files per mode for the first and second edit, then eight requests per mode for the remaining follow-ups. The [earlier matching](lookup-matching.jsonl.gz) and [earlier override](lookup-override.jsonl.gz) runs are paired with [new matching](fences-matching.jsonl.gz) and [new override](fences-override.jsonl.gz) streams.

## Larger files

The [control](pairs-before.jsonl.gz), [matching](pairs-matching.jsonl.gz) and [fast](pairs-override.jsonl.gz) runs each sent two different renames after each original file. The table shows the **second** request in each pair. Both new modes reused the same input. The control was the previous matching worker and had zero cached input on either request.

| File | Tokens reused | First content, control | Matching | Fast | Finish, control | Matching | Fast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `summarize.py` | 2,667 | 1.541 s | 0.072 s | 0.094 s | 7.250 s | 5.755 s | 3.206 s |
| `suite.py` | 4,650 | 2.661 s | 0.078 s | 0.100 s | 11.886 s | 8.851 s | 3.611 s |
| `recurrent.cuh` | 16,832 | 9.628 s | 0.094 s | 0.135 s | 43.115 s | 33.746 s | 12.460 s |

All six responses in each mode reproduced the control, including two mistakes. Both requests for `summarize.py` asked for a substitution of `tps(`. The model also renamed the definition of `ttft(`. The four other replies matched the exact requested edits. The large file still took over 33 seconds to finish in matching mode because the worker generated all 16,785 completion tokens again.

## Reproduce the checks

The comparison used [183f3ed](https://github.com/kais58/qwengine-mlx/commit/183f3ed45b0f5a80d5014044563243f68deb271d) and [db96c10](https://github.com/kais58/qwengine-mlx/commit/db96c10aea2278d84b8102e4add9b565e97c2812). See [the client instructions](../../README.md#cached-continuations-during-long-reads) and [file pairs](../../README.md#larger-files-and-long-histories). Use an empty prompt cache at the start of each suite. The [lookup verifier](verify_lookup.py) checks these data as well as the other edit tests. The optional tokenizer check verifies that each reused prefix in the larger pairs ends at the closing fence.

```bash
r=benchmarks/metal/results/2026-12-13-studio
.venv/bin/python "$r/verify_lookup.py"
.venv/bin/python "$r/verify_lookup.py" --check-edits "$CHECKPOINT"
```

The [cancellation test](../../check_cancellation.py) ran on the release with real weights. Cancelling a queued sibling produced zero tokens both times. Cancelling a paused reader left 1,024 tokens for its retry. Cancelling the short reply after three tokens let the older read finish. The short request then reproduced its original 64 tokens on both retries.
