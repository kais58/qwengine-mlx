# Streaming performance on the M4 Max

The matching default reproduced all 18 cold edits at **542.57 tokens/s** and all 18 open-ended replies at **149.87 tokens/s**. The fast option reached **1,291.03 tokens/s** on the same edits. Its 13.97× decode speedup became 8.19× when we included the prompt.

## What to use

* Leave the [Studio worker](../../../../README.md) in matching mode for normal requests. With `"temperature":0`, it verifies proposals using the same order of arithmetic as ordinary greedy decoding. This takes extra work. The matching path checks at most 128 positions together.
* For a small change that returns a complete file, add `"temperature":0,"match_greedy":false` to that request. It can check up to 768 positions together. More output arrives at once and the gaps can be longer. Differences in rounding can change which words the model picks. An [earlier fast run](../2026-12-12-studio/EXPERIMENTS.md#new-text-and-long-prompts) changed every one of 18 open-ended answers or reasoning traces.
* A cold edit starts on a loaded model with **zero cached input tokens**. The model reads the whole file and returns a complete replacement. Unchanged lines count toward throughput. A follow-up sends the **same original file** with a different instruction at the end. Previous edits do not accumulate.

## One client over HTTP

The [original worker](https://github.com/kais58/qwengine-mlx/commit/06a7e62) and the [new build](https://github.com/kais58/qwengine-mlx/commit/3fba9dc17220579bf64291532a6448c9c3ed6cc3) use the [same checkpoint and Studio](../2026-12-12-studio/#paired-http-results). The new worker used `--match-greedy --prompt-lookup 768` and DFlash2. See [default requests](release-matching.jsonl.gz) and [requests with the override](release-override.jsonl.gz). The 18 new-text requests immediately followed the 18 fast cold edits on the same worker. They omitted the override.

| Workload | Same reply | Original tok/s | New tok/s | Decode gain | Original s | New s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold edit, default | 18/18 | 92.40 | 542.57 | 5.87× | 22.068 | 4.684 | 4.71× |
| Cold edit, fast | 18/18 | 92.40 | 1,291.03 | 13.97× | 22.068 | 2.696 | 8.19× |
| Follow-up, default | 8/8 | 92.73 | 532.67 | 5.74× | 21.365 | 3.582 | 5.96× |
| Follow-up, fast | 8/8 | 92.73 | 1,296.22 | 13.98× | 21.365 | 1.542 | 13.86× |
| New text, default | 18/18 | 102.33 | 149.87 | 1.46× | 3.785 | 2.680 | 1.41× |

For each request we divide completion tokens minus one by the interval from the first nonempty event through stream termination. The times in seconds cover the entire request. The rate and time columns report medians. Gains divide the medians. “Same reply” compares the answer, reasoning digest, finish and output count.

All 18 fast cold edits exceeded 10× for decode. The smallest gain was 10.90×. The two modes each emitted 49,754 tokens and reproduced all 18 expected files. Pooling tokens and decode time gave 543.10 tokens/s by default and 1,285.98 with the override. The longest pauses between events were 252 and 558 ms, respectively.

The follow-ups are requests three to six for each of two files, as in the [original comparison](../2026-12-12-studio/EXPERIMENTS.md#editing-files). Saving the prompt at the [closing fence](CACHED.md#end-of-file-checkpoints) also helped the second request. The median time to first content on the second request was 87 ms by default and 95 ms with the override. Both modes returned all twelve files correctly.

A [separate trial](release-prompts.jsonl.gz) used 24 assignments including Japanese, Bengali and Arabic. All 24 answers matched the [ordinary worker](multilingual-ordinary.jsonl.gz). The median fell from 129.60 to 127.65 tokens/s, while the pooled rate rose from 129.54 to 139.98. These 512-token trials time the engine directly and include counters for proposed and accepted tokens. They use different prompts and clocks from the HTTP tests.

## Harder edits and long prompts

Both modes reproduced all 14 [harder edits](LOOKUP.md#harder-edits) from the original worker, including five incorrect answers. Only six of eight multi-part changes and three of six renames matched the requested files. Median rates were 453.24 and 396.21 tokens/s in matching mode, and 748.59 and 570.81 in fast mode. An answer can match the reference and still be wrong.

| Request | Input tokens | Original tok/s | Default tok/s | Fast tok/s | Fast gain | Original s | Default s | Fast s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recurrent kernel | 16,850 | 82.51 | 561.07 | 1,385.01 | 16.79× | 214.112 | 39.501 | 21.705 |
| Kernel tests | 16,868 | 82.40 | 562.19 | 1,364.73 | 16.56× | 214.562 | 39.512 | 21.930 |
| Cold | 36,899 | 68.50 | 573.18 | 1,332.91 | 19.46× | 68.123 | 26.448 | 23.393 |
| Repeat | 36,899 | 68.86 | 574.32 | 1,348.10 | 19.58× | 44.365 | 5.402 | 2.366 |
| Cold | 123,948 | 59.81 | 505.25 | 1,148.62 | 19.20× | 137.771 | 80.705 | 77.203 |
| Repeat | 123,948 | 60.28 | 501.50 | 1,144.62 | 18.99× | 50.788 | 6.351 | 2.915 |

Each row is one request. Both modes returned all six expected files. For each repeat the instruction stayed identical and all but the last input token came from cache. With 123,948 input tokens and no cache hit, the fast request spent 74.552 s waiting for the first content. Even instantaneous decoding after that event would cap its whole-request gain at 1.85×.

For [three more pairs in default mode](release-pairs-matching.jsonl.gz) and [the same pairs in fast mode](release-pairs-override.jsonl.gz), the instruction changed on each second request. All six answers in each mode matched the [reference](pairs-before.jsonl.gz), including its two mistakes in `summarize.py`. For the second edit to `recurrent.cuh`, both modes reused 16,832 input tokens. Matching mode delivered the first content in 114 ms and the entire file in 29.96 s. Fast mode took 125 ms and 12.42 s.

An independent command-line run on the first large file reproduced the expected bytes at 564.4 tokens/s for 16,785 output tokens. It used the matching profile. The timings in the table come from the HTTP runs.

## How the matching kernel changed

The [projection kernel](../../../../metal/qwengine_mlx/verify_qmv.metal) unpacks each word of 4-bit weights as two 16-bit halves. Seven and eight dense rows now use two tiles of four, masking the final row when necessary. At 16 or more positions, [another kernel](../../../../metal/qwengine_mlx/activation_sums.metal) sums groups of activations once for all output channels. Those sums multiply the offsets in the quantized weights. Preserving groups of four additions matters here. An alternative matrix product changed a result in the [cancellation test](../../../../metal/tests/test_ordered.py).

The [short trial](draft-widths-after.jsonl.gz) and its [control](draft-widths-before.jsonl.gz) at [68ea485](https://github.com/kais58/qwengine-mlx/commit/68ea485b2d9b984d10d11fb2011138527bcc483a) score 840 supplied positions per width. The [previous wide trial](packed-blocks.jsonl.gz) and the [new one](release-blocks.jsonl.gz) use 384. Each starts after the same 3,411-token prefix. Rates are positions per second from three timed passes per width, with the median duration. This test provides the predictions for free. Shorter widths showed small changes in both directions.

| Positions | Width | Previous rate | New rate | Change |
| --- | ---: | ---: | ---: | ---: |
| 840 | 2 | 114.21 | 111.94 | -2.0% |
| 840 | 3 | 163.22 | 160.87 | -1.4% |
| 840 | 4 | 206.59 | 204.44 | -1.0% |
| 840 | 5 | 223.91 | 225.61 | +0.8% |
| 840 | 6 | 255.40 | 254.50 | -0.4% |
| 840 | 7 | 252.07 | 279.39 | +10.8% |
| 840 | 8 | 289.66 | 308.96 | +6.7% |
| 384 | 8 | 287.73 | 308.14 | +7.1% |
| 384 | 16 | 400.18 | 405.28 | +1.3% |
| 384 | 24 | 442.87 | 455.91 | +2.9% |
| 384 | 32 | 473.70 | 491.19 | +3.7% |
| 384 | 64 | 535.52 | 554.35 | +3.5% |
| 384 | 96 | 562.91 | 588.85 | +4.6% |
| 384 | 128 | 577.11 | 603.24 | +4.5% |

The [short blocks](release-small.jsonl.gz) and wide blocks matched ordinary single-token execution on 129,623,040 retained logits and 2,244 active cache arrays. The [prompt tests](release-prefill.jsonl.gz) matched the MLX expert implementation on another 904,629,760 logits and 816 arrays. These checks cover the tested inputs on the pinned software and hardware.

## Through the normal service

After installing [35d607c](https://github.com/kais58/qwengine-mlx/commit/35d607c28f28cc363982c97eb6d0d63d97d343ab), we compared all 43 Python and Metal source files with the tested wheel. Both Studio checkouts agreed. The 135 tests at that revision passed on the installed worker. The API kept matching enabled by default for the `code`, `qwen4` and `fast` aliases.

The following requests used the same proxy and client as the [earlier service check](../2026-12-12-studio/EXPERIMENTS.md#check-through-the-usual-service). They include one seeded update to a 128-row file with an empty prompt cache for that file, and three 384-token requests with reasoning off. This is a smaller check than the HTTP comparison above. See the [original replies](../2026-12-12-studio/live-before.jsonl.gz), [new default](proxy-matching.jsonl.gz) and [explicit override](proxy-override.jsonl.gz).

| Request | Same reply | Original tok/s | New tok/s | Decode gain | Original s | New s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Edit, default | 1/1 | 90.78 | 532.13 | 5.86× | 35.601 | 7.523 | 4.73× |
| Edit, fast | 1/1 | 90.78 | 1,316.45 | 14.50× | 35.601 | 4.123 | 8.64× |
| New text, default | 3/3 | 102.51 | 171.24 | 1.67× | 3.902 | 2.366 | 1.65× |
| New text, fast | 0/3 | 102.51 | 198.59 | 1.94× | 3.902 | 2.058 | 1.90× |

The [next two requests](proxy-restored.jsonl.gz) left out the override and reproduced the original code and JSON replies. Each launch also passed all 18 tool-call checks through the ordinary route. The clients parsed the arguments without executing tools. The [separate schema comparison](FORCED.md) covers the optional benchmark route.

## Forecasts and expert choices

The [recorder](../../trace_decode.py) at [3a29b5a](https://github.com/kais58/qwengine-mlx/commit/3a29b5a) must preserve the type of the Metal expert layer. A generic wrapper would disable the matching verifier on this build. The [regression test](../../../../metal/tests/test_trace_decode.py) confirms the recorder follows both the original layer and its view for matching blocks.

We collected the [six traces](release-routes.npz) again on the new build. The [audit](release-audit.json) reproduced all 2,304 choices under ordinary one-token scoring. Replacing the rejected suffixes with unrelated tokens also left all 2,304 choices intact. All 737,280 expert IDs in accepted rows agreed with the earlier run, including their order. The new table of [agreement lengths](../2026-12-12-studio/precision-agreement.npz) was byte-for-byte identical. The maximum usable lengths including actual accepted prefixes still agree at every position.

Wider copies changed some of the work. The new trace used 1,169 target passes, scored 2,776 rows and discarded 472, compared with 1,171 passes, 2,717 rows and 413 discards before. Counting the actual rejected rows too, the [weight-read calculation](../2026-12-12-studio/LIMITS.md#count-weights-once-per-target-pass) gives 2,664,992,758,016 target bytes for this schedule. At 546 GB/s with no cache credit that allows at most 472.04 pooled tokens/s. Changing the schedule, cache allowance or predictor changes this result.

The [matching sweep](LIMITS.md) prices every legal block through 128 on these six answers and checks the minimum total time of each schedule. It also evaluates how much a larger first event can change the streaming rate.

## Reproduction

To repeat the route audit, use the [same draft and target](../2026-12-12-studio/EXPERIMENTS.md#how-to-read-the-numbers) and a new output directory. The script scores every generated position again and compares it with the chosen token. Run this on an idle worker.

```bash
out=$(mktemp -d)
.venv/bin/python benchmarks/metal/trace_decode.py "$CHECKPOINT" \
  --dflash-dir "$DFLASH" --match-greedy --audit --proposals "$out/agreement.npz" \
  "$out/routes.npz" > "$out/trace.jsonl"
```

Run the [file tests](../../README.md#full-file-edits), [longer requests](../../README.md#larger-files-and-long-histories) and [kernel checks](../../README.md#matching-verification-across-long-copies). The [verifier](verify_lookup.py) works in a full clone containing `7fb00d9`. Its optional second pass uses the checkpoint tokenizer to recheck the file lengths.

```bash
r=benchmarks/metal/results/2026-12-13-studio
.venv/bin/python "$r/verify_routes.py"
.venv/bin/python "$r/verify_service.py" --check-edits "$CHECKPOINT"
.venv/bin/python "$r/verify_lookup.py"
.venv/bin/python "$r/verify_lookup.py" --check-edits "$CHECKPOINT"
```
