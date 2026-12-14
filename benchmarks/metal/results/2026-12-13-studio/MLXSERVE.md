# Which mlx-serve changes help on the Studio?

We inspected [ddalcu/mlx-serve at 0e2ad14](https://github.com/ddalcu/mlx-serve/tree/0e2ad147e5b70a3118a6289e1bd6cde0f4d5b33e) and the [standby update at 8026027](https://github.com/ddalcu/mlx-serve/commit/8026027468b18fafc0afb8a0ad63e80fb6e6a789) alongside the [two qwengine branches](UPSTREAM.md). On the M4 Max Studio with 64 GiB we tested the [3498ace MLX engine](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e) and its [6c2bb99 update](https://github.com/kais58/qwengine-mlx/commit/6c2bb99b1758162bddaa8f2077000081c053d3be). We used its existing Qwen4-35B-A3B affine 4-bit text weights, GPU n-gram tables and BF16 KV cache. Each test ran in a private process. No benchmark option changes settings in the running service.

The [mlx-serve comparison for single-user generation](https://github.com/ddalcu/mlx-serve/pull/1751) used an M5 Ultra, a native multi-token prediction head (MTP) and a group of development changes. Its reported gain cannot tell us the contribution from scheduling on another processor. Their [release table](https://github.com/ddalcu/mlx-serve/blob/0e2ad147e5b70a3118a6289e1bd6cde0f4d5b33e/benchmarks.md) has separate M4 Max and M5 Ultra sections. Only the latter lists Qwen4 35B. The measurements below compare two paths through the **same** Mac engine.

## Submitting work while Python builds the next layers

[Single-user verification](https://github.com/ddalcu/mlx-serve/pull/1751), [prompt evaluation](https://github.com/ddalcu/mlx-serve/pull/1733) and [batched decode](https://github.com/ddalcu/mlx-serve/pull/1732) can start the GPU before the entire graph is ready. The [test](../../check_submissions.py) submits the expert output with `mx.async_eval` every 2, 4, 8, 10 or 20 layers. It checks that it observed all 40 layers per forward pass. The base column times the existing worker path with no hook.

Each row starts at a 4,101-token synthetic prefix. A single-token test decodes greedily with one step of lookahead. The matching and fast verification tests supply known tokens, evaluate every predicted ID, then commit the entire block. The prompt tests run the transformer without projecting to the vocabulary. Each variant gets a warm-up followed by six rounds. Every variant occupies each order position once and directly follows each other variant once. Rates compare the base time to the alternative time in each round. Each cell shows the median ratio and the number of rounds won out of six. **Higher than 1× is faster.** Base time is the median per forward pass. Peak is the highest MLX allocation during a timed pass with comparison state retained.

The [worker limits](../../../../metal/qwengine_mlx/options.py) here are 600 operations and 1,024 MB for ordinary serial generation. [Small speculative blocks](../../../../metal/qwengine_mlx/speculative.py) use 220 operations and 320 MB. Wide fast blocks and prompt processing use the device defaults of 50 operations and 50 MB.

| Test | Rows | Context | Width | Base ms | every2 | every4 | every8 | every10 | every20 | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single | 1 | 4,101 | 1 | 8.615 | 1.021× (6) | 0.992× (1) | 0.987× (1) | 0.986× (1) | 0.995× (2) | 29.95 |
| match | 1 | 4,101 | 2 | 15.204 | 1.423× (6) | 1.370× (6) | 1.318× (6) | 1.299× (6) | 1.187× (6) | 29.77 |
| match | 1 | 4,101 | 3 | 17.155 | 1.363× (6) | 1.314× (6) | 1.273× (6) | 1.259× (6) | 1.169× (6) | 29.80 |
| match | 1 | 4,101 | 4 | 18.399 | 1.334× (6) | 1.292× (6) | 1.259× (6) | 1.241× (6) | 1.162× (6) | 29.84 |
| match | 1 | 4,101 | 5 | 21.820 | 1.271× (6) | 1.248× (6) | 1.216× (6) | 1.206× (6) | 1.135× (6) | 29.87 |
| match | 1 | 4,101 | 6 | 22.924 | 1.264× (6) | 1.243× (6) | 1.217× (6) | 1.201× (6) | 1.134× (6) | 29.90 |
| match | 1 | 4,101 | 7 | 23.870 | 1.244× (6) | 1.226× (6) | 1.199× (6) | 1.182× (6) | 1.111× (6) | 29.93 |
| match | 1 | 4,101 | 8 | 24.887 | 1.244× (6) | 1.222× (6) | 1.190× (6) | 1.181× (6) | 1.116× (6) | 29.96 |
| match | 1 | 4,101 | 16 | 36.520 | 1.195× (6) | 1.180× (6) | 1.156× (6) | 1.152× (6) | 1.092× (6) | 30.09 |
| match | 1 | 4,101 | 32 | 58.467 | 1.092× (6) | 1.088× (6) | 1.079× (6) | 1.073× (6) | 1.053× (6) | 30.42 |
| match | 1 | 4,101 | 64 | 105.631 | 1.048× (6) | 1.045× (6) | 1.042× (6) | 1.039× (6) | 1.028× (6) | 31.03 |
| match | 1 | 4,101 | 128 | 197.254 | 1.050× (6) | 1.048× (6) | 1.041× (6) | 1.037× (6) | 1.030× (6) | 32.31 |
| fast | 1 | 4,101 | 8 | 22.107 | 1.207× (6) | 1.190× (6) | 1.161× (6) | 1.157× (6) | 1.105× (6) | 29.95 |
| fast | 1 | 4,101 | 768 | 503.446 | 1.005× (4) | 1.005× (4) | 1.004× (4) | 1.009× (5) | 0.998× (3) | 34.78 |
| prefill | 1 | 4,101 | 256 | 167.728 | 1.015× (6) | 1.014× (6) | 1.013× (6) | 1.012× (6) | 1.008× (6) | 30.24 |
| prefill | 1 | 4,101 | 1024 | 578.802 | 1.004× (6) | 1.004× (6) | 1.005× (6) | 1.005× (6) | 1.003× (6) | 31.02 |

The two-layer interval improved every matching measurement. The median gain fell from 42.3% at width two to 5.0% at width 128. The 768-token fast test gained just 0.5%. The [serial records](submission-serial.jsonl) include every timing and allocation. The program compared full output bytes and all 102 active cache arrays at each width.

### How early to start

The [second experiment](../../check_pacing.py) includes one submission per layer. It also starts immediately and gradually increases the spacing. **twice** submits at 1, 3, 7, 15 and 31. **fib** uses 1, 2, 3, 5, 8, 13, 21 and 34. **gradual** uses 1, 2, 3, 4, 6, 8, 11, 15, 21 and 29. Each [measurement](pacing.jsonl) covers up to ten consecutive forwards, with a fresh warm-up and six balanced rounds.

| Test | Rows | Context | Width | Base ms | every2 | every1 | twice | fib | gradual | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single | 1 | 4,101 | 1 | 8.889 | 1.036× (6) | 1.071× (6) | 1.010× (6) | 1.024× (6) | 1.027× (6) | 29.93 |
| match | 1 | 4,101 | 2 | 15.364 | 1.425× (6) | 1.442× (6) | 1.286× (6) | 1.340× (6) | 1.389× (6) | 29.76 |
| match | 1 | 4,101 | 4 | 18.450 | 1.337× (6) | 1.334× (6) | 1.320× (6) | 1.330× (6) | 1.338× (6) | 29.82 |
| match | 1 | 4,101 | 8 | 24.957 | 1.249× (6) | 1.257× (6) | 1.245× (6) | 1.250× (6) | 1.255× (6) | 29.92 |
| match | 1 | 4,101 | 16 | 36.517 | 1.196× (6) | 1.215× (6) | 1.195× (6) | 1.210× (6) | 1.212× (6) | 30.07 |
| match | 1 | 4,101 | 32 | 58.371 | 1.091× (6) | 1.099× (6) | 1.095× (6) | 1.096× (6) | 1.097× (6) | 30.42 |
| match | 1 | 4,101 | 64 | 105.706 | 1.050× (6) | 1.052× (6) | 1.052× (6) | 1.052× (6) | 1.051× (6) | 31.03 |
| match | 1 | 4,101 | 128 | 201.810 | 1.072× (6) | 1.068× (6) | 1.065× (6) | 1.055× (6) | 1.060× (6) | 32.12 |
| fast | 1 | 4,101 | 8 | 21.882 | 1.197× (6) | 1.199× (6) | 1.183× (6) | 1.193× (6) | 1.204× (6) | 29.91 |
| fast | 1 | 4,101 | 768 | 503.114 | 1.001× (4) | 1.016× (6) | 1.016× (4) | 1.007× (6) | 1.006× (6) | 38.10 |
| prefill | 1 | 4,101 | 256 | 167.762 | 1.015× (6) | 1.015× (6) | 1.017× (6) | 1.017× (6) | 1.017× (6) | 30.41 |
| prefill | 1 | 4,101 | 1024 | 578.707 | 1.005× (6) | 1.005× (6) | 1.006× (6) | 1.006× (6) | 1.006× (6) | 31.05 |

Submitting every layer improved each short single-stream case in all six rounds. It gained 7.1% on the short run of pipelined single tokens, 44.2% on two matching positions, 25.7% at eight and 6.8% at 128. No varying schedule consistently beat it. The single-token run includes starting and draining the pipeline. The per-stream benefit also depends on the proportion of time spent drafting and handling rejections.

The [candidate](https://github.com/kais58/qwengine-mlx/commit/6c2bb99b1758162bddaa8f2077000081c053d3be) limits [early submissions](../../../../metal/qwengine_mlx/streams.py) to inference on a single sequence with 1–128 input positions. Loading the tested M4 Max profile requires the fused 4-bit mixers, GPU n-gram tables and 40 layers. The modest gains for wider prompt and verification runs did not justify extending the change to those shapes.

## Larger command buffers on batched decode

[mlx-serve PR 1684](https://github.com/ddalcu/mlx-serve/pull/1684) raises the memory split threshold on batched decode. At long contexts a single row update can involve a large backing buffer. The [batch trial](../../check_submissions.py) leaves prefill alone. It uses the same starting prefix for each row, merges independent copies, then adds one distinct token per row before measuring twelve greedy steps. The context column counts the shared tokens. The rows read their own keys and values during decoding.

* **mb512** raises the split threshold to 512 MB.
* **ops220** allows 220 operations and 512 MB. **ops600** allows 600 operations and 1,024 MB.
* **every4** submits every four layers with the default limits. **both** also raises the memory threshold to 512 MB.

| Test | Rows | Context | Width | Base ms | mb512 | ops220 | ops600 | every4 | both | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch | 2 | 128 | 1 | 11.832 | 1.119× (6) | 1.114× (6) | 1.103× (6) | 1.048× (6) | 1.130× (6) | 29.91 |
| batch | 8 | 128 | 1 | 22.212 | 1.066× (6) | 1.079× (6) | 1.059× (6) | 1.049× (6) | 1.077× (6) | 32.01 |
| batch | 32 | 128 | 1 | 55.903 | 1.027× (6) | 1.023× (6) | 1.000× (3) | 1.012× (6) | 1.038× (6) | 40.75 |
| batch | 8 | 8,192 | 1 | 25.691 | 1.068× (6) | 1.085× (6) | 0.837× (0) | 1.029× (6) | 1.078× (6) | 38.74 |
| batch | 4 | 32,768 | 1 | 22.431 | 1.087× (6) | 1.092× (6) | 0.695× (0) | 1.051× (6) | 1.099× (6) | 43.85 |
| batch | 2 | 65,536 | 1 | 17.345 | 1.111× (6) | 1.115× (6) | 0.612× (0) | 1.068× (6) | 1.123× (6) | 43.96 |

The [batch records](submission-batch.jsonl) show **36 wins in 36 rounds** for the 512 MB limit alone. The improvement ranged from 2.7% to 11.9%. At two rows and 65,536 shared tokens, combining 600 operations with 1,024 MB cut throughput by 38.8%. Each timed variant passed byte comparisons for the logits and 142 active state arrays.

The [batch path](../../../../metal/qwengine_mlx/chat.py) uses 512 MB at 2–32 live rows on the GPU-resident M4 Max profile. It keeps the existing operation limit. The selection accounts for left padding using the longest active request, with 131,072 total positions and one additional partial KV page per row. Prefill, an empty queue and a single active row in a batched worker keep the previous limit. The [tests](../../../../metal/tests/test_decode_buffers.py) check explicit overrides, larger histories, changing row counts and restoration after exceptions. The Studio's one-decoder configuration continues to use its existing scoped limits.

## Does starting the GPU earlier help HTTP requests?

The [client](../../check_submission_streams.py) runs six alternating pairs of the original scheduling policy at [3498ace](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e) and the update at [6c2bb99](https://github.com/kais58/qwengine-mlx/commit/6c2bb99b1758162bddaa8f2077000081c053d3be). Both workers have a single decoder. The batch-buffer change is therefore inactive. Each server warms up, answers six new-text requests of 384 tokens and edits two complete files, then repeats with the other request setting. The order of the six prompts rotates, and each of the two modes goes first three times. All prompt caches are off.

For each mode the checker requires equal reply and reasoning hashes, completion reasons, input lengths and output counts within and across workers. The two file replies must also match independent targets. Pooled decode throughput counts tokens after the first event through stream completion. Wall time in seconds sums the full durations of the requests, including all prompt work. The gain columns use the median of the six ratios of times per pair. Wins count worker pairs.

| Requests | Before tok/s | After tok/s | Median paired decode gain | Decode wins | Before s | After s | Paired wall gain | Wall wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| matching new text | 156.84 | 180.87 | 1.154× | 6/6 | 91.388 | 79.445 | 1.151× | 6/6 |
| matching edits | 612.57 | 670.21 | 1.101× | 6/6 | 79.903 | 74.786 | 1.073× | 6/6 |
| fast new text | 172.66 | 185.55 | 1.076× | 6/6 | 83.201 | 77.382 | 1.076× | 6/6 |
| fast edits | 1407.28 | 1407.12 | 1.001× | 3/6 | 46.392 | 46.409 | 1.000× | 3/6 |

The [192 streams](submission-streams.jsonl.gz) cover 96 before-and-after comparisons. Within each mode, every output and reasoning hash matched. The **matching** worker improved throughput in every pair. For new text the median paired gain was 15.4% during decode and 15.1% including prompt work. For edits it was 10.1% and 7.3% respectively. Fast edits were essentially unchanged. Most work in those requests uses the wider blocks where the submission policy stays the same.

A [separate block test](submitted-blocks.jsonl) on the updated worker compared ten combinations of starting position, verification width and accepted length to single-token operation. All **113,730,560** vocabulary scores and **1,020** active cache arrays matched. The longest prefix was 16,416 tokens. These checks include rollback after a partially accepted block. They do not guarantee agreement on every possible prompt or device.

## Shortlisting the draft vocabulary

[PR 1587](https://github.com/ddalcu/mlx-serve/pull/1587) uses a low-bit copy of the output projection to find candidates for its MTP head. The Studio's DFlash2 draft also reads the target's entire 248,320-token vocabulary. The [experiment](../../check_rerank.py) builds a low-bit copy of the Studio's 4-bit projection, scores a shortlist again with the original 4-bit weights and sends the best 16 to the existing DFlash2 selector. The target still checks every proposed position. Quantization can omit a useful guess even when the scores of retained candidates match exactly.

**full** uses the existing shared 4-bit projection. **2g32** ranks all tokens with 2-bit weights and keeps 32. The **s** variants partition the vocabulary into consecutive groups, keeping 16 candidates from each. For example, **2s256** uses 2-bit weights and 16 groups. **3s64** uses 3-bit weights and four groups. A 2-bit copy adds 151.56 MiB and a 3-bit copy 212.19 MiB. Each includes scales and offsets. The test holds both copies to alternate policies within one process.

One untimed pass captures every draft input on the [six original prompts](../../suite.py) for Python, prose and JSON with reasoning off and high. Replay uses the same hidden states and anchors for all variants. Selector time is the median per seven-row input over six balanced rounds, including adaptive length selection. Agreement counts compare the first prediction and the entire proposed sequence with the existing selector. Matched tokens count only the initial run of correct guesses before the first error at each position.

Generation uses six fresh workers, one per round. Each warms every method, then submits the six prompts to all six methods in balanced order with the prompt cache off. Each method generates 36 replies of 384 tokens. The draft counts include any extension by the local repetition rule and exclude the free target correction or bonus. Total tok/s divides all 13,824 output tokens by time from engine submission to completion, including prompt work. The paired gain compares complete six-prompt times per worker. The selector benchmarks and generation clocks answer different questions.

| Draft | Selector µs | Same first | Same proposal | Matched on replay | Draft calls | Accepted in generation | Total tok/s | Paired gain | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 1012.7 | 378/378 | 378/378 | 1074/1483 | 2268 | 7098/9678 | 150.71 | 1.000× | 0/6 |
| 2g32 | 1560.3 | 378/378 | 365/378 | 1081/1496 | 2280 | 7122/9816 | 148.88 | 0.988× | 0/6 |
| 2s64 | 1050.6 | 377/378 | 346/378 | 1081/1526 | 2274 | 7128/9984 | 150.21 | 0.995× | 2/6 |
| 2s256 | 1070.4 | 378/378 | 355/378 | 1079/1511 | 2280 | 7122/9888 | 150.28 | 0.997× | 1/6 |
| 2s1024 | 1095.2 | 378/378 | 368/378 | 1081/1484 | 2280 | 7134/9744 | 150.18 | 0.999× | 2/6 |
| 3s64 | 1056.9 | 378/378 | 372/378 | 1074/1485 | 2268 | 7098/9690 | 150.45 | 0.999× | 1/6 |

The full projection was fastest on both clocks. None of the five shortlists won more than two of the six workers. For the same draft input, 1 of 83,136 scores in **2g32** and 47 of 2,660,352 in **2s1024** differed from indexing the full projection. Even with the original weights, changing how the rows are multiplied can affect the last bits. The [records](rerank.jsonl.gz) show 378 proposals, including 365 full seven-row inputs. Timing uses 96 of those inputs per round.

All 216 timed replies matched the reference token IDs, answer and reasoning. The small changes to the predictions cost speed or came close to a tie. We kept the full projection and avoided the extra memory.

## A direct test of the Qwen4 prediction head

The Studio's 4-bit and 6-bit text configurations both describe one MTP layer. Neither weight index has a single MTP tensor. [ddalcu's 8-bit release](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit/tree/dd863408fa326a58cb2ee17611d85a2a25a81aac) stores all 70 tensors separately. We loaded just that file and kept the Studio's original 4-bit embedding and output projection. This isolates a different way of guessing the next few tokens on a fixed target. The resulting combination differs from ddalcu's complete model.

The experimental [MLX module](../../mtp_head.py) follows the [Qwen4 MTP calculation](https://github.com/ddalcu/mlx-serve/blob/0e2ad147e5b70a3118a6289e1bd6cde0f4d5b33e/src/plugins/qwen4_exp/mtp.zig). It pairs the four residual streams before the final target mixer with the **following** token's embedding. The first pair therefore uses positions zero and one. Further guesses feed the prediction layer's own output back in. Before the next proposal the layer discards its tentative states and incorporates the accepted target states, including after a partial match. The two BF16 injection matrices remain separate from the packed 8-bit rows.

The [trial](../../check_mtp.py) is limited to short uncached requests that fit inside the dense attention window. At each worker launch it exercises eight committed spans of synthetic states starting at both position zero and position 199. When drafting resumes after a pause, only a suffix of the history is available. Its rotary positions start at the original token offset plus one and its cache starts at zero. After discarding guesses at depths two, three, four and seven, it requires every first guess and all four active attention arrays at each starting position to match depth one. This checks cache rollback. It does not establish identical arithmetic to a different runtime.

For timed requests, each **mtp** suffix is the maximum number of consecutive predictions. Every method keeps the matching worker's existing verification, lookup, repetition extension and fallback decisions. The fallback may stop calling the drafter partway through an answer. The mean last position is the number of tokens already emitted when the last neural proposal starts. A call can earn a bonus token from the target after a fully accepted draft. The counts of accepted guesses exclude all such bonuses and corrections.

| Draft | Draft calls | First token right | Accepted guesses | Mean last draft position | Total tok/s | Paired gain | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dflash | 2268 | 76.5% | 7098/9678 | 284.2 | 151.24 | 1.000× | 0/6 |
| mtp1 | 4512 | 90.3% | 4074/4512 | 244.7 | 121.27 | 0.803× | 0/6 |
| mtp2 | 3450 | 88.2% | 5676/6888 | 281.0 | 136.41 | 0.902× | 0/6 |
| mtp3 | 2802 | 87.4% | 6288/8358 | 280.7 | 146.92 | 0.971× | 0/6 |
| mtp4 | 2394 | 85.2% | 6690/9510 | 276.2 | 145.05 | 0.960× | 0/6 |
| mtp7 | 1374 | 79.0% | 5418/10362 | 215.5 | 130.96 | 0.865× | 0/6 |

The [six-worker comparison](mtp.jsonl.gz) favors the existing DFlash2 policy. All **216 timed replies** matched the reference. **mtp3** led the MTP settings, but lost to DFlash2 in all six workers. It accepted the first guess more often and needed 2,802 draft calls for 6,288 accepted guesses. DFlash2 needed 2,268 calls for 7,098 accepted guesses. DFlash2 produces several guesses in parallel while this MTP head runs consecutive predictions.

There is a tradeoff by prompt. On high-reasoning prose, **mtp3** reached 124.44 tok/s versus 117.56 for DFlash2. On JSON with reasoning off it managed 191.98 versus 236.52. These rates include prompt work. The peak with both predictors resident was 31.21 GiB. This experiment uses a mixed checkpoint, one draft implementation and short prompts. It does not rank other MTP implementations or larger models.

## Should the draft stay on longer after the speedup?

Checking two through eight positions is now faster. The existing rule still estimates `13 + 2w` milliseconds for a proposal and verification of width `w` including the anchor. After a costly run, the worker can pause the drafter and decode one token at a time. It also uses a product of confidence scores to choose a shorter proposal. The target still has the final say.

We [repeated the six-prompt experiment](../../check_draft_cost.py) with the **updated worker** and tested the following alternatives.

* **dflash** keeps the original rules.
* **early** also submits each of DFlash2's five feed-forward outputs before building the next layer. The checker requires identical confidence values and proposal histories.
* **budget** retains the original cumulative cutoff of 0.55. It estimates `10 + 1.5w` milliseconds per block, allowing about 2 ms for prediction on top of the new target times at widths two and eight. Both rules credit 8 ms for each committed token and allow 64 ms of excess cost before a pause.
* **wider** and **tighter** keep the revised cost and use cutoffs of 0.35 and 0.70.
* **rate** uses the revised cost and chooses the length with the highest estimated number of committed tokens per millisecond. It counts the correction or bonus and weights each prediction by cumulative confidence. The scores are heuristics. The checker reconstructs each proposed length from the recorded confidences.

| Draft | Draft calls | First token right | Accepted guesses | Mean last draft position | Total tok/s | Paired gain | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dflash | 2268 | 76.5% | 7098/9678 | 284.2 | 174.20 | 1.000× | 0/6 |
| early | 2268 | 76.5% | 7098/9678 | 284.2 | 175.39 | 1.012× | 5/6 |
| budget | 4494 | 66.2% | 9084/13404 | 379.5 | 174.83 | 1.006× | 5/6 |
| wider | 4218 | 66.4% | 9246/16080 | 376.8 | 170.62 | 0.979× | 0/6 |
| tighter | 4752 | 65.4% | 8850/12186 | 379.8 | 173.03 | 0.995× | 0/6 |
| rate | 3462 | 69.8% | 8742/15660 | 342.3 | 170.09 | 0.976× | 0/6 |

Early submission for the drafter won five of six pairs, with a 1.2% median paired gain. Pooling all replies, it went from 174.20 to 175.39 tok/s, **0.7%**. The five submissions per draft call were confirmed 11,340 times. The saved DFlash2 position and confidence traces are identical for these two methods.

The revised budget nearly doubled the number of draft calls for a pooled gain of 0.4%. It improved high-reasoning code from 153.96 to 173.06 tok/s and slowed direct prose from 126.84 to 119.81. Wider, tighter and rate-based selection all lost on the combined prompt set. [All 216 outputs](draft-cost.jsonl.gz) matched the same reference. We kept the original pause and confidence rules and limited the submission change to the target network. The extra draft scheduling remains an experiment.

## Can a second predictor cover DFlash pauses?

[mlx-serve PR 1573](https://github.com/ddalcu/mlx-serve/pull/1573) lets an active request switch between DFlash and MTP. [PR 1766](https://github.com/ddalcu/mlx-serve/pull/1766) fixes a case where a poorly performing standby prediction head could suppress the next DFlash attempt. The Mac service has only one neural drafter. For the [experiment](../../check_standby.py), we loaded both on the updated worker and kept their acceptance histories separate.

The **retry** policy gives DFlash2 another chance after 64 tokens of ordinary generation. It allows two such breaks per request when enough output room remains. Each **spare** policy tries the MTP head during these breaks. The digit gives the maximum number of consecutive predictions. A window of eight MTP calls with at most four first guesses correct retires the head for this request. The worker finishes the break with ordinary steps. DFlash can still resume. Both predictors start fresh caches after a switch and receive a suffix of committed target states at their true token positions. The first DFlash attempt after a break can be delayed by a prompt match or a forced end of reasoning.

The [regression test](../../../../metal/tests/test_standby.py) forces eight misses in a row. It requires ordinary decoding to run until the scheduled DFlash retry and prevents the failed head from serving the next break. A fresh request starts with a clean gate. The checker replays the recorded fallback decisions and checks for a later DFlash call after each retirement.

| Draft | Draft calls | First token right | Accepted guesses | Mean last draft position | Total tok/s | Paired gain | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dflash | 2268 | 76.5% | 7098/9678 | 284.2 | 173.47 | 1.000× | 0/6 |
| retry | 3030 | 72.3% | 7836/10914 | 358.0 | 175.45 | 1.008× | 6/6 |
| spare1 | 3336 | 71.9% | 8016/11202 | 358.0 | 176.20 | 1.012× | 6/6 |
| spare2 | 3270 | 71.9% | 8034/11346 | 358.0 | 175.34 | 1.007× | 6/6 |
| spare3 | 3282 | 71.8% | 8094/11592 | 358.0 | 174.74 | 1.004× | 5/6 |
| spare4 | 3078 | 72.1% | 7938/11484 | 348.7 | 172.90 | 0.994× | 1/6 |

[All 216 replies](standby.jsonl.gz) matched the ordinary reference. DFlash2 resumed after all 120 pauses in the four spare policies, including all **72 retirements** of the second predictor. The retry policy made all 30 returns too. The [checker](verify_mlxserve.py) finds these calls in the traces and rejects any early restart.

Allowing DFlash2 another chance on its own raised pooled throughput from 173.47 to 175.45 tok/s. The fastest spare reached 176.20 tok/s. Both beat the existing policy on each of six launches, but the second head added only **0.4%** over a simple retry. Much of the benefit was on high-reasoning code, up from 153.81 to 163.54 with retry and 164.56 with one prediction. All variants in this experiment kept both predictors resident. We did not add a second set of weights to the service.

## Sharing work across requests

The separate [shared prefix experiment](SHARED-PREFIX.md) cut peak allocation and improved batched decoding in every tested pair. The [joined expert comparison](SHARED.md#two-more-ways-to-save-gpu-work) showed little benefit from reusing prepared input sums and a slowdown at most widths from including the shared expert in the routed launch. Both experiments remain outside the service.

## Reproducing the comparisons

Run from the repository root on the [pinned Studio profile](RESTARTS.md). Keep the GPU idle between trials. Use a local copy of the 4-bit text checkpoint and the DFlash2 weights. Only the two experiments using the prediction head need the extra file. The loader verifies its SHA-256 before opening the tensors. Timed runs use local weights and loopback HTTP.

```sh
set -eu
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
p=.venv/bin/python
python3 -IS "$r/verify_mlxserve.py"
out=$(mktemp -d)
git archive 3498ace -- metal/qwengine_mlx | tar -x -C "$out"
base="$out/metal"
old="$r"

# Recompute the tables from the saved records using only standard Python.
for group in serial batch
do
  python3 -IS "$b/check_submissions.py" "$group" --candidate "$base" --input "$r/submission-$group.jsonl"
done
python3 -IS "$b/check_rerank.py" --candidate "$base" --restarts "$old/restarts.jsonl.gz" "$r/rerank.jsonl.gz"
python3 -IS "$b/check_mtp.py" --candidate "$base" --restarts "$old/restarts.jsonl.gz" "$r/mtp.jsonl.gz"

python3 -IS "$b/check_draft_cost.py" --candidate metal --restarts "$old/restarts.jsonl.gz" "$r/draft-cost.jsonl.gz"
python3 -IS "$b/check_standby.py" --candidate metal --restarts "$old/restarts.jsonl.gz" "$r/standby.jsonl.gz"
python3 -IS "$b/check_pacing.py" --candidate "$base" --input "$r/pacing.jsonl"
python3 -IS "$b/check_submission_streams.py" --candidate metal "$r/submission-streams.jsonl.gz"

# Measure the candidate separately and compare the two HTTP workers.
PYTHONPATH="$PWD/metal" "$p" "$b/check_blocks.py" "$CHECKPOINT" --wide > "$out/blocks.jsonl"
for i in 1 2 3 4 5 6
do
  "$p" "$b/check_submission_streams.py" --trial "$i" --before "$base" --candidate metal \
    --checkpoint "$CHECKPOINT" --draft "$DRAFT" --output "$out/stream-$i.json"
done
"$p" "$b/check_submission_streams.py" --tokenizer "$CHECKPOINT" "$out"/stream-*.json

# Run the isolated experiments on the earlier engine.
export PYTHONPATH="$base"
curl -fLsS 'https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit/resolve/dd863408fa326a58cb2ee17611d85a2a25a81aac/model-mtp.safetensors' \
  -o "$out/model-mtp.safetensors"
for group in serial batch
do
  "$p" "$b/check_submissions.py" "$group" --checkpoint "$CHECKPOINT" >"$out/$group.jsonl"
  "$p" "$b/check_submissions.py" "$group" --candidate "$base" --input "$out/$group.jsonl"
done
"$p" "$b/check_pacing.py" --checkpoint "$CHECKPOINT" > "$out/pacing.jsonl"
"$p" "$b/check_pacing.py" --candidate "$base" --input "$out/pacing.jsonl"
for i in 0 1 2 3 4 5 6
do
  "$p" "$b/check_rerank.py" --step "$i" --draft "$DRAFT" --checkpoint "$CHECKPOINT" \
    --output "$out/rerank-$i.jsonl"
done
for i in 1 2 3 4 5 6
do
  "$p" "$b/check_mtp.py" --trial "$i" --draft "$DRAFT" --checkpoint "$CHECKPOINT" \
    --head "$out/model-mtp.safetensors" --output "$out/mtp-$i.jsonl"
done
"$p" "$b/check_rerank.py" --tokenizer "$CHECKPOINT" --candidate "$base" --restarts "$old/restarts.jsonl.gz" "$out"/rerank-*.jsonl
"$p" "$b/check_mtp.py" --tokenizer "$CHECKPOINT" --candidate "$base" --restarts "$old/restarts.jsonl.gz" "$out"/mtp-*.jsonl

# Check the heuristics and the standby head on the updated worker.
export PYTHONPATH="$PWD/metal"
for i in 1 2 3 4 5 6
do
  "$p" "$b/check_draft_cost.py" --trial "$i" --draft "$DRAFT" --checkpoint "$CHECKPOINT" \
    --output "$out/cost-$i.jsonl"
  "$p" "$b/check_standby.py" --trial "$i" --draft "$DRAFT" --checkpoint "$CHECKPOINT" \
    --head "$out/model-mtp.safetensors" --output "$out/standby-$i.jsonl"
done
"$p" "$b/check_draft_cost.py" --tokenizer "$CHECKPOINT" --restarts "$old/restarts.jsonl.gz" "$out"/cost-*.jsonl
"$p" "$b/check_standby.py" --tokenizer "$CHECKPOINT" --restarts "$old/restarts.jsonl.gz" "$out"/standby-*.jsonl
```
