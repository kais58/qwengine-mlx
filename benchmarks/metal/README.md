# Qwen4 HTTP benchmark suite

The [Mac Studio comparison over six launch orders](results/2026-12-13-studio/RESTARTS.md) checks 648 fresh streams with the prompt cache disabled. The [previous release](results/2026-12-13-studio/RELEASE.md) also covers later changes to a shared file.

The [shared-document comparison](results/2026-12-13-studio/SESSIONS.md) times groups of up to six clients. It reports aggregate throughput including prompt processing and queueing separately from each stream’s decode rate. Use the [saved-data checks](results/2026-12-13-studio/SESSIONS.md#check-the-saved-data) to verify both first attempts and fixed-length repeats.

The [upstream comparison](results/2026-12-13-studio/UPSTREAM.md) links each change in the two-Spark engine after the forced-token update to its MLX counterpart or the experiment that tests it.

The [single-client M4 Max study](results/2026-12-12-studio/) includes the commands for the ordinary, DFlash2 and prompt-lookup runs. Its `compare_speed.py` keeps timing through stream termination, including the last chunk and usage, and rejects mismatched token counts or incorrect file edits. The earlier `summarize.py` reports below stop at the last nonempty event.

The workload matrix follows the [two-Spark report at 568aa0f](https://github.com/totally-tim/qwengine-dual-sparks/blob/568aa0ff2a5ef2f657e7cb37a0e37305626577df/README.md#measured-results). That revision contains the C++ engine benchmark and schema fixtures. We recreated the HTTP workloads from the published descriptions. The prompts, client, precision, cache, number of devices and speculative decoding differ between platforms.

The [initial Studio run](results/2026-12-08-m4-max/) used the server at `ce5961c`; the matching client is at `d2b1f67`. The [answer-recovery run](results/2026-12-08-answer-recovery/) repeats the empty-answer cases with the new thinking budget and mixed-load prefill defaults.

## Track a new Mac Studio build

The [progress command](progress.py) measures 2,844 requests across four comparisons. It starts a fresh loopback worker for each profile and runs all six orders of the profiles. The workers load different versions of the engine from disk. The test does not use a running service or change its configuration.

| Check | Requests | What it records |
| --- | ---: | --- |
| [Cold starts on loaded workers](restart_suite.py) | 648 | The same 18 complete edits and 18 open completions per launch with prompt reuse disabled |
| [Concurrent code](code_waves.py) | 1,620 | 1–32 clients, queueing, throughput, cache hits and output hashes |
| [Short tasks](answer_suite.py) | 432 | Exact integer arrays, changes in correctness, and correct replies per minute on 72 tasks with reasoning off and high |
| [Overlapping code and document requests](overlap_text.py) | 144 | Wait for first text, largest subsequent gap, retrieval accuracy and time for both requests to finish |

Use an idle 64 GiB M4 Max with enough room to load the model. A full run can take several hours. Point `CHECKPOINT` at the pinned MLX target and `DRAFT` at the pinned DFlash2 folder. Run these commands from a full clone with `06a7e62` and the benchmark source files in the Git history.

```sh
original=$(mktemp -d)
git archive 06a7e62 metal/qwengine_mlx | tar -x -C "$original"
out=$(mktemp -d)
.venv/bin/python benchmarks/metal/progress.py run "$out" \
  --original "$original/metal" --checkpoint "$CHECKPOINT" --draft "$DRAFT"
```

Repeat the final command with the same paths to resume. The runner checks the original engine, the current worker, the measurement scripts and a local inventory of the target and draft files. Each completed order has a separate file. On completing six orders the runner verifies the entire comparison and assembles its compressed JSONL archive.

For a saved run, use Python 3.11 or later in a checkout with the matching worker. The first command compares to the original measured at the same time. The second compares the new results to the same profiles in an earlier run with compatible drivers. The third returns the complete statistics, including the inputs to the summary ratios. The optional `--checkpoint` argument retokenizes the prompts with the benchmark environment.

```sh
python3 -IS benchmarks/metal/progress.py report "$out"
python3 -IS benchmarks/metal/progress.py report "$out" --previous "$earlier" --agreement
python3 -IS benchmarks/metal/progress.py report "$out" --json
```

A gain above one means a higher rate, more correct or matching answers, or less time. With `--previous`, the control column shows how the unchanged original performed between those same runs. It can help identify shifts in machine speed. A dash marks a comparison involving a zero count. Each code stream contributes its single longest gap to the p95 gap column. For the concurrency tests, each 32-slot worker uses ordinary batched decoding. The single-decoder matching worker queues simultaneous requests. The full cold comparison and the answer grading use a single active decoder with the original, matching and fast settings. All four comparisons verify input identity, counts and the worker revision.

With `--agreement`, the checker also pairs every request by trial, profile, group and client position. It checks that prompts and input lengths agree, then reports identical visible text, identical text plus reasoning, length and finish reason, and the subset with equal cache counts. It keeps the original control in this table. Concurrent completions can vary even on an unchanged worker. See the [code wave measurements](results/2026-12-13-studio/WAVES.md) for variation between repeated launches.

### How much faster would a whole request have to get?

In the cold results, `wall_budget` uses the sum of request times. The `median_budget` entries give exact fractions for the median. Each asks how much faster a single phase must run to make total time one tenth of the original. `first_only` scales the time from submission through first content. `after_first_only` scales the time from that event to completion. The other phase keeps its recorded time for every request. A null result means no finite speedup of that phase suffices.

The [calculator](compare_restarts.py) uses integer microseconds. If the variable phase takes a fraction `f` of its recorded time, every request time is a line `A + f B`. The median is continuous and nondecreasing in `f`. Unless the current run already meets the budget, the last feasible fraction must be where the middle line reaches the budget or, with an even number of requests, where the average of two middle lines does. The calculator enumerates those intersections as exact fractions, sorts them and checks the actual median at the boundary. This accounts for different requests moving into the middle as the phase gets faster.

## Run

Start the Mac server with the profile you intend to measure, wait for readiness, and set `CHECKPOINT` to the local MLX checkpoint directory. Run the client on the server host to minimize network timing effects. All prompts are synthetic. The default endpoint is `http://127.0.0.1:8080/v1` and the model is `qwen4`. Override them with `--url` and `--model`. The client reads `OPENAI_API_KEY` when the endpoint requires it.

```bash
.venv/bin/python benchmarks/metal/suite.py --output serial.jsonl basics sweep
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output contexts.jsonl formats bounds context sessions churn
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output reasoning.jsonl reasoning
```

The second command sends prompts above the default 128K limit as well as successful in-range requests. For the batched comparison, restart the worker with `--ple gpu --max-running 24 --ctx 147456`. The mixed workload needs space for a 138,944-token prompt and its output.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output batch.jsonl tools plain_json sweep overlap
```

For the 271K experiment, use a separate `--ple mmap --ctx 278528 --prompt-cache-mib 8192 --max-running 1` run. Return to the normal server profile afterwards.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output extended.jsonl extended
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output extended-output.jsonl extended_output
```

For the cache comparison, restart the normal serial worker with `--ple gpu --ctx 131072 --prompt-cache-entries 24 --prompt-cache-mib 4096` and repeat the eight-session workload.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output cache24.jsonl sessions code_effort
```

To compare scheduler chunk sizes on mixed traffic, repeat the batched profile with `--prefill-step-size 256`. Include its log when generating the summary.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output fair256.jsonl overlap
python3 benchmarks/metal/summarize.py serial.jsonl contexts.jsonl reasoning.jsonl \
  batch.jsonl extended.jsonl extended-output.jsonl cache24.jsonl fair256.jsonl > summary.json
```

Output files must be new. Each completed request is appended immediately, including failed requests. The summary also reads gzip-compressed JSONL. The raw rows record completion counts, server cache usage, finish reasons, synthetic final answers, HTTP errors, and monotonic arrival times for nonempty streaming events. Reasoning text is discarded.

See the [13 December results](results/2026-12-13-studio/) for per-file checks, prompt vocabulary trials, raw responses and a verifier.

## Code generation with 1–32 simultaneous clients

See the [Studio report](results/2026-12-13-studio/WAVES.md) for throughput, time to first text, pauses and repeatability with equal cache counts. The [code driver](code_waves.py) uses [upstream's concurrency workload](https://github.com/totally-tim/qwengine-dual-sparks/commit/c679a4366c6e328cc50443593e3d29954a6c4a72) with the MLX streaming client. It sends one wave at each of 1, 2, 3, 4, 8, 16, 24 and 32 clients. The first wave asks for project 1, the second for projects 1 and 2, and so on. Every request uses temperature zero, reasoning off and a 384-token limit. The worker and its cache persist between waves. There is no warm-up.

Each trial starts three workers in succession. The original and updated batched profiles allow 32 decoders with 256-token prefill steps. The matching profile takes the same submissions with one active decoder and 1,024-token steps. It can use speculation. Each has 32 cache entries under a 16 GiB budget. The [checker](compare_code_waves.py) compares all six orders, arrival times, cache counts and answer hashes. Each wave counts from barrier release through the last stream termination, including time in the queue. It also reports decode rates ending at the last text event for comparison with the upstream client.

Use a fresh output directory on an idle Studio. Set `CHECKPOINT` and `DRAFT` to the local model and draft directories. The original checkout only supplies the earlier engine. Keep the client and Python environment fixed.

```sh
b=benchmarks/metal
out=$(mktemp -d)
git archive 06a7e62 metal/qwengine_mlx | tar -x -C "$out"
for i in 1 2 3 4 5 6; do
  .venv/bin/python "$b/code_waves.py" --original "$out/metal" --candidate metal \
    --checkpoint "$CHECKPOINT" --draft "$DRAFT" --trial "$i" \
    --output "$out/trial-$i.json" || break
done
python3 -IS "$b/compare_code_waves.py" --candidate metal --table "$out"/trial-*.json
```

Removing `--table` shows the timing details. With the benchmark environment, add `--tokenizer "$CHECKPOINT"` to retokenize every prompt. Equality is a comparison to the original batch at the same client count. An exact match can still be incomplete Python. A new batch composition or a different prompt checkpoint can also change greedy decisions.

## Full-file edits

With the [combined profile](../../README.md#faster-generation-on-a-64-gb-m4-max) and `--match-greedy`, run the first command on a fresh server. It selects fast verification on each of the 18 cold edits. The next 18 code, prose and JSON requests omit the override. This checks the scope of the option on a single worker.

```bash
b=benchmarks/metal
.venv/bin/python "$b/edit_variants.py" --override-check --output overrides.jsonl
.venv/bin/python "$b/edit_variants.py" --output changes-matching.jsonl
.venv/bin/python "$b/edit_variants.py" --fast --output changes-fast.jsonl
```

Restart with an empty prompt cache between the last two commands to compare cold requests. Both use the same eight tasks, including a function move, comment removal and changes in several places. The expected results come from applying literal substitutions to `7fb00d9` in a full clone. The client records incorrect files too. Report both agreement with the original model and correctness against the expected files.

Add `--extra` to include six more files with two identifier changes each. The reference uses whole-word substitutions, including occurrences inside comments and strings. This is a stricter test than checking whether the code runs.

## Larger files and long histories

Run each command against a fresh matching worker. Use a full clone containing `7fb00d9` and the tokenizer from the model served by the worker.

```bash
b=benchmarks/metal
.venv/bin/python "$b/long_edits.py" --tokenizer "$CHECKPOINT" --output long-matching.jsonl
.venv/bin/python "$b/long_edits.py" --tokenizer "$CHECKPOINT" --fast --output long-fast.jsonl
```

To test saving a file before the first instruction changes, run the following on separate fresh workers. Each file has two different instructions after its closing fence. The first request should be cold. The second should reuse the prompt through the end of the code block. Check the contents of each returned file independently.

```bash
.venv/bin/python benchmarks/metal/long_edits.py --pairs --output pairs-matching.jsonl
.venv/bin/python benchmarks/metal/long_edits.py --pairs --fast --output pairs-fast.jsonl
```

In the long-history test, the first two requests after warmup rename a symbol throughout a C++ or CUDA file and return about 16,800 tokens each. The next four edit a 128-row Python file after a generated shipping ledger. Each ledger request runs twice with the same instructions to measure reuse of the entire prompt. The earlier revision tests change the instructions between requests. Separate the time to ingest a new ledger from the time to return the edited file.

## Regular output from one example

The [series client](series_suite.py) asks for a complete sequence from one example and a short instruction. The expected output is built separately on the client. It checks every line, including two requests with an exceptional value. For the two further sets, `--fresh 1` and `--fresh 2`, each worker receives four new sequences and two variations with two exceptions each. The second set crosses 1,000.

Run each command on a fresh server with `--prompt-cache-entries 0 --prompt-cache-mib 0`. For the original server at `06a7e62` use `--ple gpu`. The two other runs use the same GPU option with the [combined profile](../../README.md#faster-generation-on-a-64-gb-m4-max).

```bash
b=benchmarks/metal
.venv/bin/python "$b/series_suite.py" --output series.jsonl
.venv/bin/python "$b/series_suite.py" --fresh 1 --output first.jsonl
.venv/bin/python "$b/series_suite.py" --fresh 2 --reverse --output second.jsonl
```

Add `--fast` and use new output paths to request fast verification on the combined worker. For the two extra sets, run the workers in original, matching and fast order for the first, then reverse the worker order for the second. Both sets use temperature zero and a 6,144-token limit. Keep any incorrect files in the results.

## Matching verification across long copies

With the HTTP worker stopped, run the following against the pinned model.

```bash
.venv/bin/python benchmarks/metal/check_blocks.py "$CHECKPOINT" --wide --time
.venv/bin/python benchmarks/metal/check_blocks.py "$CHECKPOINT" --draft-time
```

The first command checks matching lookups of 9 to 128 positions against single-token execution. The second checks shorter blocks and times each draft width from two through eight with 840 supplied tokens, a multiple of every tested width. Both compare every retained logit and each active cache array after a full or partial commit. The wide timing trial reuses the same 3,411-token prefix and supplies 384 more tokens in blocks of different widths. It checks all greedy choices and final states before reporting the median of three timed trials at each width. These are verification rows per second, with perfect candidate input supplied for free. See the HTTP tests for actual generation.

## Cached continuations during long reads

On a fresh worker using the combined matching profile with the usual 1,024-token prompt steps, run

```bash
.venv/bin/python benchmarks/metal/cached_turn.py --tokenizer "$CHECKPOINT" --output turns.jsonl
```

The client seeds a 4,096-token checkpoint. It starts an unrelated 16K-token request and, one second later, sends a question using the saved state. Two trials add 513 prompt tokens and one repeats the seed. All three responses in each trial must include the three generated ledger values. Compare time to first content and total latency separately for the long scan and the short reply. Begin with an empty prompt cache for each server. For a second comparison with a live stream, start both servers in turn with `--max-running 3`, add `--batch-cached-turns` only on the second server, and add `--with-stream` to the client command. Choose a separate output file. These trials ask for 192 more prompt tokens or none, since the worker reads 256 at a time when batching.

To check a continuation that needs two 256-token steps, run this on both batched workers with empty caches. Choose a different output path each time. The three trials have 512, 257 and 384 tokens of unread input. Check the longest gap in the existing stream as well as time to first content in the cached reply.

```bash
.venv/bin/python benchmarks/metal/cached_turn.py --tokenizer "$CHECKPOINT" --two-steps --output split.jsonl
```

See [the measured times and costs for the older client](results/2026-12-13-studio/CACHED.md). With the HTTP worker stopped, this separate check cancels a paused reader, an active reply and queued requests. It verifies the output tokens after retrying.

```bash
.venv/bin/python benchmarks/metal/check_cancellation.py "$CHECKPOINT" --dflash-dir "$DFLASH"
```

## Timing every eligible matching block

For the [saved schedules and proof](results/2026-12-13-studio/LIMITS.md), the independent checker only needs Python. To repeat the GPU measurements on an idle Studio with the pinned checkpoint, use the following commands.

```bash
b=benchmarks/metal
.venv/bin/python "$b/verify_wide.py" wide.json.gz --measure "$CHECKPOINT" --work measurement --seconds 2700
.venv/bin/python "$b/verify_wide.py" wide.json.gz
.venv/bin/python "$b/check_serial_limit.py" wide.json.gz --source .
```

Repeat the first command with the same work directory until the table is complete. Omit `--seconds` to run in one session. Each completed offset is saved separately. A restart compares model configuration, device, engine and measurement code, buffer limits, reference text and token hashes. Expect several hours of GPU time. The last two commands only need NumPy and the saved data in the repository. The optional `--source .` compares the measured engine and timing code with the specified checkout. Omit it to check a table after changing the code.

The sweep covers each legal start and width through 128 on the six 384-token traces. It keeps the forced thinking delimiter separate. Within each offset the candidate widths run in a deterministic shuffle against independent copies of the same prefix. A final ordinary step advances the prefix. Cloning, prompt processing and forecasting are outside each measurement. The verifier checks every returned token against ordinary generation. The selected schedules then run without cloning three times apiece. A minimum for this table is exact under these conditions. Frequency changes, contention and different algorithms can give different times.

[Replay the selected paths](results/2026-12-13-studio/LIMITS.md#does-copying-the-state-change-the-result) with and without copying state. Run the current driver with the same engine code as the sweep. The second command checks saved results without MLX.

```bash
.venv/bin/python "$b/replay_wide.py" --measure "$CHECKPOINT" --pair wide.json.gz warm.json.gz
python3 -IS "$b/replay_wide.py" --pair wide.json.gz warm.json.gz
```

The final check in the sweep recomputes shortest paths in the opposite direction. It then makes the fastest measured block of each width available anywhere, removes the forced delimiter and allows the first event to carry up to 128 free tokens. A block can return any shorter prefix at no penalty, even when this means scoring past the end. It counts 383 tokens for streaming, even when several were already delivered in the first event. The calculation uses integer nanoseconds and exact fractions to compare against ten times the original median. With 128 free tokens, it also finds how many nanoseconds each operation would have to save for 10× to become possible. This bounds serial combinations of the measurements. Pipelining, new kernels and work moved before the first event can alter that bound.

## Fresh workers and the first visible event

[Run all six worker orders](restart_suite.py) with the prompt cache disabled. On each loaded worker the client sends the same 18 cold edits and 18 open-ended requests. The fast profile sets `"match_greedy":false` on **both** sets. These trials therefore check how often the fast option changes ordinary answers as well as how fast the edits run. Set `CHECKPOINT` and `DRAFT` to local directories. Use a full checkout on an idle Mac with enough memory to load one worker at a time.

```bash
b=benchmarks/metal
out=$(mktemp -d)
git archive 06a7e62 metal/qwengine_mlx | tar -x -C "$out"
for i in 1 2 3 4 5 6; do
  .venv/bin/python "$b/restart_suite.py" --original "$out/metal" --candidate metal \
    --checkpoint "$CHECKPOINT" --draft "$DRAFT" --trial "$i" --output "$out/order-$i.jsonl"
done
.venv/bin/python "$b/compare_restarts.py" "$out"/order-*.jsonl --candidate metal --tokenizer "$CHECKPOINT"
```

Add `--table` to format the comparison as Markdown. With a full Git checkout, the table can also be checked without MLX or third-party Python packages by omitting `--tokenizer` and running `python3 -IS "$b/compare_restarts.py" "$out"/order-*.jsonl --candidate metal --table`. The tokenizer adds an independent count of the input and expected output tokens.

The comparison reports all 108 paired requests per workload and profile. It also checks the least favorable combination for each of the 18 tasks. This pairs the **slowest new run** with the **fastest original run** of that same task across all six launches. It gives the original a one-microsecond shorter interval and the candidate a one-microsecond longer interval to cover the client’s timestamp rounding. The minimum uses exact fractions. This covers 648 possible pairings of the measurements, with no assumption that they are independent samples. A file qualifies for the strict 10× count only if every pairing reaches 10× and both builds always returned the expected bytes, finish reason and counts.

In the JSON summary, `decode_vs_10` and `wall_vs_10` compare the paired medians from each of the six launches against a 10× gain. Ties drop out of the two-sided sign test. Each order counts once. The [test assumes independent signs](results/2026-12-13-studio/UPSTREAM.md) and measures repeatability on these inputs.

The `wall_budget` fields use **sums** over the requests. Let `A` be the original total time, `F` the new time through each first event and `D` the new time afterward. Speeding up the second phase by a factor `g` gives `F + D/g`. To reach 10× by changing that phase alone, a run short of the target needs `g ≥ 10D/(A − 10F)`. Exchanging the two phases gives the other threshold. A value of one means the target is already met. A null value means the fixed phase alone uses the budget.

[Measure initial work](first_event.py) in a separate set of six matching runs. The client creates a marker after reading the first nonempty answer or reasoning event. The worker checks for that marker before each step. A step that has already started can finish for free in the calculation, including any uninterrupted chain of single-token lookahead. This deliberately overestimates the amount of free work. The two processes do not need synchronized clocks.

```bash
for i in 1 2 3 4 5 6; do
  .venv/bin/python "$b/first_event.py" --candidate metal --checkpoint "$CHECKPOINT" \
    --draft "$DRAFT" --trial "$i" --output "$out/marker-$i.jsonl"
done
python3 -IS "$b/check_first_event.py" "$out"/marker-*.jsonl
```

The [checker](check_first_event.py) first makes every measured segment available at any position, any number of times, with free truncation. It returns the cheapest serial schedule. It then allows fractions of a segment for proportional cost. If the fastest segment produces `w` tokens in `t` nanoseconds, even that more generous calculation must spend at least `k × t / w` nanoseconds on `k` remaining tokens. This follows by adding the time inequalities for all segments used. The checker reports the resulting rate and the minimum share of that time that would still need to be eliminated to reach 10×. Neither calculation restricts the speed of an unmeasured implementation.

With the complete archived data, `python3 -IS "$b/check_first_event.py" --full` adds both through-128 sweeps, the forecast study, the individual warm replay steps and the times for whole 384-token replays. The solver may use a complete replay as one operation. The fractional calculation can buy part of that replay at the same average time per token. The last comparison lengthens every original stream clock by one microsecond. It checks streaming gain with the largest observed allowance for work before the marker, and whole-request gain with free prompt processing and **all 384 tokens charged**. Both checks permit the same fastest measurements on every prompt.

## Greedy comparisons

On an idle M4 Max, set `DFLASH` to the local draft directory. The worker
disables the prompt cache, warms up once and generates exactly 512 tokens
per assignment. The default twelve prompts follow [upstream
ab5085e](https://github.com/totally-tim/qwengine-dual-sparks/blob/ab5085e/scripts/check_spec.py).
They include Japanese, Bengali and Arabic. Pass `--legacy-nine` to **both**
commands to reproduce the earlier nine-prompt set, including its original
assignment numbers. Set the same positive `--trial` on each invocation.

```bash
b=benchmarks/metal
.venv/bin/python "$b/check_greedy.py" "$CHECKPOINT" --trial 1 > ordinary.jsonl
.venv/bin/python "$b/check_greedy.py" "$CHECKPOINT" --trial 1 \
  --dflash-dir "$DFLASH" --prompt-lookup 768 --match-greedy \
  --reference ordinary.jsonl > matching.jsonl
```

The comparison checks full text, prompt and output lengths, termination,
zero cache hits and draft and lookup accounting. The output includes model
answers. Only publish synthetic runs.

The default `--draft-head full` scores all 248,320 tokens. To isolate the effect of including prompt tokens on a small draft head, repeat the second command with `--draft-head short` or `--draft-head supplemented`, giving each run a different output path. Both start with the first 49,120 token IDs and 32 reserved IDs. The second includes up to 512 additional IDs from this prompt. This matches the [upstream DFlash fallback](https://github.com/totally-tim/qwengine-dual-sparks/blob/ce2e04228076447fa83beb9ea6ecd86f8845803e/src/model/runtime.cpp#L123-L156) on two GPUs when there is no custom `draft-vocab.bin` or size override. On one GPU the upstream fallback uses 32,768 IDs. The target continues to score the entire vocabulary in every case.

## Metrics and checks

- TTFT runs from submitting the request to the first nonempty reasoning or content event. First-answer latency runs to the first non-whitespace content. Decode tokens/s uses (server completion tokens − 1) divided by the interval from first to last nonempty event. SSE events can bundle tokens, so per-event gaps approximate user-visible streaming gaps.
- Wave throughput includes queueing and prefill. It divides total completed tokens by wall time from the earliest submission to the last response end. Reported tail latencies use the nearest-rank percentile.
- Cold prefill is a client estimate using uncached prompt tokens divided by TTFT. Each long ledger has a fresh seed and three independent signed values near the beginning, middle and end. The warm test repeats the request immediately. Eight-session tests ask a new question in each conversation and weight prefix reuse by actual prompt tokens.
- Mixed traffic starts the long request once four short streams have emitted output (or the wait expires). The report verifies actual overlap from timestamps. Its gap statistics consider consecutive short-stream events that intersect the long request's prefill interval.
- The structured-format probes use a JSON object, 21 schema literals from the upstream unit tests, and four extra valid schemas. Five invalid cases test API behavior. An implementation that rejects the whole feature receives no schema-validation credit. Automatic tools are checked for exactly one function, the correct name, and an exact JSON argument object.
- The budget study increases the **total** completion allowance at high effort to 2,048, 8,192, then 16,384, stopping at the first natural completion per prompt. The JSON check demands 80 distinct IDs and all fields. The code check parses Python syntax and counts test functions without executing generated code. The prose check counts paragraphs of at least 20 words.

To reproduce the answer-recovery run, start the GPU-resident serial worker and run the following command. For the mixed-load repeat, run the `overlap` group against a worker with `--ple gpu --max-running 24 --ctx 147456`, using its default prefill step.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output high.jsonl answer_recovery
```

## Missing DGX workloads on the Studio

The [equivalents run](results/2026-12-08-equivalents/) covers a million-token source ledger, constrained JSON generation, and forced tool selection. The ledger runs against the ordinary service. The schema and forced-tool tests use an opt-in benchmark server with an additional HTTP route. It loads the same model once and shares the MLX scheduler with the ordinary route.

With the ordinary serial server running, run the ledger client. Set `CHECKPOINT` to the local tokenizer directory and `BASE` to the server origin, for example `http://127.0.0.1:8080`. The client writes 32 window responses, two reductions and the corpus manifest.

```bash
.venv/bin/python benchmarks/metal/equivalents.py corpus --url "$BASE/v1" \
  --tokenizer "$CHECKPOINT" --output corpus.jsonl
.venv/bin/python benchmarks/metal/equivalents.py newline --url "$BASE/v1" --output newline.jsonl
```

The portable C++ test suite checks masks against every token in the checkpoint vocabulary, including whitespace gaps from 0 to 32 bytes. It runs without loading model weights or starting a server. To compare the whitespace change with the original matcher, build both implementations against the same tests in a full clone.

```bash
out=$(mktemp -d)
git show b921239^:src/text/structured_output.cpp > "$out/control.cpp"
bash benchmarks/metal/build-matcher-tests.sh "$out" "$out/control.cpp"
for name in control test-matcher test-matcher control; do
  QWENGINE_TEST_TOKENIZER="$CHECKPOINT" "$out/$name"
done
```

To run only the current version, omit the second build argument and run `test-matcher`. The printed latency is the best of five warm observations per position on one 49-position JSON sample. It excludes model inference.

For the other workloads, stop the ordinary worker before starting the benchmark server on its port. On macOS with the Xcode command line tools, build the upstream C++ tokenizer and matcher against the same Python used by MLX. The two benchmark packages and the compiled module can live outside the runtime environment.

```bash
BENCH_BUILD="$(mktemp -d)"
.venv/bin/python -m pip install --target "$BENCH_BUILD" pybind11==3.1.0 jsonschema==4.26.0
export PYTHONPATH="$BENCH_BUILD"
PYTHON=.venv/bin/python sh benchmarks/metal/build-matcher.sh "$BENCH_BUILD"
.venv/bin/python benchmarks/metal/schema_server.py --model-dir "$CHECKPOINT" \
  --ple gpu --max-running 6 --host 127.0.0.1 --port 8080
```

The [`forced-prefixes` group](results/2026-12-13-studio/FORCED.md) exercises masks with a single permitted token, JSON generation and required and named tool calls. To repeat the timing comparison, start each benchmark worker with `--prompt-cache-entries 0 --prompt-cache-mib 0`. Use a fresh worker for each run.

From another terminal, run the clients serially with `BASE` set to the benchmark server origin. Use the same `BENCH_BUILD` path for scoring.

```bash
.venv/bin/python benchmarks/metal/equivalents.py structured --url "$BASE/benchmark/v1" --output structured.jsonl
.venv/bin/python benchmarks/metal/equivalents.py forced --url "$BASE/benchmark/v1" --output forced.jsonl
.venv/bin/python benchmarks/metal/equivalents.py forced-prefixes --url "$BASE/benchmark/v1" --output prefixes.jsonl
.venv/bin/python benchmarks/metal/equivalents.py tools --url "$BASE/v1" --output tools.jsonl
.venv/bin/python benchmarks/metal/equivalents.py newline-constrained --url "$BASE/benchmark/v1" --output newline-constrained.jsonl
PYTHONPATH="$BENCH_BUILD" .venv/bin/python benchmarks/metal/score_equivalents.py . > summary.json
```

The scorer accepts raw or gzip-compressed JSONL. It checks for missing or duplicate requests, independently validates each completed JSON value against Draft 2020-12, and scores the tool name and arguments in the API response. The named and required tool experiments use reasoning off. The JSON semantic tasks run at both off and high effort. After the benchmark, resume the ordinary server with its usual launch flags.

## Measuring single-stream generation

Run the same client on each server revision with the GPU-resident serial profile. Start a fresh worker for each revision. The `decode` group warms the worker, then repeats the code, prose and JSON prompts three times with reasoning off and high. Each request allows 384 generated tokens. The `decode_context` group reads three ledgers and immediately repeats each request against the prefix cache.

```bash
.venv/bin/python benchmarks/metal/suite.py --url "$BASE/v1" --tokenizer "$CHECKPOINT" \
  --output before.jsonl decode decode_context
# Restart with the candidate revision and the same launch flags.
.venv/bin/python benchmarks/metal/suite.py --url "$BASE/v1" --tokenizer "$CHECKPOINT" \
  --output after.jsonl decode decode_context
.venv/bin/python benchmarks/metal/compare_decode.py before.jsonl after.jsonl
```

The comparison reports median per-request generation speed from first to last nonempty stream event. It checks final text, the SHA-256 of streamed reasoning, completion token counts and finish reasons for every matched request. The long-context rows report first-token latency, cached token counts, decode throughput and retrieval accuracy separately.
