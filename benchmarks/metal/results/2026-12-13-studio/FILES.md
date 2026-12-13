# The upstream short-file benchmark on the M4 Max

**The fast worker reached 396.91 tokens/s including prompt time**, up from 92.93 on the original. Matching reached 159.09. Four worker configurations returned the same 32 greedy answers, but seven files were wrong. Moving the edit instruction below the file raised accuracy from **25/32 to 32/32** in both modes on the new worker.

## Running the upstream file workload

The [client](../../lookup_suite.py) adapts [upstream 1ae2a23](https://github.com/totally-tim/qwengine-dual-sparks/commit/1ae2a23fddb3740a4d1e7a37f2365ce45094e0ee) to a single M4 Max. Each of eight trials ran four fresh workers in a balanced order. Every worker received four greedy and four sampled requests. Each set used new values for an SQL migration, a Python registry with one substitution, a registry with four substitutions and a CSV file. The instruction preceded the source. All four workers received identical requests within each trial. Temperature was zero or one, reasoning was off and every request had a 1,120-token cap.

Each configuration received 43,383 input tokens across 64 requests. The targets totaled 38,193 tokens, including stops. Every request had zero cached tokens. The [comparison](../../compare_lookup.py) checks each complete reply, including whitespace, the stop reason and the expected token count. The model may produce a different answer when sampled, even on the same build. We kept the timing of every incorrect answer.

**Here tok/s includes reading the prompt.** The client counts all generated tokens and divides by elapsed time for the complete non-streaming requests in a trial, then reports the median over eight trials. The worker is loaded before timing. The count of decode steps excludes the first token, which is emitted during prompt processing.

| Worker | Exact | All tok/s | Greedy exact | Greedy tok/s | Sampled exact | Sampled tok/s | Decode steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original](files-original.jsonl.gz) | 50/64 | 92.93 | 25/32 | 92.96 | 25/32 | 92.85 | 38,133 |
| [Previous fast](files-previous.jsonl.gz) | 48/64 | 302.88 | 25/32 | 287.16 | 23/32 | 315.12 | 909 |
| [Matching](files-matching.jsonl.gz) | 50/64 | 159.09 | 25/32 | 252.65 | 25/32 | 116.02 | 19,515 |
| [Fast](files-fast.jsonl.gz) | 51/64 | 396.91 | 25/32 | 335.51 | 26/32 | 357.74 | 637 |

The median of the eight paired speed ratios against the original was **1.71× for matching and 4.28× for fast**. Both won all eight pairs. New fast beat previous fast eight times too, with a median paired gain of 21.48%. Pooling all requests gives 411.36 seconds on the original, 120.24 on previous fast, 235.98 on matching and 97.67 on new fast. The shorter files have 451–655 expected tokens, so the time spent reading the prompt matters more than on the [large rewrites](RELEASE.md).

All four workers gave the same 32 greedy replies. Each passed all 16 SQL and CSV copies, seven of eight four-field edits and **two of eight single-field edits**. A whole file can fail even when its token count is correct. On sampled requests matching reproduced 25 original answers and fast reproduced 27. These counts measure agreement. Correctness is scored independently in the table.

Matching uses ordinary single-token steps on sampled requests. Greedy requests took 449 steps in matching mode and 358 in fast mode, down from 19,064 on the original. On all 64 requests the new fast worker accepted 35,785 of 71,368 lookup proposals and 1,709 of 1,890 draft proposals. The target model still decides each token. A correct proposal can be rejected if the model prefers a different output.

## Does it help to put the instruction last?

A separate [controlled test](../../order_files.py) moved the original instruction from above the tagged source to below it. The source text, instruction and expected output stayed identical. The test repeated all 32 greedy tasks in both orders on the same matching worker, first with one setting and then the other according to a balanced schedule. Fast requests used `"match_greedy": false`. Each of the four combinations ran twice in each position for each file type. The [128 measurements](order-files.jsonl.gz) had **zero prompt cache hits**, so they isolate order from the [savings on shared files](RELEASE.md).

With the instruction first, the worker reproduced all 64 earlier greedy responses across the two modes. Every error was the same kind. Qwen replaced `locale_` by `primary_` in **all 22 quoted values**, even though the request named just one or four. The [audit](verify_files.py) reconstructs that transformation and compares the full string with the recorded incorrect answer. Moving the instruction to the end fixed all seven errors in each mode and lost none of the previous successes.

| Mode | First in the message | Exact | Total time, s | Pooled tok/s | Time on the same 25 successes, s |
| --- | --- | ---: | ---: | ---: | ---: |
| Matching | Instruction | 25/32 | 68.806 | 277.53 | 34.196 |
| Matching | File | 32/32 | 44.803 | 426.22 | 34.154 |
| Fast | Instruction | 25/32 | 50.252 | 380.01 | 21.042 |
| Fast | File | 32/32 | 27.492 | 694.59 | 20.999 |

Each row covers 21,698 input tokens and 19,096 generated tokens. Prompt and reply lengths matched within each pair. The table divides the total output count by the sum of all 32 HTTP times. **Almost all the time savings came from the seven corrected files.** The original 25 successes took about the same time in either order. This is one experiment on synthetic files at temperature zero. The server leaves the user's message order intact.

## How much of the file can the predictor propose?

This [replay](../../check_file_guesses.py) isolates the predictor. It gives the worker the first expected token. From then on the worker sees the prompt and the completed prefix. A separate checker knows the desired file. It keeps each agreeing span, supplies the next correct token if one is needed, and repeats. The checker allows guesses beyond the final line so it can catch overruns. **No model runs in this test.** The full request measurements above check whether Qwen actually follows the instruction.

The [saved counts](file-guesses.json) cover 108 files at each width. The table groups 18 cold edits, 64 upstream requests, 12 independent follow-ups and six paired renames. These 100 tasks have 113,904 tokens left after the first token of each file. The other eight tasks require more varied transformations and are reported separately.

| Predictor at width 768 | Blocks | Single steps without a guess | Rejections inside a file | Tokens guessed past the end |
| --- | ---: | ---: | ---: | ---: |
| [Earlier worker](https://github.com/kais58/qwengine-mlx/commit/84998d79b77b3aaf070957e28dc3105bf8e75efd) | 402 | 1,176 | 99 | 1,192 |
| [Tagged files and four substitutions](https://github.com/kais58/qwengine-mlx/commit/e547f1bc8821efb52ce619f64b6e0aad1b6efddc) | 286 | 696 | 21 | 1,192 |
| [Early probe](https://github.com/kais58/qwengine-mlx/commit/19874dc6c5bdea4da2de3bd2fe0b5773287eaf53) and [field substitutions](https://github.com/kais58/qwengine-mlx/commit/97801a67d1faea0d59164c7f4393c0b972d24a71) | 281 | 88 | 12 | 1,192 |
| [Retokenize edited lines](https://github.com/kais58/qwengine-mlx/commit/175aca8ac03ac1fac69a51d94f6e2f2e9322354e) | 269 | 0 | 0 | 1,192 |
| [Stop at the source boundary](https://github.com/kais58/qwengine-mlx/commit/6bb1edca791e1c56c488528be1ffc71e1c665334) | 269 | 0 | 0 | 0 |

At width 768 the final predictor matched 113,735 of 113,735 proposals. The checker supplied the remaining 169 tokens at block boundaries. At the default matching width of 128 the same files took 994 blocks with 113,010 matching proposals and 894 extra tokens. In actual generation the model can disagree at any point, including the first token.

The [eight harder changes](../../edit_variants.py) include deleting lines, inserting annotations and moving a function. At width 768 there were still 19 rejections inside the files and 137 single steps without a guess. The predictor matched 6,895 of 9,457 proposals. At width 128 it matched 6,868 of 8,004. Shorter guesses can reduce wasted work on complicated changes.

## Repeating the checks

The [checker](verify_files.py) reconstructs all inputs and expected outputs from the Git history. With the local tokenizer it also repeats the final predictor replay and checks the input and output counts.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
.venv/bin/python "$r/verify_files.py" --tokenizer "$CHECKPOINT"
.venv/bin/python "$b/check_file_guesses.py" "$CHECKPOINT"
```

Use fresh output paths on each launch. The [worker](../../lookup_worker.py) records counts for one request at a time. For the original at `06a7e62`, drop the draft, lookup and matching flags and set the client profile to `original`. Set `PYTHONPATH` to the selected checkout’s `metal` directory before launching the worker script from the current benchmark tree. The earlier fast worker at `84998d7` and the new fast worker omit only `--match-greedy` and use profile `fast`. Use these commands for the new matching worker at `3498ace`, running the [client](../../lookup_suite.py) in a second terminal after the server is ready.

```bash
.venv/bin/python benchmarks/metal/lookup_worker.py work.jsonl \
  --model-dir "$CHECKPOINT" --host 127.0.0.1 --port 5877 --max-running 1 \
  --ple gpu --prompt-cache-entries 0 --prompt-cache-mib 0 \
  --dflash-dir "$DRAFT" --prompt-lookup 768 --match-greedy

.venv/bin/python benchmarks/metal/lookup_suite.py --tokenizer "$CHECKPOINT" \
  --output matching-1.jsonl --work work.jsonl --trial 1 --profile matching
```

For trials 1–4, take the list original, matching, previous fast and fast. Rotate it left by the trial number minus one, then run entries 1, 2, 4 and 3 of the rotated list. Trials 5–8 reverse the corresponding order from trials 1–4. Stop each worker before loading the next. The [comparison script](../../compare_lookup.py) checks the prompt digests, answer digests, token counts, cache state and work done.

To check the ordering experiment from the saved file and then rerun it on a fresh worker, extract the recorded build from the current checkout. The checker compares every answer digest against regenerated target files or the saved incorrect text. The measurement command also rechecks the tokenizer.

```sh
base=$(mktemp -d)
git archive 3498ace -- metal/qwengine_mlx | tar -x -C "$base"
python3 -IS "$b/order_files.py" --reference "$r" --candidate "$base/metal" "$r/order-files.jsonl.gz"
.venv/bin/python "$b/order_files.py" --measure --reference "$r" --candidate "$base/metal" \
  --checkpoint "$CHECKPOINT" --draft "$DRAFT" file-order.jsonl
```
