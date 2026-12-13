# Continuing a pattern when the example is out of date

A request for 176 SQL inserts can give one example and leave the rest to the model. The example and each new line share a long prefix. Returning to the first line predicts old numbers. Once the target has checked a full repeating block, the [new worker](https://github.com/kais58/qwengine-mlx/commit/a7e3d194629fdf599dabb29d1d9b26722df4235c) tries continuing that pattern first at the next step. A file copy already in progress still has priority. The target checks every proposal.

On the [ten tasks that revealed this problem](HISTORY.md#ten-short-descriptions), matching mode saved **12.3 seconds across 20 requests**. Almost all of the saving came from the four SQL requests. The other 16 took 101.10 seconds with the [previous worker](https://github.com/kais58/qwengine-mlx/commit/83f886d5681f3ed41f2037c59a14e3406f4972c7) and 101.13 seconds with this change.

## Two runs of the original sequences

Only the choice between the two proposals changed in the engine. Each timing run made ten requests in a fresh process, after a short warm-up with the prompt cache disabled. Runs A used the original task order. Runs B reversed it, with all four workers also in reverse order. All **80** timed replies were exact, including whitespace. A win means the new result for the same case and run had a higher decode rate.

| Mode and cases | Requests per version | Median tok/s, old → new | Pooled tok/s, old → new | Total seconds, old → new | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matching, SQL | 4 | 393.04 → 561.31 | 386.56 → 561.29 | 40.08 → 27.77 | 4 |
| Matching, other | 16 | 594.25 → 594.23 | 583.59 → 583.29 | 101.10 → 101.13 | 8 |
| Matching, all | 20 | 593.36 → 589.58 | 527.27 → 578.54 | 141.18 → 128.90 | 12 |
| Fast, all | 20 | 1,250.59 → 1,258.24 | 1,200.04 → 1,211.73 | 63.48 → 62.90 | 13 |

The median matching request slowed slightly. The pooled rate improved because it divides the total decode tokens by the total decode time, giving the two slow cases more weight. Compared with the [original engine](series-base.jsonl.gz) at 95.66 tokens/s and 37.820 s, the new matching median was 6.16× faster in decode and 6.06× faster overall. Fast mode reached **13.15×** in decode and **12.14×** overall. All 20 fast requests beat 10× on decode, with a minimum of 10.078×, and 18 did so overall. The longest gap between text events was 235 ms in matching mode and 530 ms in fast mode. These comparisons use the one original timing per task as the common reference for both runs.

| Worker | Matching | Fast |
| --- | --- | --- |
| Previous | [A](choice-old-matching-a.jsonl.gz), [B](choice-old-matching-b.jsonl.gz) | [A](choice-old-fast-a.jsonl.gz), [B](choice-old-fast-b.jsonl.gz) |
| New | [A](choice-new-matching-a.jsonl.gz), [B](choice-new-matching-b.jsonl.gz) | [A](choice-new-fast-a.jsonl.gz), [B](choice-new-fast-b.jsonl.gz) |

An [extra matching run](choice-old-probe.jsonl.gz) recorded [495 steps](choice-old-steps.jsonl.gz). On 72 occasions a fully accepted cycle was followed by a fresh match to the example. At all 72 positions, extending the cycle would have matched more output tokens. Summing the matched lengths at those positions gives 77 tokens for the original guesses and 8,906 for the alternative. The spans can overlap. The [new run](choice-new-probe.jsonl.gz) recorded [389 steps](choice-new-steps.jsonl.gz) with no such switches. These instrumented runs are excluded from timings.

## Twelve further requests

The [tasks](https://github.com/kais58/qwengine-mlx/commit/7a5cb3cc25064ee6ce989998e4c3b052f5b21b27) were set before the change above. The model saw one example line and a short instruction. The outputs were C macros, Markdown issue tables, JSON Lines and CSS. Four requests required changing exactly two specified entries. The six cases starting at 101 were followed by six starting at 901, which crossed 1,000. The second set reversed both the worker order and the task order.

Each of the ten processes used temperature zero, reasoning off, a 6,144-token limit and no prompt cache. A separate client built the expected outputs. A correct response had to stop naturally and match the entire requested text including fences and whitespace. The speed comparison counts each output token after the first and divides by the time from the first nonempty event to stream termination. Whole-request time includes the prompt.

**All twelve new fast requests beat 10× for both decode and total time.** The slowest gains were 10.54× and 10.28× on the issue table starting at 101 with two exceptions. All five workers returned identical output on every request. Each processed 113–142 input tokens per request and emitted 4,406–5,314 tokens, or 56,687 output tokens in total.

| Worker | Exact | Median tok/s | Pooled tok/s | Decode gain | Median total s | Wall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original](fresh-original.jsonl.gz) | 12/12 | 94.41 | 94.35 | — | 49.358 | — |
| [Previous matching](fresh-prior-matching.jsonl.gz) | 12/12 | 582.85 | 578.52 | 6.17× | 8.299 | 5.95× |
| [New matching](fresh-matching.jsonl.gz) | 12/12 | 583.19 | 582.22 | 6.18× | 8.144 | 6.06× |
| [Previous fast](fresh-prior-fast.jsonl.gz) | 12/12 | 1,265.33 | 1,219.24 | 13.40× | 4.035 | 12.23× |
| [New fast](fresh-fast.jsonl.gz) | 12/12 | 1,286.41 | 1,235.64 | 13.63× | 3.977 | 12.41× |

These gains compare medians with the original engine. In fast mode the eight uninterrupted sequences reached a median 1,337.45 tokens/s. The four with two exceptions each reached 1,091.79 tokens/s. The longest observed gap between text events was 72 ms on the original, 229 ms with new matching and 528 ms with new fast.

The previous fast worker also passed both 10× thresholds on all twelve. The last change had little effect here. Matching won six of twelve comparisons against the previous version, and total time fell from 99.78 to 99.15 seconds. Fast mode won nine of twelve and took 47.62 seconds in total, down from 48.25. Each version had only one attempt per task and mode. The [mixed open-ended workloads](HISTORY.md#new-code-prose-and-json) get much smaller gains.

## Recheck the results

From the checkout with the [benchmark environment](../../README.md), run both checkers. The local checkpoint adds token counts and replays the alternative prediction at every affected position. Model inference is unnecessary to check the saved streams.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
.venv/bin/python "$r/verify_choice.py" --check-edits "$CHECKPOINT"
.venv/bin/python "$r/verify_fresh.py" --check-edits "$CHECKPOINT"
```

To repeat the timings on the [same hardware and checkpoint](../2026-12-12-studio/), use the [series client](../../README.md#regular-output-from-one-example) and new output paths. The two speculative builds used `--ple gpu --dflash-dir "$DRAFT" --prompt-lookup 768 --match-greedy`. Send `--fast` to the client for the override. The original engine at `06a7e62` used only `--ple gpu` and the disabled cache flags.

- For the ten original tasks, run previous matching, new matching, new fast and previous fast. Reverse this order and add `--reverse` for the second set. Run the [step observer](../../history_audit.py) separately on the two matching workers.
- For the further tasks, run original, previous matching, new matching, new fast and previous fast with `--fresh 1`. Then reverse that order and pass `--fresh 2 --reverse`.
