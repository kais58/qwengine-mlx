# A new question after the same chat

If a conversation already contains an assistant reply, a user can ask several independent questions about that history. The [previous prompt change](RENDER.md) avoids tokenizing parts of a prompt twice. This [additional change](https://github.com/kais58/qwengine-mlx/commit/0d924d36636da1e97c70a78829cbc4b87c13f2c1) saves model state just after the final user header. When the next prompt starts with the same token IDs, the worker can skip the common history on the GPU.

For this checkpoint the Studio profile uses a single decoder, 1,024-token input steps and prompt lookup. It looks for an assistant turn followed by a short user turn and the assistant generation header. The input must fit in 32,768 tokens, the requested answer in 128 tokens, and the varying tail in 256 prefill tokens. The history must add at least 64 uncached tokens. An existing checkpoint or file boundary can take priority. The [selection code](../../../../metal/qwengine_mlx/prefix_cache.py) checks these conditions.

## What the worker saves

Shape changes can affect floating-point rounding. The worker processes the same first prompt, saves the full result, then reconstructs the state at the earlier boundary. The [model check](../../check_chat_cache.py) first compared every logit and 102 active state arrays against an ordinary read of the enclosing chunk. It then changed the question and compared both histories at the cut. The [three cases](chat-cache.jsonl.gz) agreed on every retained logit and all 102 arrays in each comparison of model states.

| Input tokens | History saved | Logits checked on initial read | Arrays that differed if the history was read separately |
| ---: | ---: | ---: | ---: |
| 114 | 89 | 28,060,160 | 98 of 102 |
| 754 | 729 | 186,984,960 | 90 of 102 |
| 3,635 | 3,610 | 139,555,840 | 0 of 102 |

The final column is a control. It shows why the implementation keeps the original input step size even when an earlier boundary would be useful. The last case starts its measured chunk after 3,072 tokens.

## Eight runs of the upstream workload

The [benchmark](../../turn_suite.py) follows [upstream d99bbd2](https://github.com/totally-tim/qwengine-dual-sparks/commit/d99bbd20b89e90c88716ced0178f6d0a37cf2c6f). The [test](../../../../metal/tests/test_turns.py) checks the fingerprint of all 2,464 request and target pairs across eight trials. Four builds ran in fresh processes with 32 cache entries and 16 GiB available. Their order rotated so each build appeared twice in each position.

- **Original** uses [06a7e62](https://github.com/kais58/qwengine-mlx/commit/06a7e6215fb47967278319009af75f879f9f3d70).
- **Previous** uses [056479f](https://github.com/kais58/qwengine-mlx/commit/056479fcd9bbf6754966dba08008d06dc2e7daf9).
- **Render** uses [b06ccbf](https://github.com/kais58/qwengine-mlx/commit/b06ccbfcd95f0f8cf66b5b4012ce998c5118bf4e), which reuses token IDs during the template probe.
- **History** uses [ebfa0fb](https://github.com/kais58/qwengine-mlx/commit/ebfa0fbc6f88a8791d0d39ea6470866d861fa423), which also saves model state before the question.

Each run has six token counting cases and five question sets. The questions ask for one digit with temperature zero and an output limit of one token. Speculative decoding is inactive for these short replies. The [saved results](turns.jsonl.gz) include the first question in the correctness totals and exclude it from repeat timings. Within each process the repeat statistic is the median of the nine later questions. The table gives the median of the eight process medians.

The first three builds produced the same 400 replies, with **385 correct**. The history worker matched 395 replies. It corrected one of the errors and introduced four, leaving **382 correct**. All five changes occurred after reusing a checkpoint, in trials 3, 6 and 8. A correct prefix alone does not ensure the final decision stays identical when the suffix is evaluated in a different shape.

| Prompt tokens | Original ms | Previous ms | Render ms | History ms | History tokens reused per repeat |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 102.628 | 92.802 | 92.706 | 92.846 | 0 |
| 114 | 176.275 | 155.584 | 155.273 | 64.783 | 89 |
| 754 | 498.996 | 442.737 | 442.803 | 70.563 | 729 |
| 3,635 | 2,263.897 | 85.344 | 83.674 | 86.393 | 3,610 |
| 51 | 103.087 | 92.432 | 92.392 | 92.405 | 0 |

The largest repeat speedup relative to the original was 26.2× on the 3,635-token input. This is the waiting time for one token with a cached history. **It measures response latency.** It cannot establish a sustained decode rate. Compared with render alone, the new checkpoint was slightly slower on the typical repeat at this length. It saved a full second read on the first follow-up.

| Input of 3,635 tokens | Original | Previous | Render | History |
| --- | ---: | ---: | ---: | ---: |
| First question, s | 2.264 | 2.009 | 2.006 | 2.019 |
| First changed question, s | 2.259 | 2.012 | 2.011 | 0.096 |
| All ten replies, s | 22.683 | 4.712 | 4.696 | 2.807 |

Without the new checkpoint, both intermediate builds needed two requests to learn which prefix stayed the same. They then reused 3,614 tokens on the next eight. The history worker could reuse 3,610 tokens starting on the second request. Over the entire test, each worker saw 368,320 input tokens. The original evaluated them all. The previous and render builds evaluated 137,024 each. The history worker evaluated 49,504.

Across all five sizes, median time for the 50 replies per process fell from 31.542 s originally to 12.571 s with render and 6.555 s with history. This sums the 50 HTTP times in each run, including errors and initial reads. Token counting is separate. For the 3,635-token input, the median single count went from 14.917 ms on the previous worker to 13.024 ms with render and 12.964 ms with history. The median time for four simultaneous counts went from 43.855 to 43.080 and 43.042 ms respectively. The `/tokenize` endpoint exists only in the benchmark worker.

## Release check

The [release](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e) puts the extra checkpoint behind `--cache-chat-history`. The default leaves it off. This setting belongs to the server because a saved checkpoint can outlive the request that created it. Sending `"match_greedy":false` for one file leaves the history setting unchanged.

A [second comparison](../../check_turn_mode.py) ran the same build sixteen times. Every trial used one worker with the default and one with the option enabled, reversing the order on even trials. Both used `--match-greedy`. The [records](turn-modes.jsonl.gz) include every reply, cached length and input digest.

| Setting | Correct | Same as original | Same as corresponding pilot | Median total for 50 replies |
| --- | ---: | ---: | ---: | ---: |
| Default | 385/400 | 400/400 | 400/400 | 12.565 s |
| Extra checkpoint | 382/400 | 395/400 | 400/400 | 6.529 s |

The extra checkpoint reproduced all five earlier changes at the same positions. There was one in the 114-token conversation, three in the 754-token conversation and one in the 3,635-token conversation. The Studio keeps the default. The option can still help a separate server where users prefer shorter waits and can check the answers.

## Repeat the checks

The [audit](../../compare_turns.py) runs with standard Python. It reconstructs every request, checks the expected digits, validates the cache counts and checks the source fingerprint of the benchmark driver.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
python3 -IS "$b/compare_turns.py" --check-driver \
  --check-state "$r/chat-cache.jsonl.gz" "$r/turns.jsonl.gz"
```

For new measurements, use the [pinned Studio environment](../2026-12-12-studio/) with the four worker checkouts above. Supply the appropriate source path and profile for each trial, using `original`, `previous`, `render` and `history`. Run in the order returned by `turn_suite.order(trial)`. The following example measures the history worker for trial one. Run the model state check with that same build installed.

```bash
.venv/bin/python "$b/turn_suite.py" --trial 1 --profile history \
  --source "$HISTORY/metal" --checkpoint "$CHECKPOINT" --draft "$DRAFT" \
  --output history-1.json
.venv/bin/python "$b/check_chat_cache.py" "$CHECKPOINT"
```

To check the two modes on the same release, pass its source directory. To collect fresh data, use trial numbers 1 through 8, with a new output directory for the set. Each trial runs both settings.

```bash
python3 -IS "$b/check_turn_mode.py" --baseline "$r/turns.jsonl.gz" \
  --candidate "$RELEASE/metal" "$r/turn-modes.jsonl.gz"
for i in 1 2 3 4 5 6 7 8
do
  .venv/bin/python "$b/check_turn_mode.py" --measure "$RELEASE/metal" \
    --checkpoint "$CHECKPOINT" --draft "$DRAFT" --trial "$i" --output switch-results
done
```
