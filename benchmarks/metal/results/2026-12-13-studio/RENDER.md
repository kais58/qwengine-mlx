# Reusing prompt tokens during template checks

A cache hit on the GPU still starts with work on the CPU. MLX-LM renders the actual conversation and probes an alternate turn to find where it can save a checkpoint. For a long file, tokenizing both versions means doing the same work twice.

The [change](https://github.com/kais58/qwengine-mlx/commit/6a106993b33e3acd69f7b752d4822c47b27f1fd1) leaves the actual prompt intact. The worker checks for the pinned tokenizer and a complete end-of-turn marker near the end of an input of at least 1,024 tokens. If the alternate text agrees through that marker it reuses the IDs up to the marker and tokenizes the rest. When the check fails, the worker renders the complete probe. The saved IDs last for one render on one thread. Requests with tool definitions or custom template options take the original route.

## CPU time before inference

The [CPU test](../../check_render.py) used the real tokenizer on the Studio. It checked the complete rendered request, token IDs, text or reasoning state and checkpoint positions, then checked 44 requests sent concurrently through the chat route up to the GPU submission point. Every result agreed. The [saved timings](render.jsonl.gz) have 12 pairs per case with alternating order.

| Input | Tokens | Original ms | With reuse ms | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Short question | 25 | 0.224 | 0.229 | 3/12 |
| Short edit | 1,626 | 1.737 | 1.012 | 12/12 |
| Longer edit | 4,595 | 4.588 | 2.500 | 12/12 |
| Archive | 20,950 | 24.914 | 13.102 | 12/12 |
| Ledger | 123,948 | 132.327 | 69.457 | 12/12 |
| Unicode and embedded markers | 2,826 | 1.673 | 1.077 | 12/12 |
| Earlier assistant reply | 2,846 | 1.801 | 1.199 | 12/12 |
| Result from a tool | 2,853 | 2.704 | 1.509 | 12/12 |

The times are medians and exclude GPU work. A short question had no reusable probe and took about five microseconds longer. The remaining checks covered an initial system message, tool definitions and a custom template option. The test compared both probes for the system and tool-result cases.

## Through the HTTP server

The [client](../../render_suite.py) tested the [previous worker](https://github.com/kais58/qwengine-mlx/commit/056479fcd9bbf6754966dba08008d06dc2e7daf9) and [updated worker](https://github.com/kais58/qwengine-mlx/commit/b06ccbfcd95f0f8cf66b5b4012ce998c5118bf4e) in four pairs of fresh processes, reversing the order on even trials. Each process first answered a small warm-up prompt. It then received a request with an eight-token limit followed by twelve identical repetitions, for each input. The longest ledger ran in trials one and four, once in each order. Both workers used the same matching settings with 32 checkpoints and a 16 GiB cache. These short replies used ordinary decoding.

The [364 streams](render-http.jsonl.gz) agreed on prompt, answer and reasoning digests, eight output tokens and a length stop for each input. The 28 initial requests had no cache hit. All 336 repeats reused every input token except the last. Times below are medians over the repeats. The first event is the first nonempty piece of text or reasoning. Total time includes stream termination.

| Prompt | Repeats per build | First event ms, old → new | Total ms, old → new | Faster process pairs by total time |
| --- | ---: | ---: | ---: | ---: |
| Short | 48 | 26.485 → 26.344 | 76.514 → 76.513 | 3/4 |
| Edit | 48 | 27.146 → 27.133 | 80.031 → 80.014 | 3/4 |
| Archive | 48 | 74.535 → 62.733 | 125.353 → 113.638 | 4/4 |
| Ledger | 24 | 273.346 → 221.916 | 354.682 → 303.043 | 2/2 |

The largest saving came on the ledger. The first event arrived **51 ms earlier** and the complete request finished about 52 ms sooner. The median wait for the first event fell by 56 ms in one ledger pair and 47 ms in the other. The small prompts barely changed.

The CPU saving is small next to a full model read on a cache miss. For example, the median first event on the initial ledger read took 75.654 s before and 75.514 s after the change, with only two observations per build. These repetitions use the *identical* question. The [independent file edits](RELEASE.md) keep the original file and change the instruction.

## Repeat the checks

The [saved-data audit](verify_render.py) runs with standard Python. To reconstruct and hash every prompt, add `--check-inputs "$CHECKPOINT"` in the MLX environment. A new timing run requires the [pinned model, draft and MLX environment](../../README.md) and the two release source trees above. Supply the directory containing each worker’s `qwengine_mlx` package.

```bash
b=benchmarks/metal
python3 -IS "$b/results/2026-12-13-studio/verify_render.py"
.venv/bin/python "$b/check_render.py" "$CHECKPOINT"
for i in 1 2 3 4
do
  .venv/bin/python "$b/render_suite.py" \
    --previous "$PREVIOUS/metal" --candidate "$UPDATED/metal" \
    --checkpoint "$CHECKPOINT" --draft "$DRAFT" \
    --trial "$i" --output "render-$i.jsonl"
done
```
