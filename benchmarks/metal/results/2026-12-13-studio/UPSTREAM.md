# Adapting changes from the two-Spark engine

We reviewed the [17 changes](https://github.com/totally-tim/qwengine-dual-sparks/compare/ce2e04228076447fa83beb9ea6ecd86f8845803e...d99bbd20b89e90c88716ced0178f6d0a37cf2c6f) through [`d99bbd2`](https://github.com/totally-tim/qwengine-dual-sparks/commit/d99bbd20b89e90c88716ced0178f6d0a37cf2c6f). The earlier [forced-token test](FORCED.md) covers [`ce2e042`](https://github.com/totally-tim/qwengine-dual-sparks/commit/ce2e04228076447fa83beb9ea6ecd86f8845803e). The upstream engine splits a model across two NVIDIA GPUs. The Studio uses a single M4 Max, MLX, affine 4-bit weights and a different tokenizer implementation. The comparisons here use Mac workers on both sides.

A [later change to JSON whitespace](https://github.com/totally-tim/qwengine-dual-sparks/commit/c67defcd80ea6c27d99ae8bb446baf4f1e3cfd3b) also applies to the [optional schema endpoint](FORCED.md). The [C++ matcher](../../../../src/text/structured_output.cpp) uses the largest remaining byte allowance over active grammar paths. Tokens containing both whitespace and punctuation still go through the parser. The [host tests](../../../../tests/test_structured_output.cpp) compare every mask bit with the byte-by-byte reference. [Mean mask time](FORCED.md#building-the-json-mask) fell from 39.41 to 15.67 µs on the Studio.

## Changes to generation

| Upstream | Mac implementation | Check |
| --- | --- | --- |
| [`630edb8`](https://github.com/totally-tim/qwengine-dual-sparks/commit/630edb892e1130310427a0a0081b125dde2682bc) and [`f97840e`](https://github.com/totally-tim/qwengine-dual-sparks/commit/f97840e3233c76b3fa4ae4afc8d16b2a8e1097f5) | The [DeltaNet update](../../../../metal/qwengine_mlx/delta.py) keeps projections from the speculative pass. After a partial match, it rebuilds only the accepted recurrent state. The [sampler](../../../../metal/qwengine_mlx/speculative.py) skips work on a copied span when the filters leave one certain choice. | [State and sampling measurements](UPDATE.md) include the truncated state, convolution windows and every skipped vocabulary sort. [Block tests](../../check_blocks.py) also compare the next prediction. The linear decoder has no inactive tree nodes. |
| [`34f8126`](https://github.com/totally-tim/qwengine-dual-sparks/commit/34f81266048773e7d9febf8aaae416f585517f33) | The [prompt index](../../../../metal/qwengine_mlx/speculative.py) stores one endpoint per six-token suffix and checks nearby positions after a change. [Answer history](../../../../metal/qwengine_mlx/history.py) also proposes repeated passages and counters. The target still decides each token. | [Index timings and ten sequence tasks](HISTORY.md), [twelve further requests](SEQUENCES.md#twelve-further-requests) and [two exceptions](../../series_suite.py). |
| [`1ae2a23`](https://github.com/totally-tim/qwengine-dual-sparks/commit/1ae2a23fddb3740a4d1e7a37f2365ce45094e0ee) | The file proposer recognizes tagged inputs, quoted fields, numeric changes and several explicit renames. It can start at the first agreeing token and stop at the end of the source. | [Eight paired trials and a prompt-order test](FILES.md) check [proposals](../../check_file_guesses.py) and [complete replies](../../compare_lookup.py) separately. |
| [`870bdaf`](https://github.com/totally-tim/qwengine-dual-sparks/commit/870bdaf10bd98a7d3d91f73a0e93a5b0016b4748) | The [ordered projection](../../../../metal/qwengine_mlx/verify_qmv.metal) reduces independent outputs together while keeping the order of additions within each output. | [Paired block timings, logits and state](KERNELS.md#keeping-the-same-greedy-decision). |
| [`b1f2895`](https://github.com/totally-tim/qwengine-dual-sparks/commit/b1f289556330d9ae4ae5e1a2dc5f15b97e6743fc) | For dense attention through 2,048 positions, [the indexer](../../../../metal/qwengine_mlx/indexer.py) computes only keys during eligible single-token and ordered verification calls. A wider prefill keeps the full projection because changing the shape can change rounding. | [Key comparison](KERNELS.md#three-smaller-experiments) and tests across the switch to sparse attention. |
| [`fc5f34e`](https://github.com/totally-tim/qwengine-dual-sparks/commit/fc5f34ebf7b93868927312a7b85dcf82e9f474ca) | [Test](../../check_shortcuts.py) alternate expert layouts and a separate GPU stream for shared work. The [Metal expert kernel](../../../../metal/qwengine_mlx/expert_qmm.metal) skips rows with no assigned tokens. | [Separate layout and stream timings](KERNELS.md#three-smaller-experiments) and [full prompt timings](KERNELS.md#preparing-prompts-and-checking-long-proposals). |
| [`9de5e1e`](https://github.com/totally-tim/qwengine-dual-sparks/commit/9de5e1e16a199c6ba55b9d6c4af0d50b1f51b0e9) | [Long prompts](../../../../metal/qwengine_mlx/indexer.py) queue groups of 256 queries for the largest score matrices. [Full-model timings](PREFILL.md) ruled out waiting between groups. | [Peak allocation, selected positions and complete model state](../../check_score_memory.py). |
| [`4ead38a`](https://github.com/totally-tim/qwengine-dual-sparks/commit/4ead38a786869e13af136054b2cd0e5705e09c14) | [Fuse the shared down projection](../../../../metal/qwengine_mlx/shared_down.metal) with the routed output for eligible wide blocks. Keep the intermediate rounding used by MLX. | [All eligible widths, full prompts and three consecutive blocks](SHARED.md). |
| [`cebe075`](https://github.com/totally-tim/qwengine-dual-sparks/commit/cebe075e975c11a9906199db3454d6b7d59aac7f) | Evaluate narrower groups of lanes in the recurrent update. The Studio normally reads 1,024 tokens per prefill step. The two-Spark change targets 2,048. | The [recurrent trials](PREFILL.md#recurrent-updates) favored the existing implementation at 1,024 and 2,048 positions. |
| [`964b099`](https://github.com/totally-tim/qwengine-dual-sparks/commit/964b09907cbe5ca989af1da40fb5ed1dc2ecfd72) | The change selects GB10 code at build time. | The Apple path compiles Metal and has no CUDA host dispatch. |

## Changes to request handling

| Upstream | What the Mac tests exercise |
| --- | --- |
| [`c680a08`](https://github.com/totally-tim/qwengine-dual-sparks/commit/c680a08a9e3727b504d74921247f70186e32a34d) | [Synchronized waves](../../session_suite.py) alternate one to six clients. Reusing a saved prompt refreshes its cache entry. An aligned checkpoint before the last question lets several requests share a long read. [Compare](../../compare_sessions.py) the replies as well as the times. |
| [`14e97a1`](https://github.com/totally-tim/qwengine-dual-sparks/commit/14e97a1e50ba5669826015e2bc7975c92e88b9e7) and [`9babc5d`](https://github.com/totally-tim/qwengine-dual-sparks/commit/9babc5da4364cf3bb8b7b6c9dd3755cdb26f1681) | [Concurrent edits](../../dispatch_suite.py) arrive during two new warehouse scans. A long scan can admit up to three short cache hits, with a limit on their combined work. [Eight paired runs](DISPATCH.md) include [grades](../../compare_dispatch.py), time to answer and how many edits finish before the last scan chunk. |
| [`e4b4e39`](https://github.com/totally-tim/qwengine-dual-sparks/commit/e4b4e39229f66815012b40cd35e4a704cc82ea21) and [`6156636`](https://github.com/totally-tim/qwengine-dual-sparks/commit/61566368fe7bb9b9ddf327f0db27f62fab39a841) | The [server](../../../../metal/qwengine_mlx/render.py) keeps the original chat template and Rust tokenizer. With an exact tokenizer fingerprint and a shared turn boundary, it can reuse token IDs for the second rendering that locates a checkpoint. [Check](../../check_render.py) the real and hypothetical inputs including concurrent requests. |
| [`d99bbd2`](https://github.com/totally-tim/qwengine-dual-sparks/commit/d99bbd20b89e90c88716ced0178f6d0a37cf2c6f) | The [cache](../../../../metal/qwengine_mlx/prefix_cache.py) can optionally save the history up to the final user header before a short question. The [paired trials](TURNS.md) found five changed replies, so the option is off by default. Token counting uses a [benchmark endpoint](../../turn_suite.py). |

The [public benchmark report at 5f24fcf](https://github.com/totally-tim/qwengine-dual-sparks/commit/5f24fcfcdeb0d31aec2b7b6b170ab03e119bf9cf) uses a [separate client](https://github.com/claidler/qwen4-35b-a3b-dgx-spark/blob/ee317684887a06d1b357a7f11bbb6fb6eb44e5cc/bench_qwen4.py). The [Mac driver](../../spark_suite.py) runs that exact client, captures the streams in memory, then checks the replies and usage after timing. [Eight pairs](SPARK.md) reproduced all 120 replies, including five retrieval misses. The [checker](../../compare_spark.py) regenerates the client requests and checks the summary. Its single-stream clock ends at the last content event. The concurrent rate covers the entire group.

In [36ffce0](https://github.com/totally-tim/qwengine-dual-sparks/commit/36ffce01402e4e2e932ef54fb612693a4d4f491d), the profiler started using the server’s own dispatch decisions. Our [path check](../../check_attention_paths.py) observes the index, cache update and attention calls on a fresh HTTP worker. This distinguishes a forced component comparison from the code paths taken by a request. The observer leaves the engine modules in place and does no timing.

## Attention paths on a real request

Four [recorded requests](observed-paths.json.gz) used a fresh [matching worker](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e) with prompt caching disabled. Only the 192-row update set `"match_greedy": false`. All ten full-attention layers took the same path within each of the **273 passes**. The observer checked this before keeping one row per pass. Each row gives the starting position, input width, verification limit and sequence of calls. Speculative blocks can overlap if the target rejects a guess.

| Request | Input tokens | Generated tokens | Observed index work, in passes |
| --- | ---: | ---: | --- |
| Write Python code | 49 | 384 | 1 full projection and 90 updates of keys alone |
| Update a 64-row file | 1,627 | 1,548 | 2 full projections, 4 updates of keys alone and 11 rankings |
| Update a 192-row file, fast | 4,602 | 4,523 | 12 full projections and 2 rankings |
| Update a file after a ledger | 123,948 | 3,046 | 15 full projections, 82 matrix scores, 25 tiled scores and 29 rankings |

The 64-row update reached position 1,947 before a 128-position check. That pass ran [dense attention](../../../../metal/qwengine_mlx/attention.py) on the first 101 positions and indexed attention on the last 27. The wide checks on the fast request used MLX sparse attention. The [split score calculation](PREFILL.md) first appeared for 1,024 rows starting at 98,304 on the ledger. Its final 43-row prompt chunk used a single matrix again.

The three files matched their independent targets in full. The code reply reached its 384-token cap and matched the ordinary reply. This verifies which calls ran and checks the answers. Use the uninstrumented trials for speed.

```sh
b=benchmarks/metal
python3 -IS "$b/check_attention_paths.py" --candidate metal \
  "$b/results/2026-12-13-studio/observed-paths.json.gz"
.venv/bin/python "$b/check_attention_paths.py" --candidate metal \
  --checkpoint "$CHECKPOINT" --draft "$DRAFT" paths.json
```

## How to interpret the tests

A correct file requires all expected bytes, including unchanged lines. An answer that matches ordinary decoding can still fail the task. A cache hit saves time reading the input. Token generation speed measures a different part of the request. For this reason the HTTP tests retain the first event and the end of the stream, and the [restart comparison](../../compare_restarts.py) disables the prompt cache entirely.
