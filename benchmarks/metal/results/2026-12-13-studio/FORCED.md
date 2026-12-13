# Forced tokens on the Mac benchmark server

The [upstream change](https://github.com/totally-tim/qwengine-dual-sparks/commit/ce2e04228076447fa83beb9ea6ecd86f8845803e) avoids sampling a known prompt token. It can also retire certain completed grammar requests on the host. The [Mac adaptation](https://github.com/kais58/qwengine-mlx/commit/dde58e62587807cc2e2632cb136ee7717c27f8d5) reduced the median time for one client requesting a specific function from **428.78 to 417.09 ms**. This affects the optional `/benchmark/v1` route. The [ordinary chat service](RELEASE.md#through-the-normal-service) has no schema matcher.

## What the server can skip

An unmodified greedy request sometimes allows just one token. For example, the first few tokens of the string opening a named function call are fixed. In that case the [processor](../../schema_server.py) gives that token a score of zero and all other tokens a score of negative infinity. This gives the same normalized probability as keeping only the model's score for that token. The new scores do not depend on the output projection. When all rows are forced, MLX can leave that projection out of the evaluated graph.

If two function names are still possible at a branch, the worker scores the allowed tokens normally. The same holds for a grammar with several legal stop tokens. Requests with reasoning, sampling, log probabilities or other score processors take the original path. Every eighth position keeps a normal evaluation to limit how much cache work can be deferred.

After the grammar consumes a stop token and finishes, the decoder can skip scoring an unused lookahead. MLX-LM still removes the row and evaluates the cache it will store. The Mac worker needs those updates for the next request. The [tests](../../../../metal/tests/test_forced.py) check the cache evaluation interval, exact normalized scores, multiple-token choices, stop conditions and when the shortcut is disabled.

## Measurements

We launched four fresh benchmark workers with the same model, six decoding slots, and prompt caching disabled. The order was [control](forced-before-1.jsonl.gz), [new](forced-after-1.jsonl.gz), [new](forced-after-2.jsonl.gz), [control](forced-before-2.jsonl.gz). Both versions used the same target engine. Only the schema processor changed. Each run contained 98 requests with synthetic data.

The table gives median whole-request latency in milliseconds, including the prompt. A wave has six clients requesting tools at the same time. The last column combines the two trials of the new code. All 98 requests agreed across all four runs on status, returned text, tool names and arguments, finish and usage. Random tool call IDs are excluded.

| Workload | Requests per run | Control 1 | New 1 | New 2 | Control 2 | Control median | New median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One client, named tool | 18 | 428.67 | 415.79 | 417.82 | 429.65 | 428.78 | 417.09 |
| Wave, named tool | 6 | 1,808.97 | 1,799.56 | 1,792.73 | 1,822.23 | 1,822.23 | 1,792.73 |
| Wave, any required tool | 6 | 1,748.96 | 1,728.97 | 1,733.57 | 1,758.62 | 1,753.80 | 1,733.57 |
| Array of 64 integers | 7 | 1,348.27 | 1,340.19 | 1,334.79 | 1,345.00 | 1,346.63 | 1,335.21 |
| JSON shapes | 26 | 198.83 | 195.27 | 195.75 | 198.75 | 198.75 | 195.37 |
| JSON values, reasoning off | 13 | 177.43 | 171.87 | 171.76 | 175.79 | 176.61 | 171.82 |
| JSON values, high reasoning | 13 | 487.40 | 485.15 | 486.80 | 484.31 | 485.85 | 485.89 |

All 18 single-client calls selected the requested function with the expected city. The client never executed a tool. Nine more requests covered invalid inputs, conflicting instructions and a schema with `allOf`. The six expected rejections returned HTTP 400. High reasoning kept the original path and showed almost identical latency. Two runs per version give a check on direction and scale. Small differences can vary with the machine's load.

Before testing the shortcut we separately compared [68ea485](schema-before.jsonl.gz) and [3fba9dc](schema-after.jsonl.gz) on the first 80 requests. All 74 successful responses and six expected rejections agreed. Of 28 cases with a specified JSON value, **26 were correct**. At each reasoning setting the model missed the same string containing a line feed. The output was valid JSON. The decoded string still differed from the request.

## Reproduction

Build the [benchmark server and its C++ matcher](../../README.md#missing-dgx-workloads-on-the-studio) and run it with `--max-running 6 --prompt-cache-entries 0 --prompt-cache-mib 0`. Use the same client for both versions. To reproduce the control, use the schema server at [35d607c](https://github.com/kais58/qwengine-mlx/commit/35d607c28f28cc363982c97eb6d0d63d97d343ab). Choose a new output file for every run.

```bash
b=benchmarks/metal
.venv/bin/python "$b/equivalents.py" forced-prefixes --url "$BASE/benchmark/v1" --output prefixes.jsonl
.venv/bin/python "$b/results/2026-12-13-studio/verify_forced.py"
.venv/bin/python "$b/results/2026-12-13-studio/verify_service.py"
```

The final two commands check the published data locally without contacting the server.
