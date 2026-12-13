# Running the public DGX Spark client on the Mac Studio

Matching mode raised median single-client throughput for new Python code from **102.1 to 147.5 tokens/s**. Four concurrent clients got **138.7 tokens/s combined**, up from 99.0. All **120 replies** matched across builds, including five misses on a long retrieval question.

The [upstream report](https://github.com/totally-tim/qwengine-dual-sparks/commit/5f24fcfcdeb0d31aec2b7b6b170ab03e119bf9cf) pointed to a [public Python client](https://github.com/claidler/qwen4-35b-a3b-dgx-spark/blob/ee317684887a06d1b357a7f11bbb6fb6eb44e5cc/bench_qwen4.py). We ran that client unchanged on **two Mac builds**. These results answer how the same Studio handles those requests after the update. They cannot rank the Studio against a machine with different weights, tokenizer, server or GPU count.

Eight [paired trials](spark.jsonl.gz) started fresh workers in alternating order. Each trial used a different salt, fixed across its two workers. Each worker received a warm-up, two 512-token requests in each reasoning setting, groups of two and four simultaneous 512-token requests, a long Python input, two follow-ups and a weather tool request. Temperature was zero. Both workers had room for 32 cache entries up to 16 GiB. The candidate used the matching default, prompt lookup and the draft. The optional chat-history checkpoint was off.

The [Mac driver](../../spark_suite.py) checked the client SHA-256 before executing it, left the client's HTTP bodies and clocks intact, and captured stream chunks for grading after timing. The [checker](../../compare_spark.py) can regenerate all 120 request bodies offline. It checks the question pairing, worker digests, usage, client medians and aggregate rates. The Mac server has no `/metrics` exporter for the client's draft-acceptance and step-time fields. We ignore those values.

## What the clocks measure

The first four rows give tokens per second. For each single-client run the client divides 511 by the time between the first and last answer or reasoning event. It takes the median of two requests. The other reports here usually time through stream termination. For two or four simultaneous requests the client counts all generated tokens over the whole group's wall time, including queueing. These figures measure total throughput with one active decoder.

The last three rows give time in seconds from sending the request to the first nonempty event. The table compares the median of eight trials per build. The change column uses the median of eight paired percentage changes. A win means more tokens per second or a shorter wait.

| Measurement | [Original](https://github.com/kais58/qwengine-mlx/commit/06a7e62) | [Matching](https://github.com/kais58/qwengine-mlx/commit/3498ace) | Paired change | Wins |
| --- | ---: | ---: | ---: | ---: |
| Python, reasoning off | 102.125 | 147.515 | +44.64% | 8/8 |
| Python, low reasoning | 101.570 | 142.540 | +39.79% | 8/8 |
| Two clients, aggregate | 99.355 | 132.060 | +33.54% | 8/8 |
| Four clients, aggregate | 99.040 | 138.720 | +39.65% | 8/8 |
| First read, 43,135 tokens | 28.0375 | 24.3465 | −13.16% | 8/8 |
| First follow-up, 43,174 tokens | 0.1980 | 0.1455 | −26.65% | 8/8 |
| Wrapper request, 43,222 tokens | 0.2070 | 0.1555 | −25.53% | 8/8 |

## What came back

The original and matching builds each emitted 46,941 tokens across 120 requests including warm-ups. Each pair had the same visible answer, reasoning, tool functions and arguments, finish reason and token count. The comparison excludes generated tool call IDs.

| Check | Each build | Limitation |
| --- | ---: | --- |
| Module 142, capacity 3,438 and lifetime 82 | 3/8 | All eight replies hit the 384-token cap. Both builds missed at least one value in trials 1, 3, 6, 7 and 8. |
| Module 77, capacity 2,333 and lifetime 77 | 8/8 | One reply hit the 256-token cap. |
| Module 19, wrapper mentions `RLock` | 7/8 | Six replies hit the 256-token cap. None repeated the supplied `Checked turn` placeholder. |
| Weather tool for Seattle | 8/8 | This checks the request to the tool. |

The retrieval check looks for both values as standalone numbers in the visible answer, so a file name containing `077` earns no credit for a lifetime of 77. The first task asks for two numbers and a benchmark. The follow-up asks just for two numbers. The client supplies its own short assistant messages between turns. It does not pass the model's preceding answer back to the worker. No wrapper code was executed. A mention of `RLock` alone does not establish thread safety. The weather check requires exactly one `get_weather` call with Seattle as its sole city argument and the correct finish reason. No tool was invoked.

The first read had zero cached tokens in every trial. Both workers reused 43,134 tokens for the next question and 43,173 for the wrapper. No other request had a cache hit. All 80 short coding requests per worker reached the specified 512-token cap. The rate on those requests measures generation of a prefix. It says nothing about whether a complete cache implementation would pass its tests.

## Recheck or rerun

Check the archived worker with Git and the Python standard library. With a local copy of the [pinned client](https://github.com/claidler/qwen4-35b-a3b-dgx-spark/blob/ee317684887a06d1b357a7f11bbb6fb6eb44e5cc/bench_qwen4.py), pass `--client` too. That option runs the client with an in-memory recorder for HTTP.

```sh
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
base=$(mktemp -d)
git archive 3498ace -- metal/qwengine_mlx | tar -x -C "$base"
python3 -IS "$b/compare_spark.py" --candidate "$base/metal" "$r/spark.jsonl.gz"
python3 -IS "$b/compare_spark.py" --candidate "$base/metal" "$r/spark.jsonl.gz" \
  --client "$CLIENT"
```

On an idle Studio with the [original](https://github.com/kais58/qwengine-mlx/commit/06a7e62) source in a separate checkout, use fresh output names. `ORIGINAL` points to its `metal` directory.

```sh
for i in 1 2 3 4 5 6 7 8
do
  .venv/bin/python "$b/spark_suite.py" --client "$CLIENT" --trial "$i" \
    --original "$ORIGINAL" --candidate "$base/metal" --checkpoint "$CHECKPOINT" \
    --draft "$DRAFT" --output "spark-$i.json" || break
done
python3 -IS "$b/compare_spark.py" --candidate "$base/metal" spark-[1-8].json
```
