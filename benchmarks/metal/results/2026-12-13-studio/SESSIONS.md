# Reusing long documents on the M4 Max

**On 432 requests, total throughput increased from 31.49 to 97.24 tokens/s.** When a request followed an earlier one about the same document, the worker started the visible answer within 22.21 seconds for 95% of requests, down from 99.60 seconds. The updated worker matched all 120 original temperature-zero replies, including their reasoning digests.

Each trial used 20,950 to 21,078 input tokens per request. The [original](sessions-original.jsonl.gz), [previous](sessions-previous.jsonl.gz) and [updated](sessions-candidate.jsonl.gz) workers each produced 290,304 tokens in the full-length comparison. All 1,296 responses included visible text.

## How to read the results

A first read starts with a loaded model and no stored input for that document. For each follow-up, the client resends the entire document with a different request at the end. This is a test of reading long inputs. For [file edits](FILES.md), the output also repeats parts of the input.

Total tok/s includes prompt processing and queueing across a group of clients. Decode tok/s is the median for individual streams after the first nonempty event. Reuse is the share of **all input tokens** served from cache. The two latency columns give the 95th percentile time in seconds from group release. The first event may contain reasoning. The answer column measures the wait for visible text.

| Workload | Worker | Hits | Reused input | Elapsed s | Total tok/s | Decode tok/s | First event p95 s | Answer p95 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Original | 0/432 | 0.00% | 9,220.213 | 31.49 | 81.93 | 97.631 | 99.591 |
| All | Previous | 301/432 | 69.33% | 4,141.569 | 70.10 | 106.36 | 43.160 | 44.705 |
| All | Updated | 408/432 | 92.05% | 2,985.444 | 97.24 | 106.45 | 27.200 | 28.776 |
| First read | Original | 0/24 | 0.00% | 507.147 | 31.80 | 84.63 | 55.535 | 57.517 |
| First read | Previous | 0/24 | 0.00% | 411.190 | 39.22 | 130.56 | 46.556 | 48.134 |
| First read | Updated | 0/24 | 0.00% | 411.346 | 39.21 | 130.42 | 46.856 | 48.432 |
| Follow-up | Original | 0/408 | 0.00% | 8,713.066 | 31.47 | 81.91 | 97.668 | 99.599 |
| Follow-up | Previous | 301/408 | 73.40% | 3,730.379 | 73.50 | 106.32 | 42.926 | 44.256 |
| Follow-up | Updated | 408/408 | 97.46% | 2,574.099 | 106.51 | 106.41 | 20.631 | 22.205 |

The updated build was **3.09× faster overall** than the original, **1.23×** on first reads and **3.38×** on follow-ups. These ratios pool tokens and elapsed times. The median of eight paired overall gains was 3.09× too. The cache changes alone raised overall throughput **1.39×** over the previous build and follow-up throughput **1.45×**. The first-read rate barely changed.

Against each earlier worker, the update won all eight paired trials overall and all eight on follow-ups. For each comparison the two-sided sign test gives *p* = 0.0078125, treating a full trial as the unit. On first reads it beat the previous worker four times out of eight. The 95th percentile of each stream’s longest pause increased from 35.6 ms on the original worker to 69.0 ms on the update.

The [comparison tool](../../compare_sessions.py) normally requires equal prefix reuse. Here the purpose is to compare different caches, so we explicitly allow that difference. All 24 first reads had zero reused tokens across all three workers. Every follow-up had a different reuse count on the updated worker than on either of the others.

The [checker](../../compare_sessions.py) reconstructs each prompt and searches for the exact cached token sequence in earlier inputs when given the tokenizer. Within a concurrent group it requires the source response to have ended before the reusing stream’s first event, leaving more than one microsecond between them for clock rounding. In trial eight, the fifth request of the eleventh group finished 173.457 ms before the second request first produced content. Its 20,911-token prefix explains the reported hit even though the client stored that second request earlier in the results.

## What changed

A user asks about a different task after a long, identical document. With the [previous worker](https://github.com/kais58/qwengine-mlx/commit/fa1483a8bd10bf5dfd1c03d31858ab2cb90ce577) a useful checkpoint could be lost as new requests arrived. A hit copied the state without moving the entry to the recent end of the eviction list. The [updated worker](https://github.com/kais58/qwengine-mlx/commit/f8d0699bcccdc05ccae58d7edcc03e66b7e2da55) refreshes a hit. On a long first read it can also save an existing 1,024-token boundary at least 256 tokens before the end. This leaves room for the final question to change and preserves the order and sizes of the input chunks.

[These two cache changes](https://github.com/kais58/qwengine-mlx/commit/c3aa022c611d584aca90a06e9ab304febf0a6135) are the only engine differences between previous and updated. Both use matching generation, prompt lookup at 768 and the draft. The [original](https://github.com/kais58/qwengine-mlx/commit/06a7e6215fb47967278319009af75f879f9f3d70) has neither proposal source. Each worker serves one active decoder and uses GPU-resident embeddings. Its cache has 32 slots and a 16 GiB budget. These measurements isolate a change that predates the later kernels. The optional [chat history setting](TURNS.md) does not participate.

Of the previous worker’s 120 deterministic replies, all 24 first reads and the 15 follow-ups that missed the cache matched the original. **All 81 hits changed both the answer and reasoning.** With the updated policy all 96 deterministic hits matched. Sampling can produce different text even with an identical prefix, so we include those requests in time and token totals only.

## Sampled replies that ended early

The fixed-length check requires exactly 672 generated tokens and a length finish. Three temperature-one answers ended with a normal stop. The updated worker stopped at 468 tokens on prose in trial five, the original at 456 on prose in trial six, and the previous worker at 375 on JSON in trial eight.

We kept [each entire first attempt](sessions-early.jsonl.gz) and restarted that worker for all 54 requests in its trial. The other two workers kept their original observations. All three repeats reached the full length. Repeating an entire trial can change the cache history, so the second analysis puts the initial observations back and divides the actual number of generated tokens by elapsed time.

Including every first attempt gave 31.47 tokens/s on the original (290,088 tokens), 70.49 on the previous build (290,007 tokens) and 97.25 on the update (290,100 tokens). The improvement over the original was again **3.09×**. The updated worker matched 120 of 120 deterministic replies on both analyses. The previous build matched 41 of 120 on first attempts and 39 of 120 after the repeats.

## Why the cache boundary matters

The previous build sometimes reused a few hundred more input tokens. That change in where the worker resumes can change the size of the next matrix product and the order of its floating-point additions. Matching during generation cannot restore a prompt state that has already changed. The updated cache keeps the earlier 20,480-token boundary in all 408 follow-ups.

The repeat of trial eight on the previous worker provides a direct comparison on the same build. One prose request went from a miss to reusing 20,908 input tokens and one code request went from a miss to reusing 20,909. Both answers and reasoning digests changed. The other 13 greedy requests kept the same cached lengths and gave identical replies. This comparison includes changes in request order within a group. It does not isolate the exact arithmetic operation that first differed.

## Checking the release

A [separate replay](../../replay_sessions.py) sent only the five greedy groups from each trial to a fresh [release worker](https://github.com/kais58/qwengine-mlx/commit/3498ace61be4989335f51aea68bdfe7110862b0e). The 120 messages, sampling settings and token limits matched the uncached reference. Dropping the sampled groups changes the load and cache history, so the [release replay](sessions-release.jsonl.gz) checks output agreement separately from the speed comparison.

All 120 responses contained visible text and reproduced both the original answer and reasoning digest. The release read 24 prompts from scratch and reused exactly 20,480 tokens on each of the 96 follow-ups. The complete comparison with sampled traffic above used the earlier cache test build.

## Reproducing the session workload

The [Mac client](../../session_suite.py) follows [upstream c680a08](https://github.com/totally-tim/qwengine-dual-sparks/commit/c680a08a9e3727b504d74921247f70186e32a34d). Each trial uses three new synthetic warehouse documents. Requests cycle through them and vary a suffix that asks for code, JSON or prose. They explicitly tell the model to ignore the warehouse data. This measures serving repeated inputs. It cannot establish factual accuracy or completion of the requested programs.

Each fresh process handles 18 groups of 1–6 simultaneous clients, 54 requests in total. A barrier releases each group and the next group waits for every stream to end. The first three requests introduce the three documents. The remaining 51 have a document in common with a previous request. Low reasoning uses part of the 672-token allowance. Every fourth group starting at zero uses temperature zero. The others sample with temperature 1, top-p 0.95 and top-k 20. We compare answer and reasoning digests separately from whether the answer started.

We add the time from each barrier release to the last response in that group. Dividing the sum of all generated tokens by that elapsed time measures aggregate throughput including prompt reading, reasoning and queueing. The 95th percentile uses the nearest rank over individual requests from barrier release. The first event can contain reasoning. The first answer requires visible text.

Each trial uses the same driver and requests for all three builds. Trials 1–4 used the following orders, repeated for trials 5–8.

1. Previous, original, updated
2. Updated, original, previous
3. Original, previous, updated
4. Updated, previous, original

## Check the saved data

These checks read the archives without loading model weights. Adding `--check-prompts "$CHECKPOINT"` with the virtual environment's Python retokenizes each prompt and verifies that the reported prefix existed in an earlier input.

```sh
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
for name in previous original
do
  python3 -IS "$b/compare_sessions.py" --check-driver --allow-cache-change --require-aligned-hits \
    --before "$r/sessions-$name.jsonl.gz" --after "$r/sessions-candidate.jsonl.gz"
done
```

For a new measurement, start a fresh worker for each trial and build in the order above. Set `ENGINE` to the build's `metal` directory and run the same client from the benchmark checkout throughout. For the original, omit the final line of draft, lookup and matching options. In a second terminal set `NAME` and `TRIAL` and run the client after the server reports ready.

```sh
PYTHONPATH="$ENGINE" .venv/bin/python -P -c 'from qwengine_mlx.server import main; main()' \
  --host 127.0.0.1 --port 5877 --model-dir "$CHECKPOINT" --ple gpu \
  --max-running 1 --prompt-cache-entries 32 --prompt-cache-mib 16384 \
  --match-greedy --prompt-lookup 768 --dflash-dir "$DRAFT"

.venv/bin/python benchmarks/metal/session_suite.py --url http://127.0.0.1:5877/v1 \
  --trial "$TRIAL" --tokens 672 --output "$NAME-$TRIAL.jsonl"
```

To check the recorded release replay, then repeat it with the matching build and a local draft, use the same trial numbers as above.

```sh
base=$(mktemp -d)
git archive 3498ace -- metal/qwengine_mlx | tar -x -C "$base"
python3 -IS "$b/replay_sessions.py" --candidate "$base/metal" \
  --reference "$r/sessions-original.jsonl.gz" "$r/sessions-release.jsonl.gz"
.venv/bin/python "$b/replay_sessions.py" --candidate "$base/metal" --trial "$TRIAL" \
  --checkpoint "$CHECKPOINT" --draft "$DRAFT" --output "greedy-$TRIAL.jsonl"
```

The [combined checker](verify_sessions.py) recomputes both sets of results, the printed table, the cache changes on the repeats and the release replay. The second invocation also verifies the tokenizer and each claimed prefix.

```sh
python3 -IS "$r/verify_sessions.py"
.venv/bin/python "$r/verify_sessions.py" --tokenizer "$CHECKPOINT"
```
