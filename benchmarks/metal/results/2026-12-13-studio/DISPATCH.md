# Serving short edits during a long read

**All 48 edits finished before the last input chunk of the long read.** Previously none did. On the Mac Studio, giving those edits time on the decoder cut their median completion time from 13.29 to 2.63 seconds. The long reads took about three seconds longer. Both builds returned the same correct text on **304 of 304 requests**.

## Eight paired trials

| Measurement | Previous | Updated |
| --- | ---: | ---: |
| Short edits completed early | 0/48 | 48/48 |
| Short edit, first text | 13.014 s | 2.352 s |
| Short edit, complete | 13.293 s | 2.630 s |
| Long scan, first text | 11.782 s | 14.863 s |
| Long scan, complete | 12.061 s | 15.140 s |
| First 30 requests, complete | 2.267 s | 2.265 s |
| Correct replies per minute | 23.556 | 23.558 |
| Time across all groups | 774.424 s | 774.107 s |

Latency is the median of eight per-trial medians from sending the request to the first nonempty event or end of the response. The short edits were 4.75–5.08× faster to complete across the eight pairs. The rate is the median number correct per minute per trial. The stopwatch for each group starts when its clients are released and ends with its last response. It excludes worker startup, prompt calibration and gaps before the next group.

The scheduling change improved the rate in three of eight pairs. The median ratio of correct replies per minute was 0.9999×. The main benefit was reducing how long other clients had to wait. Both workers saw 6,566,904 input tokens, including 5,406,720 cached tokens. Each generated 10,343 tokens. All 304 streams per worker finished with a stop.

## Tasks and clocks

The [upstream workload](https://github.com/totally-tim/qwengine-dual-sparks/commit/14e97a1e50ba5669826015e2bc7975c92e88b9e7) asks for a JSON object containing a depot number, a route and two ordered pairs of package and quantity. The [generator](../../dispatch_work.py) changes the route and quantities while preserving a 20,480-token prefix. The checker detects old quantities, a stale route, swapped loads, wrong types, hidden reasoning and incomplete streams.

Each trial sent 38 requests in twelve groups to one process. The first ten groups started three clients together, first reading three documents and then changing the tails. In each of the final two groups, a new client started a long scan. Three other clients submitted revisions to familiar documents 250, 450 and 650 ms later. Their new input lengths were 384, 644 and 933 tokens in one group, then 933, 1,745 and 2,140 in the other. Each client requested at most 96 output tokens at temperature zero.

The [previous worker](https://github.com/kais58/qwengine-mlx/commit/feed6e20857fc799f80099b33b0654f4852f5ae8) and [updated worker](https://github.com/kais58/qwengine-mlx/commit/7503d5178be847118e71ebecbc29ae4b92a5757b) used the same model, 32 cache entries, a 16 GiB cache budget and a single active decoder. The only engine difference was [when to serve a cached request](https://github.com/kais58/qwengine-mlx/commit/4f121e19be83d68bf05ced9cbeacf54e5d70b849). Every trial launched both builds from scratch, running the previous worker first on odd trials and the new one first on even trials.

The [worker observer](../../dispatch_worker.py) and [HTTP client](../../dispatch_suite.py) ran on the same Mac with a common monotonic clock. The observer recorded each input chunk as it was submitted. An edit counted as early only if its HTTP stream ended **before submission of the scan’s final input chunk began**. The GPU can execute submitted work later. All the edits had to arrive while the new prompt was being read. The [checker](../../compare_dispatch.py) verifies the input lengths, timestamps, generation counts and text in every trial.

For a long read of 16,384–32,768 tokens with 1,024-token steps, the scheduler can admit three unrelated cache hits, each asking for up to 128 output tokens. Each hit can have up to three more chunks of input to read. All hits together can add up to six input chunks. The older read gets a turn between interruptions. Other workloads have [tighter limits](../../../../README.md#serve-on-the-mac).

## Repeat the checks

The [comparison](../../compare_dispatch.py) reads the 16 compressed recordings below. Supplying the pinned tokenizer rebuilds the input token sequences and checks the hashes of both raw text and rendered requests.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
.venv/bin/python "$b/compare_dispatch.py" --series "$r" --tokenizer "$CHECKPOINT"
```

To repeat the benchmark, install each worker revision in its own environment. Use the same client and observer code in both runs. Start an isolated worker on loopback with a new progress file each time. From another terminal on the same Mac, run the client once and stop the worker before the next trial. Set `TRIAL` to the trial number from 1 to 8 and choose new output filenames.

```bash
.venv/bin/python benchmarks/metal/dispatch_worker.py progress.jsonl \
  --model-dir "$CHECKPOINT" --host 127.0.0.1 --port 8080 --ple gpu \
  --prompt-cache-entries 32 --prompt-cache-mib 16384 --max-running 1 \
  --match-greedy --prompt-lookup 768 --dflash-dir "$DRAFT"

.venv/bin/python benchmarks/metal/dispatch_suite.py --trial "$TRIAL" \
  --url http://127.0.0.1:8080/v1 --tokenizer "$CHECKPOINT" \
  --progress progress.jsonl --output trial.jsonl
```

| Trial | Previous | Updated |
| ---: | --- | --- |
| 1 | [Previous 1](dispatch-previous-1.jsonl.gz) | [Updated 1](dispatch-candidate-1.jsonl.gz) |
| 2 | [Previous 2](dispatch-previous-2.jsonl.gz) | [Updated 2](dispatch-candidate-2.jsonl.gz) |
| 3 | [Previous 3](dispatch-previous-3.jsonl.gz) | [Updated 3](dispatch-candidate-3.jsonl.gz) |
| 4 | [Previous 4](dispatch-previous-4.jsonl.gz) | [Updated 4](dispatch-candidate-4.jsonl.gz) |
| 5 | [Previous 5](dispatch-previous-5.jsonl.gz) | [Updated 5](dispatch-candidate-5.jsonl.gz) |
| 6 | [Previous 6](dispatch-previous-6.jsonl.gz) | [Updated 6](dispatch-candidate-6.jsonl.gz) |
| 7 | [Previous 7](dispatch-previous-7.jsonl.gz) | [Updated 7](dispatch-candidate-7.jsonl.gz) |
| 8 | [Previous 8](dispatch-previous-8.jsonl.gz) | [Updated 8](dispatch-candidate-8.jsonl.gz) |
