# What limits generation on the M4 Max

**The measurements cannot establish a universal tokens/s limit.** The [paired benchmark](README.md) covers one Q4 model and the implementation at [ba3bdbb](https://github.com/kais58/qwengine-mlx/commit/ba3bdbb912e0cd3b8972759467163aad3e97c66d). We can prove an exact minimum for two specific problems. One counts required weight reads on recorded model routes. The other chooses among measured GPU operations. Different predictors, weight formats, caching, fusion or work done before the first event can escape either model.

The [next sweep](../2026-12-13-studio/LIMITS.md) checks every eligible width through 128 on a newer matching verifier. It includes measured times, lower bounds, attaining schedules and replays.

The open-ended target is **1,023.33 tokens/s**. Under the bandwidth and cache assumptions below, the recorded matching forecasts allow at most 840.50 tokens/s at 546 GB/s with no cache credit and a free draft. A hypothetical perfect eight-row predictor would allow up to 1,219.19. That difference is one reason the proof cannot rule out a future 10× result.

Each profile uses six 384-token traces, one per combination of task and reasoning effort. HTTP medians in the main report use three repetitions per combination. All rates in the tables below use tokens/s unless labeled otherwise.

## Count weights once per target pass

[Apple specifies 546 GB/s](https://support.apple.com/en-ie/122211) for the 40-core GPU version of M4 Max. The tables below use that as an assumed external read limit, with decimal GB. We did not measure bytes at the memory controller.

[`traffic.py`](../../traffic.py) reads the safetensors headers of the pinned Q4 model and checks the inventory against the index. Its [byte counts](weights.json) include packed values, scales, biases and the FP32 routing matrices used by this engine. It leaves out embedding table reads and the whole sparse indexer, including its cache updates.

* A pass charges 1,370,376,448 shared bytes, including the full vocabulary head.
* Each different (layer, expert) pair costs 1,769,472 bytes, regardless of the number of rows selecting it in that pass. Each row selects eight of 256 experts in each of 40 layers.
* A single row therefore costs 1,936,607,488 bytes without cache credit. At 546 GB/s that is **281.94 tokens/s** before any latency or computation. Serial decoding at 1,023.33 tokens/s under this assumption would need 1.982 TB/s.
* Give the decoder a credit of `C` bytes on **every** pass. The credit can cover any bytes it likes and can change for free between passes. Unless otherwise stated we also grant free prompt processing, prediction, hidden states, KV traffic, recurrence, sampling, arithmetic, scheduling and output. No transfer penalty is added for unaligned reads. These are intentionally optimistic assumptions.

This is a model of one single-stream target pass at a time, with the same Q4 representation, routing decisions and dense projections. Each needed byte must either come from credit or cross the specified link once. The argument doesn't cover alternate representations or a method that avoids a scored layer or the full output head.

## Freeze the work and let an oracle choose the schedule

The [route trace](verified-routes.npz) stores eight unsigned expert IDs per layer for each input row. The arrays ending in `_rounds` give the number of rows scored and the number kept in each pass. The six fast traces contain **2,304 accepted positions, 944 target passes and 3,795 scored rows**, including 1,491 rejected rows. That schedule costs 2,496,002,207,744 target bytes in this model. At 546 GB/s and zero credit its pooled rate is bounded above by **504.00 tokens/s**. [Matching verification](precision-routes.npz) took 1,171 passes and scored 2,717 rows. The analogous ceiling is 472.54 tokens/s.

To see what changing the schedule could achieve, discard the rejected rows for free. Let a block `[i,j)` cover adjacent accepted rows. Keep their routes fixed even if another grouping would have changed the logits. The cost is

```text
U(i,j) = union of all (layer, expert) pairs in rows i through j-1
c(i,j) = max(0, 1,370,376,448 + 1,769,472 × |U(i,j)| − C)
D(0) = 0
D(j) = minimum over allowed i of D(i) + c(i,j)
```

The [unrestricted certificate](unrestricted.json) allows **perfect** guesses up to a fixed width, with no model needed to produce them. Any shorter final block is legal. The [matching trace](precision-unrestricted.json) uses the same rule. The next table assumes 546 GB/s and no credit, counting the full 384 tokens in each response.

| Maximum rows | Fast trace bytes | Fast pooled ceiling | Fast median ceiling | Matching median ceiling |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4,461,943,652,352 | 281.94 | 281.94 | 281.94 |
| 4 | 1,597,480,274,176 | 787.48 | 782.68 | 783.61 |
| 5 | 1,377,511,325,184 | 913.23 | 905.74 | 905.33 |
| 6 | 1,222,934,532,608 | 1,028.66 | 1,017.25 | 1,018.72 |
| 8 | 1,020,287,281,408 | 1,232.97 | 1,214.46 | 1,219.19 |
| 16 | 664,664,150,016 | 1,892.66 | 1,852.20 | 1,858.54 |

The [prediction certificate](predictions.json) replaces the width-only constraint with a [table of measured agreement](agreement.npz). At **every** accepted prefix we ran the draft for each width from 2 through 8, for 16,128 neural forecasts per profile. This experiment uses the recorded target features with a common draft KV history advanced one row at a time. The final column grants a match to any exact substring of the prompt. Each entry counts matching proposals plus one target correction or bonus, capped by remaining length. We also allow the real runtime's keep count at every observed block start, including substitution hints. The oracle sees the future and may take any shorter block. A newly trained drafter, more branches or a different draft history could predict longer runs.

On the fast trace this permits **679 passes and 1,718,369,558,272 bytes** at zero credit, an exact minimum for the recorded forecasts. This is a whole-answer constraint. Compare it with a whole-request reference of 101.45 median and 100.82 pooled tokens/s.

For the [streaming constraint](streaming.json) we assume the first nonempty event arrives before work beyond eight accepted positions. Give away any prefix from zero to eight positions even if no forecast could produce it. Set the first nine boundary costs to zero and count 383 tokens per response. Client timestamps alone cannot establish this condition. The streaming reference is 102.33 median and 102.13 pooled tokens/s. Its median 10× target is **1,023.33**.

The optional [paid forecast constraint](drafter.json) assumes one fresh DFlash2 evaluation every time the chosen block is longer than any available free prompt continuation plus its correction. It charges at least 284,098,560 bytes of Q8 weights and 286,064,640 bytes for the Q4 head, confirmed against loaded arrays. Its extra charge is `max(0, 570163200 − C)`. Grant the draft its own full credit as well as the target’s, even for their shared head. The model excludes additional reuse across the two passes. All recorded prompt lookups qualify for zero forecast charge.

| Constraint | GB/s | Credit MiB | Fast bytes | Fast pooled | Fast median | Matching pooled | Matching median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole answer, free draft | 546 | 0 | 1,718,369,558,272 | 732.08 | 873.25 | 732.32 | 825.80 |
| Whole answer, free draft | 546 | 128 | 1,627,235,720,960 | 773.08 | 916.93 | 773.23 | 868.19 |
| Whole answer, free draft | 600 | 256 | 1,536,101,883,648 | 899.94 | 1,060.67 | 899.96 | 1,005.71 |
| Streaming, free draft | 546 | 0 | 1,685,308,893,696 | 744.50 | 889.63 | 744.05 | 840.50 |
| Streaming, free draft | 546 | 128 | 1,595,919,886,848 | 786.20 | 934.01 | 785.63 | 883.55 |
| Streaming, free draft | 600 | 256 | 1,506,530,880,000 | 915.22 | 1,080.27 | 914.43 | 1,023.38 |
| Streaming, paid draft | 546 | 0 | 1,885,974,686,208 | 665.28 | 781.53 | 660.45 | 740.11 |
| Streaming, paid draft | 546 | 128 | 1,749,877,910,016 | 717.03 | 840.48 | 712.61 | 796.55 |
| Streaming, paid draft | 600 | 256 | 1,613,701,573,120 | 854.43 | 999.01 | 850.25 | 947.59 |

With no credit on the fast trace, even free forecasts would require at least 628.06 GB/s to reach 10× by median and 748.99 GB/s by pooling. With 256 MiB credit those thresholds fall to 568.38 and 669.54 GB/s. At 600 GB/s with that credit, the target-only calculation allows a median above 10×. Charging for fresh forecasts tightens it. The credits are hypothetical. No row of the table promises that the rate is achievable. See the matching certificates for [whole answers](precision-predictions.json), [streaming](precision-streaming.json) and [including the forecast charge](precision-drafter.json).

## Why the minimum is exact

Every valid partition ends with some legal block `[i,j)`. Replacing its prefix by a cheaper valid prefix can only reduce the total, since the last block costs the same. Induction over the last boundary therefore proves the recurrence.

An independent [checker](../../check_bound.py) uses sets of IDs and never calls the optimizer. For every legal edge it checks `D(j) − D(i) ≤ c(i,j)`. Summing along **any** valid partition telescopes to a cost at least `D(n)`, including any allowed free start. It also checks that the listed block lengths are feasible and attain exactly that integer cost. The minimum is therefore attained and no cheaper solution exists in this model. It checks the trace digests and validates the proposal and route shapes. Separate unit tests enumerate all partitions of small traces and reject altered certificates.

For a request of `n` counted tokens and minimum cost `b`, an assumed bandwidth `B` imposes a rate at most `n × B / b`. The median applies that bound per case, then takes the median. Pooling divides the total counted tokens by the sum of the minimum times. Proofs and timings are separate. The proof constrains a fixed model of the work, while the HTTP timings include real overhead.

## When the memory model permits 10×

The [threshold check](../../check_credit.py) asks how much work would have to disappear before the memory calculation permits a median of 1,023.33364543 tokens/s. It uses the six traces above and the recorded forecast limits, including every observed acceptance and longer prompt matches. It makes two **separate** changes to the streaming calculation.

* The **credit** column gives the first whole number of bytes we must allow the decoder to skip per pass, with up to eight tokens already completed. In the paid forecast case both the draft and the target get this allowance.
* The **prefix** column gives the first number of tokens we must allow the decoder to finish before timing starts, with no cache credit. The streaming clock still credits 383 tokens out of 384. Moving this work earlier can increase the time to first content.

| Trace | GB/s | Forecast | Credit, bytes per pass | Prefix, tokens |
| --- | ---: | --- | ---: | ---: |
| Matching | 546 | Free | 491,773,152 | 72 |
| Matching | 546 | Paid | 523,238,144 | 105 |
| Fast | 546 | Free | 369,063,020 | 54 |
| Fast | 546 | Paid | 451,470,938 | 83 |
| Matching | 600 | Free | 268,314,158 | 47 |
| Matching | 600 | Paid | 388,773,354 | 83 |
| Fast | 600 | Free | 126,203,357 | 24 |
| Fast | 600 | Paid | 307,412,354 | 63 |

For example, at 546 GB/s with matching forecasts and free drafting, allowing 71 tokens up front gives at most 1,022.48 tokens/s. Allowing 72 raises that ceiling to 1,024.39. All other work is still free. Crossing this line only removes this particular objection to reaching 10×.

Larger allowances never raise any cost. The program searches for the first integer that meets the target. It then checks a lower bound and an attaining schedule for **every trace on both sides** of each threshold, using independent sets of expert IDs. The comparison takes the median of six rates with exact rational arithmetic. It derives the target from the 18 original HTTP intervals at their saved microsecond precision. The byte values are exact thresholds under these assumptions. They do not measure the size or effectiveness of any hardware cache.

```bash
.venv/bin/python benchmarks/metal/check_credit.py
```

## Hardware replay of the byte counts

[Read-only replay](../../replay_traffic.py) allocates synthetic 32-bit words with the same shared and per-expert sizes. Each pass reads the shared data and the union of selected experts. It must match an independent checksum. The kernels generate no text. Three repetitions rotated the order of the schedules.

| Fast trace read order | Passes | Median s | Effective GB/s | Positions/s without inference |
| --- | ---: | ---: | ---: | ---: |
| One row per pass | 2,304 | 8.543 | 522.31 | 269.70 |
| As recorded, including rejections | 944 | 4.820 | 517.87 | 478.03 |
| Optimal frozen forecasts | 679 | 3.329 | 516.20 | 692.12 |

The [three repetitions](traffic-read.json) check the scale of the estimate. They cannot prove a maximum bandwidth. A separate [repeated-buffer read](bandwidth.json) reached median effective rates of 581.9 and 570.7 GB/s on 256 MiB and 1 GiB buffers. It counts input bytes on every dispatch, including bytes hardware may reuse. This is why the tables explicitly allow credits and a higher rate.

## Exhaustive timing of the blocking greedy verifier

The [second experiment](../../verify_schedule.py) supplied the correct continuation in advance and ran every possible start and width from one to eight on the six matching traces. For high-effort requests, the reasoning boundary at position 96 stays in its own step. This exercised **18,159 blocks and 81,327 output positions**, including repeated visits to the same prefix. All predicted IDs had to match the frozen continuation.

The [integer nanosecond table](steps.json) gives each allowed edge a cost. We computed the cheapest complete path for perfect guesses and for the measured prediction lengths. For each path the checker verifies every suffix inequality and exact attainment, then reports three real replays of the chosen schedule. No network, draft computation, rejected suffix, prompt processing or pipelined lookahead is timed here.

| Permitted widths | Table median | Table pooled | Replay median | Replay pooled |
| --- | ---: | ---: | ---: | ---: |
| All through eight | 293.75 | 294.01 | 292.82 | 293.31 |
| Up to recorded agreement | 216.77 | 191.38 | 211.47 | 192.34 |

This is a proof of the optimum **for the recorded table**. It does not imply every execution of those kernels must take that long. The replays test how well the table predicted actual time. The weight proof above is independent of those timings.

## Check the certificates

A Python environment with NumPy suffices. From the repository root, run the independent checker on both profiles and the timing table.

```bash
b=benchmarks/metal
r="$b/results/2026-12-12-studio"
for profile in verified precision; do
  prefix=""
  if [ "$profile" = precision ]; then prefix=precision-; fi
  stem="$r/$prefix"
  python3 "$b/check_bound.py" "${stem}streaming.json" "$r/weights.json" \
    "$r/$profile-routes.npz" --proposals "${stem}agreement.npz"
  python3 "$b/check_bound.py" "${stem}drafter.json" "$r/weights.json" \
    "$r/$profile-routes.npz" --proposals "${stem}agreement.npz" \
    --draft-bytes 570163200 --gb-s 600
done
python3 "$b/verify_schedule.py" "$r"
```
