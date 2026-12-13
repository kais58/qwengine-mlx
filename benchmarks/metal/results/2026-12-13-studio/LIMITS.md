# Measuring the fastest matching schedules on the M4 Max

**The fastest schedule for each of six prompts reached a median 609.92 tokens/s with perfect guesses.** The original [18 HTTP streams](../2026-12-12-studio/before.jsonl.gz) had a median rate of **102.33 tokens/s**. Matching ten times that rate requires **1,023.33 tokens/s**. Even after giving away the first 128 tokens and letting every prompt use the fastest measured times from every other prompt, the maximum in this calculation is **958.84 tokens/s**.

This is an exact result for a finite table of operations. The timings alone cannot establish a universal speed limit for the Mac Studio. Faster implementations, overlap between operations, saved responses and different first-event timing all change the problem. The [whole-file measurements](RELEASE.md) already exceed 10× with the fast setting. They use different arithmetic, much wider blocks and long passages available in the prompt.

We also [lifted the 128-position limit](EXTENDED.md) on two different prefixes. The best tested widths reached 688.42 and 637.13 positions/s. Those experiments use a newer verifier and longer supplied inputs.

## What was measured

The M4 Max ran the [matching verifier](https://github.com/kais58/qwengine-mlx/commit/3fba9dc17220579bf64291532a6448c9c3ed6cc3) on the pinned Q4 model with MLX 0.32.5. We regenerated six ordinary 384-token answers and checked the saved answer and reasoning digests. Each trace covers one of the three prompts with either direct answers or high reasoning. The HTTP baseline repeats each combination three times.

For every starting position we supplied the **correct continuation for free**, up to 128 positions at a time. A block of width `w` receives the preceding token and `w − 1` correct guesses. The target must select all `w` reference tokens. The three high-reasoning traces keep the closing token at zero-based position 96 in a step by itself. Blocks cannot extend past the end of the trace.

The [sweep](../../verify_wide.py) timed **222,867 distinct blocks**, covering **12,881,571 positions** including repeats, and checked every output ID. It copied the same active prefix for each width, shuffled the widths at each position and took the single-token step last to advance. It excluded the prompt, cache clone, guess generation, network and discarded suffixes. The one-token step had no pipelined lookahead. Each block has one integer duration in nanoseconds. The [saved data](wide-steps.json.gz) include the source fingerprints, cost tables, chosen widths, lower bounds and fresh replays.

## Cheapest complete schedules

All rates in this section count 384 positions including the first. Each cell in the first table gives **calculated optimum / measured replay**, in tokens/s. Each replay value uses the median time of three complete executions from a fresh prompt state without cloning between blocks. Repeating a block at another time can cost more or less, which is why these columns can differ.

| Task, reasoning | Perfect through 128 | Perfect through eight | Recorded forecasts |
| --- | ---: | ---: | ---: |
| Code, off | 617.48 / 613.38 | 292.35 / 295.29 | 214.73 / 232.55 |
| Prose, off | 617.72 / 614.10 | 293.79 / 301.34 | 98.23 / 132.32 |
| JSON, off | 617.18 / 614.22 | 297.80 / 300.66 | 257.58 / 276.00 |
| Code, high | 589.16 / 587.38 | 298.40 / 311.57 | 160.77 / 203.51 |
| Prose, high | 602.67 / 600.25 | 301.09 / 307.20 | 121.58 / 155.34 |
| JSON, high | 599.54 / 602.46 | 292.02 / 288.94 | 245.84 / 255.05 |

The first two result columns grant correct forecasts up to their respective widths. The last grants the [measured forecasts and accepted lengths](RELEASE.md#forecasts-and-expert-choices) at each prefix. It can pick any shorter length and pays no cost for guessing or rejected rows. All three schedules know the future.

| Available guesses | Table median | Replay median | Table pooled | Replay pooled |
| --- | ---: | ---: | ---: | ---: |
| Perfect through 128 | 609.92 | 607.92 | 607.09 | 605.14 |
| Perfect through eight | 295.79 | 301.00 | 295.87 | 300.65 |
| Recorded forecasts | 187.75 | 218.03 | 161.15 | 195.11 |

The HTTP clock begins at the first nonempty event. The next calculation credits **383 tokens** and lets the decoder start at any boundary up to eight or 128 tokens for free. The decoder still has to use times from the correct prompt and position. The values are exact schedule maxima for the saved times, rounded to two decimal places. They exclude the work required to generate proposals.

| Available guesses | Up to 8 free, median | Up to 8 free, pooled | Up to 128 free, median | Up to 128 free, pooled |
| --- | ---: | ---: | ---: | ---: |
| Perfect through 128 | 616.98 | 618.07 | 914.51 | 911.97 |
| Perfect through eight | 301.21 | 301.58 | 441.19 | 443.15 |
| Recorded forecasts | 192.06 | 164.56 | 289.80 | 240.07 |

### Why the optimum is exact

Let `c(i,w)` be the recorded time for width `w` starting after `i` tokens. A schedule is a path from zero to 384. For each permitted width the checker verifies the following inequalities on the saved integer potentials.

```text
P(384) = 0
P(i) − P(i + w) ≤ c(i,w)
```

Adding the inequalities along any path cancels every intermediate term. The total time is at least `P(0)`. The checker also follows the saved path, verifies every width is allowed and obtains exactly `P(0)` nanoseconds. This proves both the lower bound and its attainment. A tight outgoing edge at every position proves the suffix optima too. The smallest `P(i)` over the allowed starting boundaries gives the exact time with free initial work. A second search works forward from those boundaries and checks agreement with the backward computation.

## What if every prompt gets the fastest timing?

To favor the decoder, take the fastest recorded time for each width across **all six** traces. Let it reuse each minimum anywhere, arbitrarily many times. Remove the reasoning boundary. Let every block emit a shorter prefix for free, including a final block that extends past the end. After a free first event the stream still gets credit for 383 tokens. A burst of 128 leaves only 256 tokens to compute. This explicitly gives away work that a client could have waited for before timing started.

For each output length `w`, let `C(w)` be the minimum recorded time over every width at least `w`. The least cost to emit `k` more tokens is `D(0) = 0` and `D(k) = min(C(w) + D(k − w))` over `1 ≤ w ≤ min(k,128)`. Every schedule has a last block and each choice is legal under these rules, so induction proves this second minimum. Free truncation makes `D` nondecreasing.

| Free prefix | Tokens left | Tokens credited | Minimum ms | Ceiling in tok/s | Less time needed for 10× |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 384 | 384 | 599.159 | 640.90 | 37.37% |
| 1 | 383 | 383 | 599.159 | 639.23 | 37.53% |
| 8 | 376 | 383 | 587.806 | 651.58 | 36.33% |
| 128 | 256 | 383 | 399.440 | 958.84 | 6.30% |

The best individual ratio came from **128 positions in 199,719,792 ns**, or **640.8979 positions/s**, on `json_off` at offset 55. The [checker](../../check_serial_limit.py) compares every other ratio with that one by integer multiplication. A sequence of blocks cannot exceed the best individual ratio because both time and emitted lengths add. Free discards can only reduce the emitted length. Even this simple bound gives `640.8979 × 383 / 256 = 958.84` tokens/s with 128 free. The exact minimum in the last row uses output widths `2 × 128`.

### Does copying the state change the result?

We [ran each chosen schedule again](../../replay_wide.py) in six pairs. One run carried the model state forward. The other copied it and waited for that copy before timing each step. We alternated the order. Each of the 216 passes checked all 384 token IDs against ordinary decoding. The [12,528 extra step times](warm-steps.json.gz) include steady runs of the same operation. Short blocks in particular ran faster in sequence than their isolated table entries.

| Forecasts | Direct steps | Direct elapsed | Steps after copy | Elapsed including copies |
| --- | ---: | ---: | ---: | ---: |
| Perfect through 128 | 608.47 | 608.45 | 610.09 | 606.09 |
| Perfect through eight | 306.25 | 306.23 | 307.81 | 301.63 |
| Recorded forecasts | 215.87 | 215.84 | 219.00 | 212.94 |

Each rate counts 384 tokens. For each case and mode we use the median of six whole-pass times or six sums of step times. The table gives the median rate across the six cases. Elapsed time includes loop overhead. All runs start after reading the prompt.

Adding all those step prices to the reusable set raises its maximum with eight free tokens from 651.58 to **651.95 tokens/s**. The maximum with 128 free stays at **958.84**, and 148 is still the smallest free prefix that permits 10×. These checks cover serial operation prices. They do not constrain a pipeline of overlapping calls.

### What would have to change?

For the original isolated table, at 10× the 383-token streaming budget is **374.266987 ms**. In separate calculations the checker varies just one allowance at a time.

* Giving away **147 tokens** leaves a minimum of 376.848083 ms. At 148 free tokens this drops to 370.834542 ms. Thus 148 is the first feasible initial burst under reusable costs. Moving work earlier can increase the wait for the first event.
* With 128 tokens free, even a **uniform saving of 9,506,769 ns** on every further block still requires 374,267,136 ns in total. A saving of **9,506,770 ns per block** permits 374,266,880 ns. At that threshold the cheapest schedule takes 256 single-token steps. Each price drops with the saving. Testing both sides of the threshold proves the minimum for this allowance.

These thresholds measure the margin in the table. They do not predict what a new kernel will save. The [separate weight-read proof](../2026-12-12-studio/LIMITS.md) has different assumptions and uses no block timings.

## Recheck the result

The first two checks use standard Python for the full-width schedules and fastest combinations before and after the replays. The other two checks also use NumPy. To also compare the measured code with a clean copy, extract the pinned engine and measurement files from Git. The archive avoids changing the active checkout.

```bash
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
python3 -IS "$b/check_ceiling.py" "$r/wide-steps.json.gz"
python3 -IS "$b/replay_wide.py" --pair "$r/wide-steps.json.gz" "$r/warm-steps.json.gz"
python3 "$b/verify_wide.py" "$r/wide-steps.json.gz"
source_dir=$(mktemp -d)
git archive 75e9541 metal/qwengine_mlx "$b/verify_wide.py" \
  "$b/verify_schedule.py" "$b/traffic.py" | tar -x -C "$source_dir"
python3 "$b/check_serial_limit.py" "$r/wide-steps.json.gz" --source "$source_dir"
```

See [how to repeat the GPU sweep](../../README.md#timing-every-eligible-matching-block). Use the build at [75e9541](https://github.com/kais58/qwengine-mlx/commit/75e9541d95702478fbda62688ed21ec7d7a991b1) to match these hashes. Any new sweep will record different times.
