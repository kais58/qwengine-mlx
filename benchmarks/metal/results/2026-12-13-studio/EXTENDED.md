# Would wider matching blocks help?

The Studio keeps a **128-position maximum** for matching. On a short prefix the fastest of the six tested widths scored 4.1% more positions per second than 128. It took 558 ms to finish a block, up from 194 ms. On the long prefix the fastest setting scored 12.6% more per second and took 1.21 seconds per block. These are the times to verify supplied inputs. A client can wait at least that long between updates when the worker is checking a large proposal.

## Testing the limit outside the service

The [experiment](../../check_extended.py) lifted the matching limit in an isolated process using the [ordered projections at 056479f](https://github.com/kais58/qwengine-mlx/commit/056479fcd9bbf6754966dba08008d06dc2e7daf9). Above 128 rows it sorted the routes into groups of up to four uses of each expert. The fast service override uses different arithmetic for large blocks. Its speed [on complete files](RELEASE.md) comes from a different path.

Five correctness checks used blocks of 129, 192, 256, 384 and 768 positions. They retained 128, 137, 256, 291 and 768 respectively. The first crossed the switch to sparse attention at 2,048. All **392,345,600** retained logits and **510** active state arrays matched the ordinary one-position reference. Those checks cover the tested prefixes and commit lengths.

For timing, we supplied the same 768 tokens of an edited file after each of two prefixes. Each width ran once to warm up and six more times with the order rotated and reversed. The worker made a greedy prediction for every position and kept the entire state. All 72 timed passes matched the warm 64-position run for their prefix on the chosen token at every position and all 102 active state arrays. Inputs were fixed independently of those predictions. There was no cost for generating guesses, handling rejections, reading the prompt or sending replies.

| Prefix | Width | Positions/s | Median block ms | Longest block ms | Extra MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,411 | 64 | 601.73 | 106.21 | 237.53 | 1,249 |
| 3,411 | 128 | 661.01 | 193.55 | 196.56 | 1,938 |
| 3,411 | 192 | 657.57 | 286.69 | 307.56 | 2,713 |
| 3,411 | 256 | 675.09 | 374.80 | 398.23 | 3,135 |
| 3,411 | 384 | 688.42 | 557.58 | 656.44 | 3,710 |
| 3,411 | 768 | 684.34 | 1,122.25 | 1,166.71 | 5,471 |
| 123,948 | 64 | 454.94 | 124.62 | 364.96 | 3,701 |
| 123,948 | 128 | 565.59 | 223.11 | 273.56 | 3,912 |
| 123,948 | 192 | 588.98 | 321.44 | 346.31 | 4,116 |
| 123,948 | 256 | 596.45 | 427.13 | 454.86 | 4,258 |
| 123,948 | 384 | 614.06 | 633.82 | 772.29 | 4,686 |
| 123,948 | 768 | 637.13 | 1,205.41 | 1,211.94 | 5,577 |

The rate divides 768 by the median total time in seconds. Block times pool the calls across all six passes. Memory is the median increase in peak MLX allocation over active bytes just before scoring. The test supplied a file prefix and a shipping ledger, which differ from the six new-text prompts in the [serial schedule proof](LIMITS.md). These wider operations and their timings fall outside that proof.

## Reproduce

The [measurements](extended.jsonl.gz) contain each block time. The first command checks them locally. To repeat the GPU run, use the pinned checkpoint and an environment with the engine at `056479f`. Use a fresh file for the result.

```bash
b=benchmarks/metal
.venv/bin/python "$b/results/2026-12-13-studio/verify_extended.py"
.venv/bin/python "$b/check_extended.py" "$CHECKPOINT" --long > extended.jsonl
```
