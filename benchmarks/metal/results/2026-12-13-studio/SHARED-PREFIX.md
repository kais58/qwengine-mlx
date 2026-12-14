# Many questions on a common document

A client sends an inventory followed by a question. A second client sends the same inventory and asks for a different bin. Reusing a saved prompt can save the second read. If both clients decode together, they may still occupy two copies of the inventory's attention cache.

The [shared KV work in mlx-serve](https://github.com/ddalcu/mlx-serve/pull/1692) and its [two-segment prefill](https://github.com/ddalcu/mlx-serve/pull/1754) suggested treating the common past as immutable. This [Mac prototype](../../shared_prefix.py) implements one-token batched decoding after a single prefill. It uses the [6c2bb99 engine](https://github.com/kais58/qwengine-mlx/commit/6c2bb99b1758162bddaa8f2077000081c053d3be) and the Studio's 4-bit text weights. It runs offline in a fixed group. The HTTP service retains its usual cache policy.

Each client keeps private recurrent and convolution states and the last four rows of the document. The short overlap lets the sparse indexer finish a block of four even if the document ends mid-block. Positions in the rotary embeddings still count from the start of the document. The two Metal functions that score blocks and read the selected positions address either the shared prefix or the client's suffix. Their sums follow the original order. The [tests](../../../../metal/tests/test_shared_prefix.py) compare unaligned boundaries, extension through a new page and a poisoned private input in one row.

## How much does each branch cost?

The [driver](../../check_shared_prefix.py) reads deterministic pseudorandom tokens once. It times preparing a batch of private states and generating 24 steps from distinct starting IDs. Reading the common document is outside both clocks. The preparation clock includes the merge or split and waiting for the resulting states. The first token is included in the decode clock. These are aggregate positions per second with no early stops.

Each pair lists **full copies / shared prefix**. Private MiB counts all allocated attention and index key and value arrays in the branches. It excludes the one common copy, recurrent state and weights. Peak GiB includes all live MLX allocations during the timed operation. The largest of six peaks is shown. Rates and preparation times use medians. The two gain columns use median ratios of matched times and count wins out of six. The order alternates after an untimed comparison. The final two rows test capacity on the segmented layout alone.

| Prefix | Clients | Private MiB | Peak GiB | Prepare ms | Combined tok/s | Decode gain | Gain including setup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2 | 112.50 / 12.50 | 29.58 / 29.45 | 2.63 / 1.41 | 178.87 / 180.51 | 1.009× (6/6) | 1.013× (6/6) |
| 2,051 | 3 | 168.97 / 18.75 | 29.74 / 29.55 | 4.48 / 1.94 | 215.90 / 217.50 | 1.008× (6/6) | 1.015× (6/6) |
| 4,096 | 32 | 3,400.00 / 200.00 | 36.18 / 32.21 | 114.41 / 41.78 | 523.06 / 547.07 | 1.052× (6/6) | 1.102× (6/6) |
| 8,192 | 8 | 1,650.00 / 50.00 | 32.17 / 30.14 | 43.17 / 5.37 | 342.50 / 365.39 | 1.065× (6/6) | 1.136× (6/6) |
| 8,192 | 16 | 3,300.00 / 100.00 | 34.85 / 30.85 | 101.94 / 17.01 | 421.98 / 461.01 | 1.092× (6/6) | 1.193× (6/6) |
| 8,192 | 32 | 6,600.00 / 200.00 | 38.74 / 31.98 | 193.82 / 40.15 | 482.73 / 539.68 | 1.119× (6/6) | 1.220× (6/6) |
| 32,768 | 4 | 3,225.00 / 25.00 | 34.43 / 30.37 | 70.54 / 4.42 | 210.07 / 247.95 | 1.180× (6/6) | 1.347× (6/6) |
| 32,768 | 8 | 6,450.00 / 50.00 | 37.48 / 30.64 | 154.48 / 9.30 | 262.59 / 350.31 | 1.334× (6/6) | 1.592× (6/6) |
| 65,536 | 2 | 3,212.50 / 12.50 | 35.03 / 30.97 | 63.46 / 2.61 | 140.68 / 174.84 | 1.242× (6/6) | 1.461× (6/6) |
| 32,768 | 32 | 200.00 | 32.51 | 35.08 | 534.52 | — | — |
| 65,536 | 32 | 200.00 | 33.29 | 40.70 | 524.72 | — | — |

The segmented cache won **54 of 54** timed pairs for decoding and all 54 including setup. With eight readers at 32,768 tokens it raised combined generation from 262.59 to **350.31 tok/s** and cut branch preparation from 154.48 to **9.30 ms**. With two readers at 2,048 the decode gain was less than 1%.

On the nine paired inputs, the untimed controls agreed byte for byte on **637,685,760 vocabulary scores and 1,278 active state arrays**. All timed repeats produced the same token IDs as their respective controls. We also ran 32 clients at 65,536 shared tokens with a 33.29 GiB peak. Those branches needed 200 MiB of private attention storage in total. Full copies there would require more than 50 GiB for that storage alone. We omitted the copy run for both 32-client cases above 8,192 tokens and checked repeatability only.

These measurements cover fixed histories, a fixed client group and 24 steps on a loaded model. The control reads the common input once too. Neither column tells us how long it takes a client to receive a complete answer.

## Check or repeat the experiment

Use standard Python to recheck the [saved measurements](shared-prefix.jsonl). On an idle 64 GiB M4 Max with the [pinned software](../2026-12-12-studio/) and local 4-bit text weights, run the remaining commands for fresh measurements. Both methods use the same command buffer limits at each shape.

```sh
set -eu
b=benchmarks/metal
r="$b/results/2026-12-13-studio"
python3 -IS "$b/check_shared_prefix.py" --candidate metal --input "$r/shared-prefix.jsonl"
export PYTHONPATH="$PWD/metal"
out=$(mktemp -d)
.venv/bin/python "$b/check_shared_prefix.py" --checkpoint "$CHECKPOINT" > "$out/prefix.jsonl"
python3 -IS "$b/check_shared_prefix.py" --candidate metal --input "$out/prefix.jsonl"
```

## Offline question reader

The [inventory test](../../check_inventory.py) builds four [synthetic inventories](../../inventory_cases.py). It compares the same 32 questions using four methods. The independent decoder reads the whole input for each question. The cached decoder reuses a checkpoint but still answers one at a time. The two batched decoders use either copied or shared keys and values. The run stopped during the first inventory at the release checkpoint. The table above is the completed fixed-step comparison. There is no accuracy or end-to-end claim for the inventory test.

### Try a file of questions

The [offline reader](../../branch_decode.py) takes one JSON string per line. Each string must contain the entire document followed by one question. It verifies a common **token** prefix and keeps at least the final token private. Use 2–32 prompts of equal tokenized length with 2,048–65,536 common tokens and 1–128 private tokens. Each answer can use 1–128 new tokens. Longer generations past a stop in one row are ignored while the remaining rows finish. Input order is preserved.

```sh
for i in 1 2 3 4
do
  .venv/bin/python "$b/check_inventory.py" --trial "$i" --checkpoint "$CHECKPOINT" > "$out/inventory-$i.jsonl"
done
.venv/bin/python "$b/check_inventory.py" --tokenizer "$CHECKPOINT" "$out"/inventory-*.jsonl
PYTHONPATH="$b" python3 -c 'import json, inventory_cases as i
for prompt, _ in i.inventory(1):
    print(json.dumps(prompt))' > "$out/questions.jsonl"
.venv/bin/python "$b/branch_decode.py" "$out/questions.jsonl" --checkpoint "$CHECKPOINT" --max-new 16
```
