# Qwen4 image input and text compatibility

On 15 December 2026 we tested qwengine-mlx `2a315c3` against `6b7ecac` on an M4 Max Mac Studio with 64 GB of unified memory and a 40-core GPU. Both ran MLX and MLX Metal 0.32.5. MLX-LM advanced from `7b35ab5` to `9e1accb`.

| Run | Result | Evidence |
| --- | --- | --- |
| Serial, GPU embedding tables, DFlash2 for text | 9/9 expected answers | [Serial responses and timings](vision-serial.jsonl) |
| Three clients, three decoders, memory-mapped tables | 9/9 expected answers | [Batched responses and timings](vision-batch.jsonl) |
| Old text build vs. new vision build, serial | 11/11 identical choices and token counts | [Shared hashes and usage](text-both.json) |
| Packaged build on the Studio | 352 unit tests passed | `python -m unittest discover -s metal/tests` |

Each image run included seven image requests and two text requests. We checked color and label transcription, image order, a follow-up, a table, streaming with usage, and the same text question before and after the images. Comparisons ignore case and surrounding whitespace. One ordered answer used lower case in the batched run. The server rejected a file URL, a remote URL and invalid base64 with HTTP 400.

The red, blue and red labels used the same dimensions and prompt. They returned the right label each time with zero reused prompt tokens. On the warm serial worker those requests took 0.385, 0.378 and 0.373 seconds end to end. A 1,664 × 1,408 inventory table added 2,288 visual tokens to a 2,328-token prompt. The serial answer was `4207` in 2.869 seconds. The final text request reused 38 of 39 prompt tokens in both runs. These are individual observations on synthetic fixtures. They do not measure general visual accuracy or sustained throughput.

## Replay the text comparison

Start a fresh worker for each build. Set `DFLASH_DIR` to the pinned DFlash2 checkpoint. Omit `--vision` on the old build and use the replay script from this directory for both.

```sh
.venv/bin/qwengine-serve --vision --port 8080 --ple gpu \
    --prompt-cache-entries 32 --prompt-cache-mib 16384 \
    --match-greedy --prompt-lookup 768 --dflash-dir "$DFLASH_DIR"
```

In another terminal, run the text replay first so it starts with an empty cache. Then run the image check on the vision worker.

```sh
.venv/bin/python benchmarks/metal/results/2026-12-15-vision/check_text.py
.venv/bin/python benchmarks/metal/check_vision.py
```

The [text replay](check_text.py) uses temperature zero. It covers code, structured output, reasoning, shared files, copying and per-request overrides. It hashes the entire first choice using SHA-256 of Python's `json.dumps(choice, sort_keys=True).encode()`, including reasoning and finish reason. Both builds produced the same hashes, prompt counts, cached counts and 917 completion tokens in total. Some outputs hit their token limit. Matching the hashes tests compatibility on this sample only. Repeating the coding question after the images also matched the original choice and reused 45 of 46 prompt tokens.

For the batched run, start a separate fresh worker with `--vision --max-running 3` and run `check_vision.py --clients 3`. The prefill step was 1,024 tokens for the serial worker and 256 for the batched worker.

## Checkpoint comparison

[weights.json](weights.json) records all 38 files in the three pinned snapshots with byte lengths and SHA-256 hashes. The text and vision checkpoints share the first five shards. For the last two shards we compared the type, shape and SHA-256 of each language tensor by its safetensors offsets. All 2,271 language tensors matched. The vision checkpoint added 333 vision tensors and the `vision_config` field. The tokenizer files, chat template and generation configuration matched byte for byte.

The full snapshots occupy 64,255,358,487 bytes when stored independently, including the shared shards under both model revisions. A Mac with the pinned text weights already cached only needs about 6.4 GB more to load the vision checkpoint.
