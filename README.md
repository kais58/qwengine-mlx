# qwengine-mlx for Apple Silicon

Ask Qwen4-35B-A3B about text and images locally on a Mac through the terminal or an OpenAI-compatible HTTP endpoint. The Apple Silicon backend combines the 4-bit MLX checkpoint with Metal kernels for n-gram embeddings, residual mixing, Gated DeltaNet, expert selection and sparse attention. The optional single-stream decoder can verify many proposed tokens in one target pass.

## Install and chat

Use an arm64 Python 3.11 or newer with pip and Git. The first run downloads approximately 32 GB into the Hugging Face cache. Each subsequent run reuses those weights.

```bash
git clone https://github.com/kais58/qwengine-mlx.git
cd qwengine-mlx
bash setup.sh
.venv/bin/qwengine-cli --chat
```

For a single response and token rates:

```bash
.venv/bin/qwengine-cli --prompt "Why is the sky blue?" --greedy --stats
```

By default, qwengine memory-maps the roughly 11.5 GB n-gram tables, fetches the packed rows for each batch, and dequantizes them on Metal. Pass `--ple gpu` to keep those tables resident as well. Both modes use the same checkpoint and Metal hash kernel.

The default is direct answers with a 131,072-token context and up to 512 new tokens. Set `--reasoning-effort low|high|xhigh` for thinking, `--max-new` for a longer answer or `--ctx` to set the total token budget. The context covers the rendered prompt and the requested output. Interactive chat retains messages for the lifetime of the process. End it with Ctrl-D.

## Read images

Use `--image` to load the [4-bit vision checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) automatically. The model returns text. Repeat the flag to compare images in order or use `--chat` to ask follow-up questions about the same image.

```bash
.venv/bin/qwengine-cli --image dashboard.png --prompt "Which service has the highest latency?" --greedy
.venv/bin/qwengine-cli --image before.jpg --image after.jpg --chat
```

For HTTP, start the server with `--vision`. It handles both text and image requests using a single set of language weights.

```bash
.venv/bin/qwengine-serve --vision --port 8080
```

Send a local PNG as an OpenAI `image_url` part. The CLI also accepts this message format in a JSON file via `--messages`.

```python
import base64, json, urllib.request
from pathlib import Path

data = base64.b64encode(Path("dashboard.png").read_bytes()).decode("ascii")
parts = [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
    {"type": "text", "text": "Report the highest latency and its service name."},
]
body = {"model": "qwen4", "messages": [{"role": "user", "content": parts}], "temperature": 0}
req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

* User messages can interleave text with up to eight static PNG, JPEG or WebP images per request. The server accepts inline base64 data URLs only. It never opens client-supplied paths or fetches remote URLs.
* Encoded image files can total 20 MiB before base64 encoding, with at most 32 megapixels per source image. Qwen4 resizes to a grid of 32 × 32 pixel patches. The default and `"detail": "high"` allow roughly 4 megapixels per image. Set `"detail": "low"` inside `image_url` for a 512 × 512 pixel budget. The combined limit is 8,192 visual tokens. Visual tokens count toward the context limit and the reported prompt usage.
* Images always start with a fresh prompt state. Different pictures can have identical placeholder tokens. The server skips text prefix reuse, DFlash2 and prompt lookup for image requests. With `--image-lookup` (needs `--match-greedy`) it can propose an answer from recent replies to the same instructions. The model still checks every token against the new image. This applies to greedy requests without reasoning that fit in 2,048 tokens, including the reply limit. Text-only requests retain their configured optimisations. Include the original image in the message history when asking follow-up questions.

## Serve on the Mac

```bash
.venv/bin/qwengine-serve --port 8080
```

From a second terminal:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 17 + 25?"}],"temperature":0,"max_tokens":32}'
```

The server listens on loopback and admits one decoding request at a time by default. It provides `/health`, `/v1/models` and streaming chat completions (`"stream":true`). The Mac port uses one GPU and defaults to text-only weights. Add `--vision` for [image input](#read-images). Recurrent-depth adapters and the DGX metrics interface are outside this backend. An [opt-in benchmark server](benchmarks/metal/results/2026-12-08-equivalents/) adds constrained JSON and named or required tool selection.

For reasoning-enabled chat, the server and CLI give the model up to one quarter of its completion allowance for thinking, capped at 2,048 tokens by default. If the model is still thinking at that point, the decoder emits Qwen’s closing token and continues the same response. Natural early closure leaves more space for the answer. The closing token counts toward the completion limit.

For example, send `"reasoning_effort":"high","max_tokens":8192,"thinking_budget":512` to allow up to 512 thinking tokens on that request. Set `thinking_budget` to zero for a direct answer. The CLI and server accept `--thinking-budget N` to override the automatic budget. A positive override leaves at least one token after the closing delimiter. Very small total limits can still truncate the answer.

The server processes up to 1,024 prompt tokens per step with one active decoder. Configuring `--max-running` above one selects 256-token prefill steps by default. The `--prefill-step-size` option overrides either setting. It can keep up to eight prompt checkpoints under a shared 4 GiB budget, so interleaved chats can reuse their prefixes. The budget applies to retained checkpoints. Active requests and model weights use additional memory. Set `--prefill-step-size`, `--prompt-cache-entries` and `--prompt-cache-mib` to tune these limits.

For independent edits, send the same original file each time and put the changing instruction at the end. In [32 short file tests](benchmarks/metal/results/2026-12-13-studio/FILES.md#does-it-help-to-put-the-instruction-last), this improved accuracy from 25/32 to 32/32 in both modes even with caching disabled. The M4 Max lookup profile can keep a checkpoint just after a large fenced file. With at least eight cache entries and 1,024-token steps, it can also keep a checkpoint near the end of a long document through 32,768 input tokens. For short answers of up to 128 tokens after at least 16 fresh chunks, a cache with at least 16 entries and 8 GiB can retain the preceding boundary too. The token IDs through a saved boundary must match exactly. The CLI processes the whole chat again.

The optional server flag `--cache-chat-history` saves an extra checkpoint before the final question in a conversation. It needs the single-decoder prompt lookup profile below and applies to short replies of at most 128 requested tokens. Reusing this checkpoint can change greedy answers because the model reads a shorter final chunk. In [400 one-token tests](benchmarks/metal/results/2026-12-13-studio/TURNS.md#release-check), five answers changed and correct answers fell from 385 to 382. The flag is off by default, including on the Studio. A per-request fast override leaves this setting alone.

While a long prompt is being read, an unrelated cache hit can take a turn. The worker gives the older prompt at least one step between borrowed chunks and between replies. The unread part of a hit must be shorter than half the remaining read.

| Server configuration | Cached replies allowed during one read | Maximum unread input per reply | Maximum reply |
| --- | ---: | ---: | ---: |
| One decoder, 1,024-token steps, at least 16,384 new input tokens to read and at most 32,768 prefill tokens in total | 3 | Three 1,024-token steps, with six steps shared across all three | 128 tokens |
| Other single-decoder reads | 1 | One step up to 1,024 tokens | 64 tokens |
| Multiple decoders with `--batch-cached-turns` and the default 256-token steps | 1 | 512 tokens | 64 tokens |

The limits apply to the **requested** reply length. A cached prompt above 32,768 prefill tokens stays in line. With multiple decoders this policy is opt-in. Changing the batch changed two of three replies already in progress in the [earlier test](benchmarks/metal/results/2026-12-13-studio/CACHED.md#three-clients).

## Faster generation on a 64 GB M4 Max

For ordinary generation with the M4 Max kernels, add `--ple gpu`. To start with the matching profile used on the Mac Studio, run one of these commands.

```bash
.venv/bin/qwengine-serve --port 8080 --ple gpu --max-running 1 \
  --prompt-cache-entries 32 --prompt-cache-mib 16384 \
  --prompt-lookup 768 --dflash --match-greedy

.venv/bin/qwengine-cli --ple gpu --greedy --stats --max-new 512 \
  --prompt-lookup 768 --dflash --match-greedy --prompt "Write a Python LRU cache with expiry."
```

- **Editing an existing file.** Use `--prompt-lookup` alone for a smaller memory footprint. It can propose a copy from one fenced or tagged source file, apply a named substitution and learn repeated changes. Qwen checks the proposed tokens and chooses what comes next at the end of the file. After a rejected copy the worker tries shorter blocks to avoid wasting work on nearby changes. Put a shared document before the question to let the server reuse more of its prefill. The fast option checks up to 768 rows with the command above. Try `--prompt-lookup 384` for shorter pauses between bursts in that mode.
- **Generating new code or JSON.** Add `--dflash` to download the pinned [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) on first use. For offline operation, use `--dflash-dir /path/to/draft` with its `config.json` and `model.safetensors`. The draft shares the target's 248,320-token output head. It ranks candidates on Metal, then the target checks every proposed token against the full vocabulary. `--draft-width` sets the maximum number of target rows per neural proposal, from 2 to 8.
- **Continuing a pattern.** On the M4 Max, greedy lookup can also recognize repeated spans and decimal counters in the last 512 generated tokens. In matching mode, if three earlier continuations agree, the decoder can extend a full seven-token neural prediction before asking the target to check it. The guesses use only this request.
- **Matching greedy answers.** Use `--match-greedy` or send `"match_greedy":true` with `"temperature":0`. On the supported M4 Max this keeps single-token reduction order, including BF16 ties. It checks up to eight neural rows according to draft confidence. For a copy from the prompt or the current answer it can check up to 128 rows, tiling wide projections in groups of four and keeping the same arithmetic for each token. Other devices and non-greedy requests use the ordinary decoder in this mode. Compare from the same prompt state. Reusing a different checkpoint can change the result.
- **Disabling speculation.** Omit both proposal options, or send `"speculative":false` in a chat request to bypass speculative decoding on a running server. Checking several positions together changes floating-point rounding and can change an entire answer. The switch selects the ordinary decoder and still permits reuse of shared prompt states.

The two commands above enable matching, as on the Mac Studio used for the benchmarks. A plain `qwengine-serve` starts with speculation disabled. For one fast rewrite on the matching service, send `"match_greedy":false` with `"temperature":0`. Leave out `match_greedy` on the next request to use the server default again. For independent edits to the same file, keep the file first and vary only the instruction at the end. With the OpenAI Python client, pass the override in `extra_body`.

```python
file_prompt = f"Here is the original file.\n\n```python\n{source}\n```\n\n"
edit = "Rename row_ids to ngram_rows and return only the complete updated file."
response = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": file_prompt + edit}],
    temperature=0,
    max_tokens=4096,
    extra_body={"match_greedy": False},
)
```

Both proposal sources require GPU-resident embeddings and one active decoder. The CLI also requires `--greedy`. The server can sample and falls back to ordinary decoding for log probabilities, XTC, incompatible logits processors, requests below 32 output tokens, tool calls capped at 128 tokens or fewer, and replies under 256 tokens to prompts over 2,048 tokens. With prompt lookup, the supported 4-bit model on an M4 Max with at least 64 GiB can verify greedy requests through the full 131,072-token window. Other configurations use the ordinary decoder above 32,768 tokens. Both limits count the input plus the requested output allowance. Neural proposals pause when too few agree with the target. On long greedy replies the decoder can try again with recent context.

## Mac Studio measurements

The [14 December scheduling update](benchmarks/metal/results/2026-12-13-studio/MLXSERVE.md#does-starting-the-gpu-earlier-help-http-requests) raised matching throughput on new text from **156.84 to 180.87 tokens/s** and on file edits from **612.57 to 670.21** in six paired HTTP runs. All 96 pairs of responses agreed within their settings. Fast edits stayed near 1,407 tokens/s. These rates compare the two most recent schedules on a smaller workload. The larger restart results below use the earlier schedule.

A **cold edit** starts with the model loaded and zero input tokens cached. The worker reads the whole file, then returns the whole edited file. A **shared-file follow-up** sends the same original file again and changes the instruction below it. For example, one request changes a constant in `backend.py`. Another sends the original `backend.py` and asks to rename `stream_mix`. The second edit leaves the constant alone. The worker can reuse what it computed while reading the common prefix. Sending back the first edited version would make the changes cumulative and shorten the shared prefix.

On [648 new requests across six worker orders](benchmarks/metal/results/2026-12-13-studio/RESTARTS.md), the fast override delivered **1,387 tokens/s** on cold edits, up from 91.5. All 108 files were correct. The 15.16× decode gain became 8.94× including the prompt. The matching default returned the same files at **608 tokens/s**. Both counts include unchanged lines. In the [previous release test](benchmarks/metal/results/2026-12-13-studio/RELEASE.md), the fast override cut median time on eight shared-file follow-ups from 21.36 to 1.54 seconds. On [14 harder edits](benchmarks/metal/results/2026-12-13-studio/LOOKUP.md#harder-edits), both modes repeated the reference model’s five mistakes.

On [108 open-ended requests per mode](benchmarks/metal/results/2026-12-13-studio/RESTARTS.md#writing-new-text), matching reproduced every original response at **155 tokens/s** versus 102 originally. Fast mode reached 192 tokens/s and changed all 108 visible answers. The [multilingual trial](benchmarks/metal/results/2026-12-13-studio/#upstream-vocabulary-change) found ordinary decoding fastest on the new Japanese, Bengali and Arabic assignments. The [matching sweep](benchmarks/metal/results/2026-12-13-studio/LIMITS.md) checks the fastest serial schedules through 128 positions. The [weight-read analysis](benchmarks/metal/results/2026-12-12-studio/LIMITS.md) uses independent bandwidth assumptions.

On [12 new tasks](benchmarks/metal/results/2026-12-13-studio/SEQUENCES.md#twelve-further-requests), the prompt provided only one example line and instructions for a regular sequence. All 12 fast requests reproduced the expected output. Median decode rose from 94.41 to **1,286.41 tokens/s** and median total time fell from 49.358 to 3.977 seconds. Every task passed both 10× thresholds. This includes four requests where two rows differed from the pattern.

The [answer-recovery measurements](benchmarks/metal/results/2026-12-08-answer-recovery/) compare the original empty answers with the budgeted decoder on the same Studio. The [M4 Max HTTP benchmark report](benchmarks/metal/results/2026-12-08-m4-max/README.md) covers single-stream throughput, reasoning budgets, concurrent requests, long-context retrieval, prefix retention, tool calls and structured output. The [benchmark client and run instructions](benchmarks/metal/) reproduce these workloads.

On a 64 GB M4 Max with MLX 0.32.5, a 38-token prompt about CPU caches produced the same 128 greedy output tokens in both modes. These are single-request CLI measurements. Peak memory is the MLX allocator's peak and excludes the operating system's file cache.

| PLE mode | Decode tokens/s | Peak MLX memory |
| --- | ---: | ---: |
| `--ple mmap` (default) | 39.4 | 19.84 GB |
| `--ple gpu` | 72.7 | 31.36 GB |

A second trial measured first-token latency over streaming HTTP on the same 64 GB M4 Max with GPU-resident PLE. Each trial opened project A, switched to project B with a different system prompt, then asked another question in project A. Across three trials, median first-token latency on the return to A fell from 1.81 s to 0.09 s. The server reused 2,416 of 2,436 prompt tokens, up from zero with the one-entry cache. Run `python3 scripts/bench-metal-cache.py` against a local server to repeat the comparison.

Long-context retrieval on the same Studio recovered three distinct passphrases near the start, middle and end of each ledger. The follow-up asked for the middle passphrase again. Times below are request start to first streamed content, one run per length. The 32K and 64K runs used a 3 GiB prompt cache. The 128K run used 4 GiB.

| Input tokens | Initial request | Cached follow-up |
| ---: | ---: | ---: |
| 32,666 | 21.01 s | 0.22 s |
| 65,422 | 44.43 s | 0.23 s |
| 130,800 | 92.80 s | 0.81 s |

## Checkpoint and verification

Both commands accept `--model-dir /path/to/checkpoint` for a complete local MLX checkpoint. The [text conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) is pinned at `a273992` and the [vision conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) at `8f55c01`. The latter requires about 32.2 GB on a fresh machine. With the pinned text checkpoint cached, qwengine reuses its first five identical shards and downloads about 6.4 GB. Keep both snapshots when relying on those shared files for offline inference. The NVIDIA NVFP4 checkpoint belongs to the CUDA backend.

The runtime pins [MLX-LM's Qwen4 vision support](https://github.com/ml-explore/mlx-lm/pull/2141) at `9e1accb`, which includes the [text model](https://github.com/ml-explore/mlx-lm/pull/2140). Run `bash setup.sh` again when upgrading from the text-only version.

Run the Metal checks with `.venv/bin/python -m unittest discover -s metal/tests -v`. They cover the numerical kernels, prefix reuse, draft acceptance, rejection and state replay, stop and reasoning boundaries, benchmark accounting and the traffic proof.

With a local `--vision` server on port 8080, run `.venv/bin/python benchmarks/metal/check_vision.py` to check image order, labels, a large table, streaming, follow-ups and text cache isolation. The script generates its fixtures locally. Use `--clients 3` to exercise simultaneous requests. See the [Mac Studio results and text replay](benchmarks/metal/results/2026-12-15-vision/) for the measured responses and checkpoint hashes.

The original [two-Spark engine](https://github.com/totally-tim/qwengine-dual-sparks) and its results follow.

## qwengine for two DGX Sparks

This is a fork of [satellitedown/qwengine](https://github.com/satellitedown/qwengine), a C++20 and CUDA inference engine for Qwen4-35B-A3B. Upstream runs the model on one Blackwell GPU. This fork adds tensor parallelism across two NVIDIA DGX Spark machines (GB10, `sm_121a`, 128 GB unified memory each), a continuous-batching scheduler, and a 1,048,576-token context window. The single-GPU `sm_120a` path (RTX 5090, RTX PRO 6000) is kept but was not re-tested for this fork; see the upstream README for it.

## What the fork adds

- TP=2 across two Sparks over both ConnectX-7 ports. A custom `libibverbs` RoCEv2 transport does the AllReduce, and decode runs it inside CUDA graphs. Prefill AllReduce is bit-exact BF16 and pipelines the transfer behind the kernel that produces it.
- A paged K8V8 KV cache with 64-token pages, plus a radix prefix cache that also stores Gated DeltaNet state checkpoints. Eviction weighs access frequency (a TinyLFU sketch) so long one-off prompts do not flush hot multi-turn sessions.
- Continuous batching for up to 32 running requests. While other requests are decoding, prefill drops to 256-token chunks so token gaps stay short; otherwise it uses `--prefill-chunk`.
- DFlash2 speculative decoding at TP=2, with a 49,152-row draft head and a 512-token prompt supplement. At TP=2, greedy and low-temperature requests verify a Sequoia-style tree of 3 to 8 draft nodes per step instead of one chain; `QWENGINE_SPEC_TREE=off` turns this off.
- `response_format` with `json_object` and `json_schema`, enforced by a token mask during decoding. The mask is off inside `<think>` blocks, so reasoning is unconstrained.
- `tool_choice` set to `required` or a named function is enforced by logit masking. Also `repetition_penalty`, a `thinking_budget` that closes the reasoning block before the limit, and parallel tool calls.
- Recurrent-depth looping (`--loop`) at TP=2. With `--loop-xhigh-only`, requests run one pass unless they ask for `reasoning_effort: xhigh` or set `loop_depth`.
- Qwen4-VL image input with 3D mRoPE.
- FP8 activation quantization for the A8 GEMMs now uses full-range block-64 E4M3 scales and FP32 MMA accumulation. The previous FP16-accumulated path underflowed on long prefills.
- SGLang-compatible `/metrics`, `/get_server_info`, `/get_load` and `/tokenize` endpoints, and an idle heartbeat between ranks so rank 0 stops serving when rank 1 dies.

## Measured results

All numbers come from one run of each harness on two DGX Sparks (CUDA 13.0, driver 580.178), serving [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with the [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter and the launch flags shown under [Run on two Sparks](#run-on-two-sparks).

The baseline is SGLang at TP=2 on the same machines and checkpoints, with a BF16 KV cache, DFlash2 speculative decoding, at most 24 running requests and 2,048-token prefill chunks, measured on 2026-12-07. qwengine was measured at commit `e3e6e74` on 2026-12-08. Both columns come from the same benchmark script.

### Single stream, 384 output tokens

| Prompt, reasoning effort | SGLang decode tok/s | qwengine decode tok/s | Ratio |
| --- | ---: | ---: | ---: |
| JSON, off | 191.1 | 335.5 | 1.76 |
| Code, off | 100.2 | 160.4 | 1.60 |
| Prose, off | 65.9 | 121.6 | 1.85 |
| JSON, high | 126.6 | 176.6 | 1.40 |
| Code, high | 86.8 | 166.1 | 1.91 |
| Prose, high | 70.5 | 148.2 | 2.10 |
| Mean of the six | 106.9 | 184.7 | 1.73 |

### Concurrent requests

Each level sends one wave of identical code prompts with reasoning off and 256 output tokens; aggregate throughput includes time to first token. An earlier SGLang sweep with a different client and settings recorded 713.6 tok/s at 16 and 798.2 tok/s at 24 concurrent code requests. qwengine has not been run through that sweep, so those numbers are not comparable with this table.

| Concurrency | SGLang aggregate tok/s | qwengine aggregate tok/s | Ratio | SGLang per-stream median | qwengine per-stream median | SGLang p95 TTFT | qwengine p95 TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 125.2 | 176.5 | 1.41 | 130.3 | 185.4 | 0.083 s | 0.061 s |
| 2 | 162.0 | 241.0 | 1.49 | 86.6 | 138.5 | 0.098 s | 0.115 s |
| 4 | 253.7 | 341.0 | 1.34 | 71.9 | 90.7 | 0.110 s | 0.091 s |
| 8 | 326.4 | 458.9 | 1.41 | 47.4 | 60.2 | 0.191 s | 0.187 s |
| 16 | 388.2 | 699.7 | 1.80 | 27.6 | 49.8 | 0.338 s | 0.215 s |
| 24 | 523.4 | 917.9 | 1.75 | 24.2 | 41.9 | 0.271 s | 0.279 s |

### Long context

| Prompt | Metric | SGLang | qwengine |
| --- | --- | ---: | ---: |
| 32,010 tokens | Cold prefill | 7,372 tok/s | 7,482 tok/s |
| | Cold needle found | no | yes |
| | Warm TTFT | 0.383 s | 0.085 s |
| | Warm decode | 87.1 tok/s | 193.3 tok/s |
| 127,868 tokens | Cold prefill | 7,843 tok/s | 8,129 tok/s |
| | Warm TTFT | 0.194 s | 0.091 s |
| | Warm decode | 101.2 tok/s | 151.6 tok/s |
| 8 agent sessions, second turn | Prefix cache hit rate | 99.56% | 99.56% |
| | Median TTFT | 0.161 s | 0.069 s |

Further checks on the same `e3e6e74` server, without an SGLang comparison:

- A 271,179-token prompt with three needles prefilled cold at 6,992 tok/s and found all three. The warm repeat hit 99.7% of the prefix cache with a TTFT of 0.292 s.
- During a cold 138,944-token prefill (5,504 tok/s), four concurrent 256-token streams had a p95 inter-token gap of 0.101 s and no gap over 1 s.
- All 26 structured-output cases produced schema-valid JSON (13 of 13 semantic checks passed), at 151 to 408 tok/s per case. Five invalid schemas were rejected with HTTP 400.
- Up to six concurrent tool-call requests on a cold cache each returned exactly one correct `get_weather` call.

The 1M-token and cache-churn runs below used the earlier commit `5b99340`, before the FP8 accumulation fix, and have not been repeated on `e3e6e74`.

| Run on `5b99340` | Result |
| --- | --- |
| 1,026,196-token prompt, cold | 6,367 tok/s prefill, 129.6 tok/s decode, 3 of 3 needles found |
| Same prompt, warm | 99.992% prefix cache hit, 0.209 s TTFT, 126.4 tok/s decode, 3 of 3 needles found |
| 8 hot 16K sessions, then two cold 127K scans | All 8 sessions kept a 99.6% hit rate after the scans, median TTFT 0.066 s, 0 tokens evicted |

## Requirements

- Two DGX Sparks connected port to port on both ConnectX-7 rails, with `rdma-core` installed. The RDMA buffers are pinned, so the server needs `LimitMEMLOCK=infinity` under systemd or `ulimit -l unlimited` in a shell.
- CUDA Toolkit 13.0 or newer with `nvcc` at `/usr/local/cuda/bin/nvcc` (the `spark` presets use that path), and an NVIDIA driver 580 or newer.
- CMake 3.24 or newer and a C++20 compiler that CUDA accepts (GCC 16 or older).

## Build and test

```bash
# DGX Spark, release build
cmake --preset spark
cmake --build --preset spark -j

# DGX Spark, with tests and benchmarks
cmake --preset spark-dev
cmake --build --preset spark-dev -j
ctest --preset spark-dev --output-on-failure

# RTX 5090 or RTX PRO 6000 (sm_120a)
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j
```

Both `spark` presets build into `build/`. The CPU-only tests are `text_and_spec`, `comm_cpu`, `radix_scheduler`, `structured_output` and `spec_tree`; select them with `ctest --preset spark-dev -R '<name>'`. `structured_output` skips its full-vocabulary check unless `QWENGINE_MODEL_DIR` or `QWENGINE_TEST_TOKENIZER` points at the tokenizer. The other tests need a GPU.

## Run on two Sparks

Rank 0 serves HTTP and hosts the rendezvous. Rank 1 connects to it and has no HTTP listener. Each rank waits up to 60 seconds for the other, so start them close together. The example addresses are the ConnectX-7 link addresses.

`QWENGINE_PLE_VRAM=0` keeps the 19 GiB PLE table in host memory through `mmap`, which leaves more unified memory for KV pages.

Rank 0:

```bash
QWENGINE_PLE_VRAM=0 ./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 --kv k8v8 \
  --max-running 32 --prefill-chunk 2048 --checkpoint-interval 2048 \
  --tp-size 2 --tp-rank 0 \
  --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3 \
  --host 0.0.0.0 --port 8080
```

Rank 1:

```bash
QWENGINE_PLE_VRAM=0 ./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 --kv k8v8 \
  --max-running 32 --prefill-chunk 2048 --checkpoint-interval 2048 \
  --tp-size 2 --tp-rank 1 \
  --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3
```

With these flags the server sized its KV cache to 4,980,736 tokens. `--kv-pages` and `--gdn-checkpoints` override the automatic sizing. `qwengine-serve --help` lists every flag.

To add recurrent-depth looping, pass the same Open-Channel v4 adapter directory to both ranks with `--loop /path/to/adapter`, for example [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B). Add `--loop-xhigh-only` to keep ordinary requests at one pass.

While idle, rank 0 pings rank 1 every 3 seconds. If rank 1 does not answer within 9 seconds, rank 0 marks itself unavailable, returns 503 on `/health` for one second and exits so a supervisor can restart the pair.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat completions, streaming or not |
| `GET /v1/models` | Served model ID |
| `GET /health` | 200 when ready, 503 when the engine is unavailable |
| `GET /metrics` | Prometheus metrics with SGLang's `sglang:*` names |
| `GET /get_server_info`, `GET /get_model_info`, `GET /get_load` | SGLang-compatible server, model and load info |
| `POST /tokenize` | Token IDs for a string |

`/v1/chat/completions` accepts `reasoning_effort` (`off`, `low`, `high`, `xhigh`), `thinking_budget`, `tools` and `tool_choice`, `response_format`, `repetition_penalty`, `image_url` content parts and `stream_options.include_usage`.

## Credits and license

The engine is [satellitedown/qwengine](https://github.com/satellitedown/qwengine), which is derived in part from fngine, ingine, Cinference and NInfer. [NOTICE](NOTICE) lists their sources and licenses.

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- NVFP4 quantizations: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [Integral-Inference/Qwen4-35B-A3B-NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).
- DFlash2 drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- Recurrent-depth loop format and adapter: Jason Titus, [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT).

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
