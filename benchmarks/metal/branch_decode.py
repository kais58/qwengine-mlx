"""Greedy answers to equal-length questions about a common document.

Give two to 32 JSON strings, one complete prompt per line. The longest
common input must span at least 2048 tokens. This experimental M4 Max
path operates offline, with one immutable prefix and a fixed batch.
"""

import argparse
from copy import deepcopy
import json
from os.path import commonprefix
from pathlib import Path
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parallel_decode import check_memory, collect, encode, read  # noqa: E402
from check_submissions import MB, limits, prefill  # noqa: E402


def split(inputs, steps):
    """Leave at least the last token private even for identical questions."""
    if not 2 <= len(inputs) <= 32 or len({len(row) for row in inputs}) != 1:
        raise ValueError("use 2 to 32 prompts with equal token counts")
    if type(steps) is not int or not 1 <= steps <= 128:
        raise ValueError("request 1 to 128 new tokens per row")
    end = len(inputs[0])
    n = min(len(commonprefix(inputs)), end - 1)
    if not 2048 <= n <= 65536 or end - n > 128:
        raise ValueError("need 2048 to 65536 shared tokens and 1 to 128 private tokens")
    return n


def greedy(model, state, ids, eos, steps, config):
    """Complete one or several sequences and count only tokens before EOS."""
    import mlx.core as mx

    outputs = [[] for _ in range(ids.shape[0])]
    done = set()
    with mx.config.scoped_update(**config):
        for j in range(steps):
            scores = model(ids, cache=state)
            scores = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
            nxt = mx.argmax(scores, axis=-1).astype(mx.int32)
            mx.async_eval(nxt)
            if j:
                collect(outputs, done, ids.reshape(-1).tolist(), eos)
                if len(done) == len(outputs):
                    break
            ids = nxt
        else:
            collect(outputs, done, ids.reshape(-1).tolist(), eos)
        mx.eval(nxt, [c.state for c in state])
    return outputs


def scalar(model, ids, prefix, begin, eos, steps):
    state = model.make_cache() if prefix is None else deepcopy(prefix)
    prefill(model, ids, begin, ids.shape[1] - 1, state)
    return greedy(model, state, ids[:, -1:], eos, steps, limits("single", 0, 0, 0))[0]


def decode(model, view, prompts, eos, steps, mode="shared"):
    import mlx.core as mx
    from mlx_lm.generate import _merge_caches
    from shared_prefix import fork

    n = split(prompts, steps)
    if mode not in ("independent", "cached", "copy", "shared"):
        raise ValueError("unknown cache strategy")
    if mode == "copy" and len(prompts) * n > 262144:
        raise ValueError("full copies exceed the comparison budget")
    if mode in ("cached", "independent"):
        # Keep every scalar matmul the same size with and without reuse.
        n = n // 1024 * 1024 if mode == "cached" else 0
    ids = mx.array(prompts, dtype=mx.int32)
    mx.eval(ids)
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter_ns()
    prefix = None
    if n:
        prefix = model.make_cache()
        prefill(model, ids[:1], 0, n, prefix)
    ready = perf_counter_ns()
    if mode in ("independent", "cached"):
        rows = []
        for i in range(len(prompts)):
            rows.append(scalar(model, ids[i : i + 1], prefix, n, eos, steps))
            check_memory(mx)
    else:
        if mode == "shared":
            state, active = fork(prefix, len(prompts)), view
        else:
            state, active = _merge_caches([prefix] * len(prompts)), model
        config = (
            {MB: 512} if ids.shape[1] + steps <= 131072 // len(prompts) + 256 else {}
        )
        with mx.config.scoped_update(**config):
            for j in range(n, ids.shape[1] - 1):
                active.model(ids[:, j : j + 1], cache=state)
                mx.eval([c.state for c in state])
                check_memory(mx)
        rows = greedy(active, state, ids[:, -1:], eos, steps, config)
    mx.synchronize()
    end = perf_counter_ns()
    return rows, dict(
        shared=n,
        prefill_ns=ready - start if n else 0,
        elapsed_ns=end - start,
        peak=check_memory(mx),
    )


def load(path):
    import mlx.core as mx
    import shared_prefix
    from qwengine_mlx.backend import load_engine

    info = mx.device_info()
    if info["device_name"] != "Apple M4 Max" or info["memory_size"] < 64 * 2**30:
        raise ValueError("this profile requires an M4 Max with at least 64 GiB")
    mx.set_cache_limit(1024**3)
    model, tok, _ = load_engine(path, "gpu")
    mx.eval(model.parameters())
    return model, shared_prefix.decoder(model), tok


def run(cfg):
    from mlx_lm.utils import load_tokenizer

    path = cfg.checkpoint.expanduser().resolve(strict=True)
    reader = load_tokenizer(path)
    texts = read(cfg.input)
    ids = [encode(reader, p) for p in texts]
    del reader, texts
    split(ids, cfg.max_new)
    model, view, tok = load(path)
    answers, info = decode(model, view, ids, frozenset(tok.eos_token_ids), cfg.max_new)
    for i, row in enumerate(answers):
        print(
            json.dumps(
                dict(
                    index=i,
                    text=tok.decode(row),
                    tokens=len(row),
                    finish="length" if len(row) == cfg.max_new else "stop",
                ),
                ensure_ascii=False,
            )
        )
    print(
        f"{info['shared']} common input tokens, {sum(map(len, answers))} answer tokens, "
        f"{info['elapsed_ns'] / 1e9:.3f} s including prefill, "
        f"{info['peak'] / 2**30:.2f} GiB MLX peak",
        file=sys.stderr,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--max-new", type=int, default=32)
    args = p.parse_args()
    try:
        run(args)
    except (OSError, ValueError, MemoryError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
