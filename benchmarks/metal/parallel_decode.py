"""Greedy throughput for short independent prompts on one 64 GiB M4 Max.

Input is one JSON string per line. Output records keep input order and
include no padding or post-stop tokens. This is an offline workload with
its own model instance. It does not configure or contact a chat server.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import perf_counter_ns

MAX_BATCH = 256
MAX_CONTEXT = 256
GROUP = 128


def encode(tokenizer, prompt):
    return list(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=None,
            reasoning_effort="off",
            return_dict=False,
        )
    )


def batches(prompts, limit):
    """Bucket by length, reserving a full final group whenever possible."""
    if not 1 <= limit <= MAX_BATCH:
        raise ValueError("invalid batch size")
    rows = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    start = 0
    while start < len(rows):
        n = len(rows) - start
        more = (n - 1) // limit
        size = min(n, limit)
        if n >= GROUP * (more + 1):
            size = min(size, n - GROUP * more)
        yield rows[start : start + size]
        start += size


def prepare(inputs, steps):
    if not (inputs and len(inputs) <= MAX_BATCH and type(steps) is int and steps >= 1):
        raise ValueError("expected a batch of at most 256 and a positive output limit")
    lengths = [len(x) - 1 for x in inputs]
    size = max(lengths)
    if min(lengths) < 1 or size + 1 + steps > MAX_CONTEXT:
        raise ValueError(
            "each prompt needs at least two tokens and must fit with the output in 256 tokens"
        )
    pad = [size - n for n in lengths]
    prefix = [seq[:-1] + [0] * extra for seq, extra in zip(inputs, pad, strict=True)]
    last = [[seq[-1]] for seq in inputs]
    return lengths, pad, prefix, last


@contextmanager
def group_experts(model, enabled):
    """Group expert projections across rows without mixing any KV or recurrent states."""
    if not enabled:
        yield
        return
    from mlx import nn
    from qwengine_mlx.backend import MetalExperts
    from qwengine_mlx.qmv import MetalSwitch

    class Grouped(nn.Module):
        def __init__(self, block):
            super().__init__()
            self.block = block
            self.eval()

        def __call__(self, x):
            b, n, h = x.shape
            if b > 1 and GROUP <= b * n <= 1024:
                return self.block(x.reshape(1, b * n, h)).reshape(b, n, h)
            return self.block(x)

    originals = [layer.mlp for layer in model.layers]
    if len(originals) != 40 or not all(
        type(m) is MetalExperts
        and not m.training
        and type(m.switch_mlp) is MetalSwitch
        and not m.switch_mlp.ordered
        for m in originals
    ):
        raise ValueError("expected the M4 Max Qwen4 Q4 expert path")
    try:
        for layer, m in zip(model.layers, originals, strict=True):
            layer.mlp = Grouped(m)
        yield
    finally:
        for layer, m in zip(model.layers, originals, strict=True):
            layer.mlp = m


def collect(outputs, done, step, eos):
    """Record the first stop once. Other rows may still need decoding."""
    for i, (tokens, token) in enumerate(zip(outputs, step, strict=True)):
        if i in done:
            continue
        if token in eos:
            done.add(i)
        else:
            tokens.append(token)


def budget(rows):
    """Only the largest offline batches may use up to 50 GiB on this GPU."""
    return (50 if rows > 224 else 47.5) * 2**30


def check_device(info, rows):
    if info["device_name"] != "Apple M4 Max" or info["memory_size"] < 64 * 2**30:
        raise ValueError("this profile requires an M4 Max with at least 64 GiB")
    if rows > 224 and info.get("max_recommended_working_set_size", 0) < 56 * 2**30:
        raise ValueError(
            "more than 224 rows requires a recommended GPU working set of 56 GiB"
        )


def check_memory(mx, rows=1):
    peak = mx.get_peak_memory()
    if peak > budget(rows):
        raise MemoryError(
            f"MLX peak {peak / 2**30:.3f} GiB exceeds the batch test budget"
        )
    return peak


def decode(model, inputs, eos, steps, block=2, *, audit=None):
    """Read one batch and stop counting each row at its own end token."""
    import mlx.core as mx

    if block not in (2, 3, 4):
        raise ValueError("use a prefill step of 2, 3 or 4")
    lengths, pad, prefix, last = prepare(inputs, steps)
    if any(pad):
        from mlx_lm.generate import _merge_caches

        cache = _merge_caches([model.make_cache() for _ in inputs])
        for c in cache:
            c.prepare(lengths=lengths, right_padding=pad)
    else:
        cache = model.make_cache()
    ids = mx.array(prefix)
    y = mx.array(last)
    mx.eval(ids, y)
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    clocks = []
    outputs = [[] for _ in inputs]
    done = set()
    start = perf_counter_ns()
    for i in range(0, ids.shape[1], block):
        model.model(ids[:, i : i + block], cache=cache)
        mx.eval([c.state for c in cache])
        check_memory(mx, len(inputs))
    if any(pad):
        for c in cache:
            c.finalize()
        mx.eval([c.state for c in cache])
        check_memory(mx, len(inputs))
    prefilled = perf_counter_ns() - start
    for j in range(steps):
        previous = y
        logits = model(previous, cache=cache)
        # Keep BF16 ties after normalization, as in ordinary greedy decoding.
        y = mx.argmax(logits - mx.logsumexp(logits, axis=-1, keepdims=True), axis=-1)
        if audit is not None:
            audit(logits, None)
        del logits
        mx.async_eval(y)
        if j:
            collect(outputs, done, previous.reshape(-1).tolist(), eos)
            clocks.append(perf_counter_ns() - start)
            if len(done) == len(outputs):
                break
        check_memory(mx, len(inputs))
    else:
        collect(outputs, done, y.reshape(-1).tolist(), eos)
        clocks.append(perf_counter_ns() - start)
    mx.eval(y, [c.state for c in cache])
    end = perf_counter_ns() - start
    peak = check_memory(mx, len(inputs))
    if audit is not None:
        audit(None, cache)
    return outputs, dict(
        prefill_ns=prefilled,
        clock_ns=clocks,
        end_ns=end,
        peak_bytes=peak,
        input_tokens=sum(map(len, inputs)),
        padded=sum(pad),
        stops=len(done),
    )


def read(path):
    rows = []
    with path.open(encoding="utf-8") as lines:
        for i, line in enumerate(lines, 1):
            try:
                text = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"invalid JSON on line {i}") from None
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"expected a nonempty JSON string on line {i}")
            rows.append(text)
    if not rows:
        raise ValueError("no prompts")
    return rows


def tokenize(tok, texts, steps):
    prompts = []
    for i, text in enumerate(texts, 1):
        prompt = encode(tok, text)
        if not 2 <= len(prompt) <= MAX_CONTEXT - steps:
            raise ValueError(
                f"prompt {i} has {len(prompt)} tokens, expected 2 to {MAX_CONTEXT - steps} with this output limit"
            )
        prompts.append(prompt)
    return prompts


def run(args):
    start = perf_counter_ns()
    texts = read(args.input)
    disk_ns = perf_counter_ns() - start
    import mlx.core as mx
    from mlx_lm.utils import load_tokenizer
    from qwengine_mlx.backend import load_engine

    check_device(mx.device_info(), min(args.batch, len(texts)))
    path = args.checkpoint.expanduser().resolve(strict=True)
    # Fail on overlong inputs before allocating model weights.
    reader = load_tokenizer(path)
    start = perf_counter_ns()
    prompts = tokenize(reader, texts, args.max_new)
    read_ns = disk_ns + perf_counter_ns() - start
    del texts, reader
    mx.set_cache_limit(512 * 2**20)
    model, tok, _ = load_engine(path, args.ple)
    mx.eval(model.parameters())
    eos = frozenset(tok.eos_token_ids)
    start = perf_counter_ns()
    results = [None] * len(prompts)
    with group_experts(model, not args.native):
        for ids in batches(prompts, args.batch):
            items = [prompts[i] for i in ids]
            outputs, stats = decode(model, items, eos, args.max_new, args.block)
            for i, o in zip(ids, outputs, strict=True):
                results[i] = dict(
                    index=i,
                    text=tok.decode(o),
                    tokens=len(o),
                    finish="length" if len(o) == args.max_new else "stop",
                )
            seconds = stats["end_ns"] / 1e9
            count = sum(map(len, outputs))
            print(
                f"{len(ids)} prompts, {stats['padded']} padding tokens, {count} answer tokens, "
                f"{seconds:.3f} s with prefill, {count / seconds:.2f} tok/s combined, "
                f"{stats['peak_bytes'] / 2**30:.2f} GiB MLX peak",
                file=sys.stderr,
            )
    for row in results:
        print(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    sys.stdout.flush()
    elapsed = (read_ns + perf_counter_ns() - start) / 1e9
    count = sum(r["tokens"] for r in results)
    print(
        f"{count} answer tokens in {elapsed:.3f} s excluding model loading, "
        f"{count / elapsed:.2f} tok/s including file I/O",
        file=sys.stderr,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="UTF-8 JSONL with one JSON string per row")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--batch", type=int, default=192, help="prompts per batch, up to 256"
    )
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--block", type=int, choices=(2, 3, 4), default=2)
    p.add_argument(
        "--native", action="store_true", help="leave the expert layers unchanged"
    )
    p.add_argument("--ple", choices=("mmap", "gpu"), default="gpu")
    args = p.parse_args()
    if not (1 <= args.batch <= MAX_BATCH and 1 <= args.max_new <= MAX_CONTEXT - 2):
        p.error("use 1 to 256 rows and a positive output limit that fits in 256 tokens")
    try:
        run(args)
    except (OSError, ValueError, MemoryError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
