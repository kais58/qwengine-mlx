"""Shared MLX scheduling and speculative decoding options."""

import os

import mlx.core as mx


# Bound the scratch buffers for the 128-partition attention kernel. Only
# prompt lookups can exceed the draft checkpoint's eight prediction rows.
MATCH_LOOKUP_LIMIT = 128


def _buffer_defaults(gpu_ple, defaults):
    if (
        gpu_ple
        and hasattr(mx, "config")
        and mx.device_info()["device_name"] == "Apple M4 Max"
    ):
        # MLX caches the first queried default. Loading the model normally
        # primes both limits to 50 on a Max GPU before this engine exists.
        return {
            name: value
            for name, value in defaults.items()
            if name not in os.environ and mx.config.get(name, 50) == 50
        }
    return {}


def decode_buffers(gpu_ple, concurrency):
    if concurrency != 1:
        return {}
    return _buffer_defaults(
        gpu_ple, {"MLX_MAX_OPS_PER_BUFFER": 600, "MLX_MAX_MB_PER_BUFFER": 1024}
    )


def batch_buffers(gpu_ple, concurrency):
    # The serial op limit slowed down batches at 8K and beyond. Lift just
    # the MB split so large KV buffers need fewer command buffer commits.
    if not 2 <= concurrency <= 32:
        return {}
    return _buffer_defaults(gpu_ple, {"MLX_MAX_MB_PER_BUFFER": 512})


def add_speculation_options(p):
    p.add_argument(
        "--match-greedy",
        action="store_true",
        help=f"use single-token arithmetic in greedy verification (up to {MATCH_LOOKUP_LIMIT} lookup rows)",
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--dflash",
        action="store_true",
        help="fetch and use the pinned RadixArk DFlash2 draft weights",
    )
    source.add_argument(
        "--dflash-dir",
        help="local RadixArk DFlash2 checkpoint for serial generation",
    )
    p.add_argument(
        "--draft-width",
        type=int,
        choices=range(2, 9),
        default=8,
        help="verification rows including anchor",
    )
    p.add_argument(
        "--prompt-lookup",
        type=int,
        nargs="?",
        const=768,
        default=0,
        metavar="WIDTH",
        help="verify matching prompt spans up to WIDTH rows (default 768)",
    )


def check_speculation(p, args):
    if args.match_greedy and not (args.dflash or args.dflash_dir or args.prompt_lookup):
        p.error("--match-greedy requires a draft or --prompt-lookup")
    if args.prompt_lookup and not 2 <= args.prompt_lookup <= 1024:
        p.error("--prompt-lookup needs 2 to 1024 rows or 0 to disable")
    if args.dflash or args.dflash_dir or args.prompt_lookup:
        if args.ple != "gpu":
            p.error("speculation requires --ple gpu")
        if getattr(args, "max_running", 1) != 1:
            p.error("speculation requires --max-running 1")
        if not getattr(args, "greedy", True):
            p.error("speculation requires --greedy")


def load_drafter(model, args):
    if not (args.dflash or args.dflash_dir):
        return None
    from .draft import Drafter

    return Drafter(model, args.dflash_dir)
