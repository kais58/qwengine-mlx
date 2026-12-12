"""Time the certified and recorded weight streams without doing inference.

Generate incompressible-looking uint32 data, address the same expert IDs at
each pass and compare every output checksum to independent MLX reductions.
The result is effective input bandwidth for a synthetic read. It can include
cache hits and is neither generated tokens/s nor a physical bandwidth limit.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import mlx.core as mx
import numpy as np

from check_bound import check, committed


def group(rows, widths):
    result = []
    offset = 0
    for w in widths:
        result.append(sorted(set().union(*rows[offset : offset + w])))
        offset += w
    if offset != len(rows):
        raise ValueError("partition misses target rows")
    return result


def schedules(path, proof, sizes, proposals):
    if proof.get("free_start", 0):
        raise ValueError("use a complete, zero-credit prediction certificate")
    costs = check(proof, sizes, path, proposals)
    plans = {"serial": [], "recorded": [], "oracle": []}
    witnesses = {
        p["case"]: p["witness"]
        for p in proof["bounds"]
        if p["width"] == 384 and p["credit_mib"] == 0
    }
    with np.load(path, allow_pickle=False) as data:
        for k, partition in witnesses.items():
            route, blocks = data[k], data[k + "_rounds"]
            accepted = committed(route, blocks)
            plans["serial"] += [sorted(row) for row in accepted]
            plans["recorded"] += group(committed(route, None), blocks[:, 0].tolist())
            plans["oracle"] += group(accepted, partition)
    shared, expert = sum(sizes["dense"].values()), sizes["expert"]
    certified = sum(costs[(384, 0)].values())
    if len(plans["serial"]) != 2304 or certified != sum(
        shared + expert * len(block) for block in plans["oracle"]
    ):
        raise ValueError("missing traces or wrong cost")
    return plans


def make_data(rows, nbytes, seed):
    # Each 32-bit output is a reversible mixing of its word address.
    fill = mx.fast.metal_kernel(
        name="qwengine_fill_bank",
        input_names=["seed"],
        output_names=["data"],
        source="""
        uint i = thread_position_in_grid.x;
        uint x = i ^ (i >> 16);
        x = x * 0x7feb352du + uint(seed);
        x ^= x >> 15; x *= 0x846ca68bu;
        data[i] = x ^ (x >> 16);
        """,
    )
    n = nbytes // 4
    data = fill(
        inputs=[seed],
        grid=(rows * n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[mx.uint32],
    )[0]
    ref = mx.sum(data, axis=1)
    mx.eval(data, ref)
    return data, ref.tolist()


def reader(shared, expert, count):
    # Multiple banks keep the Metal/MLX indices below 2^31 words on 4-bit Qwen4.
    # A threadgroup reads 16 KiB. There is one partially filled group in shared.
    if shared % 16 or expert % 16384 or count % 8:
        raise ValueError("unexpected tensor layout")
    banks = 8
    per_bank = count // banks
    weights, sums = make_data(1, shared, 0x6DA30577)
    refs = []
    data = []
    for b in range(banks):
        array, checks = make_data(per_bank, expert, 0x15331 + 0x16736013 * b)
        data.append(array)
        refs.extend(checks)
    names = [f"bank{b}" for b in range(banks)]
    select = "\n".join(
        f"case {b}: base = reinterpret_cast<const device uint4*>({name}); break;"
        for b, name in enumerate(names)
    )
    kernel = mx.fast.metal_kernel(
        name="qwengine_read_plan",
        input_names=["common", *names, "ids"],
        output_names=["out"],
        source="""
        uint g = threadgroup_position_in_grid.x;
        uint lane = thread_position_in_threadgroup.x;
        uint i = g * 1024 + lane;
        uint end = COMMON;
        const device uint4* base = reinterpret_cast<const device uint4*>(common);
        if (g >= FIRST) {
            uint block = g - FIRST;
            uint id = ids[block / GROUPS];
            switch (id / PER_BANK) {
                SELECT_BANK
            }
            i = (id % PER_BANK * GROUPS + block % GROUPS) * 1024 + lane;
            end = 0xffffffffu;
        }
        uint4 total = uint4(0);
        for (uint j = 0; j < 8; ++j, i += 128) {
            if (i < end) total += base[i];
        }
        uint sum = simd_sum(total.x + total.y + total.z + total.w);
        if (!thread_index_in_simdgroup) out[thread_position_in_grid.x / 32] = sum;
        """.replace("SELECT_BANK", select),
    )
    first, blocks = (shared + 16383) // 16384, expert // 16384

    def run(ids):
        groups = first + len(ids) * blocks
        checks = kernel(
            inputs=[weights, *data, ids],
            template=[
                ("COMMON", shared // 16),
                ("FIRST", first),
                ("GROUPS", blocks),
                ("PER_BANK", per_bank),
            ],
            grid=(groups * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(groups * 4,)],
            output_dtypes=[mx.uint32],
        )[0]
        return mx.sum(checks)

    def prepare(plan):
        ids = [mx.array(k, mx.uint32) for k in plan]
        mx.eval(ids)
        expected = [(sums[0] + sum(refs[k] for k in block)) % (2**32) for block in plan]
        nbytes = sum(shared + len(k) * expert for k in plan)

        def measure():
            start = time.perf_counter()
            results = []
            for step in ids:
                x = run(step)
                mx.async_eval(x)
                results.append(x)
            mx.eval(results)
            elapsed = time.perf_counter() - start
            if [x.item() for x in results] != expected:
                raise ValueError("input checksum mismatch")
            return elapsed

        return measure, nbytes

    return prepare


def main(directory, repeats):
    if repeats < 1:
        raise ValueError("need at least one pass")
    if directory is None:
        # Small checksum test including the partial group, all banks and
        # two independent schedules over the same input data.
        prepare = reader(16 * 1024 + 256, 65536, 32)
        for groups in [[[0, 2, 14, 18, 31], [18]], [list(range(32))]]:
            test, nbytes = prepare(groups)
            test()
            print("Verified", nbytes, "bytes")
        return
    proof = json.loads((directory / "predictions.json").read_text())
    sizes = json.loads((directory / "weights.json").read_text())
    plans = schedules(
        directory / "verified-routes.npz", proof, sizes, directory / "agreement.npz"
    )
    prepare = reader(sum(sizes["dense"].values()), sizes["expert"], 40 * 256)
    runs = {name: prepare(plan) for name, plan in plans.items()}
    measured = {k: [] for k in runs}
    warm, _ = prepare(plans["serial"][:8])
    warm()
    for repeat in range(repeats):
        order = list(runs)
        shift = repeat % len(order)
        for name in order[shift:] + order[:shift]:
            run, size = runs[name]
            measured[name].append(run())
    records = {}
    for name, times in measured.items():
        n = runs[name][1]
        records[name] = dict(
            passes=len(plans[name]),
            bytes=n,
            seconds=times,
            median_GB_s=median(n / dt / 1e9 for dt in times),
            median_synthetic_rows_s=median(2304 / dt for dt in times),
        )
    print(
        json.dumps(
            dict(
                routes_sha256=proof["routes_sha256"],
                certificate_sha256=hashlib.sha256(
                    (directory / "predictions.json").read_bytes()
                ).hexdigest(),
                measurements=records,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measure",
        type=Path,
        metavar="RESULTS",
        help="replay the full study (about 20 GB resident). Default runs a small checksum test",
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    main(args.measure, args.repeats)
