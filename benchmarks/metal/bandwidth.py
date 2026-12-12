"""Read a working set larger than cache using Metal. Reports input bytes per second."""

import json
import statistics
import time

import mlx.core as mx


def measure(mib, unroll, threads, repeats=16):
    # Each lane consumes one float4 per iteration. A per-SIMD-group checksum
    # keeps all loads observable without having to write an entire second array.
    kernel = mx.fast.metal_kernel(
        name="qwengine_read_bandwidth",
        input_names=["x"],
        output_names=["out"],
        source="""
        uint tid = thread_position_in_grid.x;
        auto v = reinterpret_cast<const device float4*>(x);
        float4 total = float4(0.0f);
        for (uint i=0; i<U; i++) {
            total += v[tid + i * STRIDE];
        }
        float check = simd_sum(total.x + total.y + total.z + total.w);
        if (thread_index_in_simdgroup == 0) out[tid/32] = check;
        """,
    )
    x = mx.random.uniform(shape=(mib * 1024**2 // 4,))
    mx.eval(x)
    lanes = x.size // (unroll * 4)

    def read():
        return kernel(
            inputs=[x],
            template=[("STRIDE", lanes), ("U", unroll)],
            grid=(lanes, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(lanes // 32,)],
            output_dtypes=[mx.float32],
        )[0]

    expected = mx.sum(read()).item()
    assert abs(expected / x.size - 0.5) < 0.001
    rates = []
    for _ in range(7):
        start = time.perf_counter()
        # Multiple dispatches per timed interval amortize host synchronization.
        # Submit separately so a graph optimizer cannot combine identical reads.
        outputs = []
        for _ in range(repeats):
            result = read()
            mx.async_eval(result)
            outputs.append(result)
        mx.eval(outputs)
        rates.append(round(x.nbytes * repeats / (time.perf_counter() - start) / 1e9, 3))
        assert all(mx.sum(y).item() == expected for y in outputs)
    return dict(
        mib=mib,
        unroll=unroll,
        threads=threads,
        reads=repeats,
        GB_s=rates,
        median_GB_s=statistics.median(rates),
    )


if __name__ == "__main__":
    mx.random.seed(0)
    for size in (256, 1024):
        for unroll in (1, 4, 8, 16):
            for threads in (128, 256):
                print(json.dumps(measure(size, unroll, threads)), flush=True)
