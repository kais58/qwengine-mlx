// Retain the first 512 (negative score, block number) pairs per run.
// FIRST sorts tiles of 1024. Subsequent passes merge two sorted halves,
// each of which already contains its input's best 512. Only IDs spill.
constexpr uint W = 4;
constexpr uint count = FIRST ? 1024 : 512;
constexpr uint lanes = count / W;
constexpr uint invalid = 0xffffffffu;
const uint tile = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_position_in_threadgroup.x;
const uint start = tile * 1024;
const uint base = lane * W;
uint id[W];
float val[W];
#pragma unroll
for (uint i = 0; i < W; ++i) {
    const uint pos = start + base + i;
    if constexpr (FIRST) {
        id[i] = pos < n ? pos : invalid;
        val[i] = pos < n ? scores[row * n + pos] : INFINITY;
    } else {
        // Reverse the second run to form a bitonic sequence. The smaller
        // member of each opposite pair belongs in the lower half. Pad
        // absent runs after even a real masked (+infinity) entry.
        uint a = prev[row * stride + pos];
        uint b = start + 512 >= stride ? invalid
            : prev[row * stride + start + 1023 - base - i];
        float av = a == invalid ? INFINITY : scores[row * n + a];
        float bv = b == invalid ? INFINITY : scores[row * n + b];
        bool left = av < bv || (av == bv && a < b);
        val[i] = left ? av : bv;
        id[i] = left ? a : b;
    }
}
threadgroup float values[count];
threadgroup uint ids[count];
for (uint width = FIRST ? 2 : 512; width <= count; width *= 2) {
    bool desc = (base & width) != 0;
    // Comparisons across SIMD groups require two barriers per round.
    for (uint j = width / 2; j >= 32 * W; j >>= 1) {
        #pragma unroll
        for (uint i = 0; i < W; ++i) {
            values[lane + i * lanes] = val[i];
            ids[lane + i * lanes] = id[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < W; ++i) {
            uint partner = (lane ^ (j / W)) + i * lanes;
            float other = values[partner];
            uint k = ids[partner];
            bool lower = other < val[i] || (val[i] == other && k < id[i]);
            if (lower ^ desc ^ bool(base & j)) {
                val[i] = other;
                id[i] = k;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Inside a SIMD group shuffle both the value and the tie-breaker.
    #pragma unroll
    for (uint j = 16 * W; j >= W; j >>= 1) {
        if (j >= width) continue;
        #pragma unroll
        for (uint i = 0; i < W; ++i) {
            float other = simd_shuffle_xor(val[i], ushort(j / W));
            uint k = simd_shuffle_xor(id[i], ushort(j / W));
            bool lower = other < val[i] || (val[i] == other && k < id[i]);
            if (lower ^ desc ^ bool(base & j)) {
                val[i] = other;
                id[i] = k;
            }
        }
    }
    // The remaining comparisons stay in registers.
    #pragma unroll
    for (uint j = W / 2; j; j >>= 1) {
        if (j >= width) continue;
        #pragma unroll
        for (uint i = 0; i < W; ++i) {
            if ((i & j) != 0) continue;
            float other = val[i + j];
            uint k = id[i + j];
            bool lower = other < val[i] || (val[i] == other && k < id[i]);
            if (lower ^ bool((base + i) & width)) {
                val[i + j] = val[i];
                id[i + j] = id[i];
                val[i] = other;
                id[i] = k;
            }
        }
    }
}
if (base < 512) {
    #pragma unroll
    for (uint i = 0; i < W; ++i)
        out[(row * threadgroups_per_grid.x + tile) * 512 + base + i] = id[i];
}
