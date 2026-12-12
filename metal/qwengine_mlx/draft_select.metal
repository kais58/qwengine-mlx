// One SIMD group scores each of the 16 candidates. All 512 threads use
// the same predecessor and advance to the next position together.
const uint lane = thread_index_in_simdgroup;
const uint rank = simdgroup_index_in_threadgroup;
threadgroup float score[16];
threadgroup uint ids[16];
threadgroup uint prev;
if (!rank && !lane) prev = uint(anchor);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint i = 0; i < length; ++i) {
    uint code = keys[16 * i + rank];
    uint word = uint(mapping[0xffffu - (code & 0xffffu)]);
    uint bits = code >> 16;
    bits ^= (bits & 0x8000u) ? 0x8000u : 0xffffu;
    float base = as_type<float>(bits << 16);

    // Two runs of four match MLX's contiguous FP32 sum over 256 columns.
    float v = 0;
    for (uint p = 0; p < 2; ++p) {
        for (uint j = 0; j < 4; ++j) {
            uint k = p * 128 + 4 * lane + j;
            float step = float(pred[prev * 256 + k]) * float(g[i * 256 + k]);
            v += float(succ[word * 256 + k]) * step;
        }
    }
    float total = simd_sum(v);
    if (!lane) {
        score[rank] = base + total;
        ids[rank] = word;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!rank) {
        float value = lane < 16 ? score[lane] : -INFINITY;
        float best = simd_max(value);
        uint first = simd_min(value == best ? lane : 32u);
        // The winning softmax share is a scheduling hint only. Neither
        // candidate choice nor target acceptance uses this probability.
        float confidence = 0;
        if constexpr (ADAPTIVE)
            confidence = 1.0f / simd_sum(fast::exp((value - best) / 0.75f));
        if (!lane) {
            prev = ids[first];
            out[i] = prev;
            if constexpr (ADAPTIVE) prob[i] = confidence;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
