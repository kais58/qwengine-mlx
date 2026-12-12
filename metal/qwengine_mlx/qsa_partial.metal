// Qwen4 sparse attention using the M4 Max MLX SDPA vector reduction order.
// Keep the 128 key partitions fixed across draft widths (upstream e2e0227).
// Read directly from the KV buffers and round partial numerators to BF16.
// Adjacent query heads share the same KV head and selection. Reuse each
// fetched vector while keeping independent per-head softmax accumulators.
constexpr uint G = 2;
const uint lane = thread_index_in_simdgroup;
const uint col = lane * 8;
const uint head = G * (thread_position_in_grid.x / 32);
const uint split = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint rows = threads_per_grid.z;
const uint selection = ((head / 16) * rows + t) * 2052;
const uint base = (head / 8) * length * 256 + col;
float query[G][8];
float value[G][8] = {};
float peak[G], mass[G] = {};
#pragma unroll
for (uint g = 0; g < G; ++g) {
    peak[g] = -FLT_MAX;
    const uint root = (head + g) * rows + t;
    for (uint j = 0; j < 8; ++j)
        query[g][j] = float(q[root * 256 + col + j]) * 0.0625f;
}
for (uint s = split; s < 2052; s += SPLITS) {
    uint at = selection + s;
    if (!valid[at]) continue;
    uint p = base + uint(idx[at]) * 256;
    T packed_k[8], packed_v[8];
    for (uint j = 0; j < 8; ++j) {
        packed_k[j] = k[p + j];
        packed_v[j] = v[p + j];
    }
    #pragma unroll
    for (uint g = 0; g < G; ++g) {
        float product = 0;
        for (uint j = 0; j < 8; j++)
            product += query[g][j] * float(packed_k[j]);
        float score = simd_sum(product);
        float pivot = max(score, peak[g]);
        float share = fast::exp(peak[g] - pivot);
        float weight = fast::exp(score - pivot);
        mass[g] = mass[g] * share + weight;
        for (uint j = 0; j < 8; j++)
            value[g][j] = value[g][j] * share + weight * float(packed_v[j]);
        peak[g] = pivot;
    }
}
#pragma unroll
for (uint g = 0; g < G; ++g) {
    const uint offset = ((head + g) * rows + t) * SPLITS + split;
    if (lane == 0) {
        weights[2 * offset] = peak[g];
        weights[2 * offset + 1] = mass[g];
    }
    for (uint j = 0; j < 8; j++)
        parts[offset * 256 + col + j] = T(value[g][j]);
}
