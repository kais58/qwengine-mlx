// Qwen4 sparse attention using the M4 Max MLX SDPA vector reduction order.
// Keep the 128 key partitions fixed across draft widths (upstream e2e0227).
// Read directly from the KV buffers and round partial numerators to BF16.
const uint lane = thread_index_in_simdgroup;
const uint col = lane * 8;
const uint head = thread_position_in_grid.x / 32;
const uint split = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint root = head * threads_per_grid.z + t;
const uint selection = ((head / 16) * threads_per_grid.z + t) * 2052;
const uint offset = root * SPLITS + split;
const uint base = (head / 8) * length * 256 + col;

float query[8], value[8] = {};
for (uint j = 0; j < 8; j++)
    query[j] = float(q[root * 256 + col + j]) * 0.0625f;
float peak = -FLT_MAX;
float mass = 0;
for (uint s = split; s < 2052; s += SPLITS) {
    uint at = selection + s;
    if (!valid[at]) continue;
    uint p = base + uint(idx[at]) * 256;
    float product = 0;
    for (uint j = 0; j < 8; j++)
        product += query[j] * float(k[p + j]);
    float score = simd_sum(product);
    float pivot = max(score, peak);
    float share = fast::exp(peak - pivot);
    float weight = fast::exp(score - pivot);
    mass = mass * share + weight;
    for (uint j = 0; j < 8; j++)
        value[j] = value[j] * share + weight * float(v[p + j]);
    peak = pivot;
}
if (lane == 0) {
    weights[2 * offset] = peak;
    weights[2 * offset + 1] = mass;
}
for (uint j = 0; j < 8; j++)
    parts[offset * 256 + col + j] = T(value[j]);
