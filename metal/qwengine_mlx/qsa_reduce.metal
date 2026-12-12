// Each group of 32 lanes owns V adjacent output dimensions.
const uint lane = thread_index_in_simdgroup;
const uint col = (thread_position_in_grid.x / 32) * V;
const uint row = thread_position_in_grid.y * threads_per_grid.z + thread_position_in_grid.z;
const uint slot = row * SPLITS + lane;
float peak = -FLT_MAX;
for (uint x = 0; x < SPLITS; x += 32)
    peak = max(peak, weights[2 * (slot + x)]);
peak = simd_max(peak);
float mass = 0;
float sum[V] = {};
for (uint x = 0; x < SPLITS; x += 32) {
    float adjust = fast::exp(weights[2 * (slot + x)] - peak);
    mass += weights[2 * (slot + x) + 1] * adjust;
    for (uint j = 0; j < V; j++)
        sum[j] += float(parts[(slot + x) * 256 + col + j]) * adjust;
}
mass = simd_sum(mass);
for (uint j = 0; j < V; j++) {
    float value = simd_sum(sum[j]);
    if (lane == 0) out[row * 256 + col + j] = T(mass ? value / mass : value);
}
