// A block key is at the last of its four positions in the indexer
// cache. Score it in place for all heads of the current query, without
// gathering the entire history or expanding that history to float.
const uint block = thread_position_in_grid.x;
const int end = int(block) * 4 + 3 + pad[0];
if (end < 0 || end >= length) {
    out[block] = INFINITY;
    return;
}
float scores[4] = {};
const device T* values = data + end * 128;
// Retain the FP32 product accumulation order of the pinned MLX matmul.
#pragma unroll
for (uint i = 0; i < 128; ++i) {
    float v = float(values[i]);
    for (uint h = 0; h < 4; ++h)
        scores[h] = fma(v, q[h * 128 + i], scores[h]);
}
float sum = 0;
for (uint h = 0; h < 4; ++h)
    sum += max(scores[h], 0.0f);
// Negative for argpartition. Preserve ties after division by sqrt(128).
out[block] = -sum / 11.313708498984761f;
