// One group of LANES threads owns a value row of the 128-wide FP32 state.
// Keys are already normalized. Match MLX's four-term sums and ascending
// butterfly so a partial commit uses exactly the state from the forward pass.
const uint tid = thread_position_in_grid.x;
const uint row = tid / LANES;
const uint head = row / 128;
constexpr uint COLS = 128 / LANES;
const uint col = (tid % LANES) * COLS;
float s[COLS];
#pragma unroll
for (uint i = 0; i < COLS; ++i)
    s[i] = before[row * 128 + col + i];
for (int t = 0; t < count; ++t) {
    const uint gate = t * 32 + head;
    const uint kk = (gate / 2) * 128 + col;
    float partial[COLS / 4];
    #pragma unroll
    for (uint i = 0; i < COLS; i += 4) {
        float dot = 0;
        #pragma unroll
        for (uint j = i; j < i + 4; ++j) {
            s[j] *= g[gate];
            dot += s[j] * float(k[kk + j]);
        }
        partial[i / 4] = dot;
    }
    #pragma unroll
    for (uint stride = 1; stride < COLS / 4; stride *= 2) {
        #pragma unroll
        for (uint i = 0; i < COLS / 4; i += 2 * stride)
            partial[i] += partial[i + stride];
    }
    float projection = partial[0];
    #pragma unroll
    for (uint j = 1; j < LANES; j *= 2)
        projection += simd_shuffle_xor(projection, j);
    float adjust = (float(v[t * 4096 + row]) - projection) * float(beta[gate]);
    #pragma unroll
    for (uint i = 0; i < COLS; ++i)
        s[i] += float(k[kk + i]) * adjust;
}
#pragma unroll
for (uint i = 0; i < COLS; ++i)
    after[row * 128 + col + i] = s[i];
