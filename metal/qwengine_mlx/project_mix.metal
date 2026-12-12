// Four-stream affine Q4 projection (K=256) + gating + stream reduction.
// The two paths preserve the different reduction orders of MLX qmv and
// qmv_wide. Both round the projected logit, gate and product to T exactly
// where the separate operators would materialize them.
const uint lane = thread_index_in_simdgroup;
if constexpr (ROWS == 1) {
    // One SIMD group owns a feature, with eight inputs per lane.
    const uint col = thread_position_in_grid.x / 32;
    float x[8];
    for (uint i = 0; i < 8; i++)
        x[i] = float(inputs[8 * lane + i]);
    float sum = (x[0] + x[1] + x[2] + x[3]) + (x[4] + x[5] + x[6] + x[7]);
    float mixed = 0;
    for (uint j = 0; j < 4; j++) {
        uint row = j * 2048 + col;
        uint pack = weights[row * 32 + lane];
        uint idx = row * 4 + lane / 8;
        float a[8];
        for (uint i = 0; i < 8; i++)
            a[i] = x[i] * float((pack >> (4 * i)) & 15);
        float dot = (a[0] + a[1] + a[2] + a[3]) + (a[4] + a[5] + a[6] + a[7]);
        float proj = float(T(simd_sum(dot * float(scales[idx]) + sum * float(biases[idx]))));
        float e = exp(-abs(proj));
        T gate = T((proj >= 0 ? 1.0f : e) / (1.0f + e));
        mixed += float(T(float(gate) * float(norm[row])));
    }
    if (lane == 0)
        out[col] = T(mixed * 0.25f);
} else {
    // Two features per SIMD group. Each lane dequantizes one 64-value
    // group once and reuses it across all rows of this verification pass.
    const uint col = thread_position_in_grid.x / 16;
    const uint stream = (lane / 4) & 3;
    const uint group = lane % 4;
    const uint idx = stream * 2048 + col;
    const uint w = idx * 4 + group;
    const float scale = float(scales[w]);
    const float bias = float(biases[w]);
    float partial[ROWS] = {0};
    #pragma unroll
    for (uint c = 0; c < 8; c++) {
        uint bits = weights[w * 8 + c];
        float coeff[8];
        for (uint i = 0; i < 8; i++)
            coeff[i] = float((bits >> (4 * i)) & 15) * scale + bias;
        for (uint t = 0; t < ROWS; t++) {
            float dot = 0;
            for (uint i = 0; i < 8; i++)
                dot += float(inputs[t * 256 + group * 64 + c * 8 + i]) * coeff[i];
            partial[t] += dot;
        }
    }
    for (uint t = 0; t < ROWS; t++) {
        float value = partial[t];
        value += simd_shuffle_down(value, 2);
        value += simd_shuffle_down(value, 1);
        float proj = float(T(value));
        float e = exp(-abs(proj));
        T gate = T((proj >= 0 ? 1.0f : e) / (1.0f + e));
        float v = float(T(float(gate) * float(norm[t * 8192 + idx])));
        float v1 = simd_shuffle_down(v, 4);
        float v2 = simd_shuffle_down(v, 8);
        float v3 = simd_shuffle_down(v, 12);
        if ((lane & 15) == 0)
            out[t * 2048 + col] = T((v + v1 + v2 + v3) * 0.25f);
    }
}
