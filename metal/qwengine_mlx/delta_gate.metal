// RMSNorm over one value head, then apply the FP32 sigmoid gate.
const uint first = thread_position_in_grid.x * 4;
const uint idx = first + thread_position_in_grid.y * 4096;
float sum = 0;
float value[4];
for (uint c = 0; c < 4; ++c) {
    value[c] = float(x[idx + c]);
    sum += value[c] * value[c];
}
float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-6f);
for (uint c = 0; c < 4; ++c) {
    float g = float(z[idx + c]);
    float p = 1.0f / (1.0f + metal::precise::exp(abs(g)));
    T norm = w[(first + c) % 128] * T(value[c] * inv);
    out[idx + c] = T(float(norm) * (g < 0 ? p : 1 - p));
}
