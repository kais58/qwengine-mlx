// One SIMD group owns one 128-channel head. Each lane filters four
// adjacent channels, preserving the convolution and SiLU BF16 boundaries.
const uint first = thread_position_in_grid.x * 4;
// Each sequence has its own three history rows immediately before
// the current inputs. Only the output arrays omit those rows.
const uint batch = thread_position_in_grid.z;
const uint row = batch * threads_per_grid.y + thread_position_in_grid.y;
const uint idx = first + (row + 3 * batch) * 8192;
T values[4];
float sum = 0;
for (uint c = 0; c < 4; ++c) {
    float acc = 0;
    for (uint i = 0; i < 4; ++i)
        acc += float(seq[idx + c + 8192 * i]) * float(weights[(first + c) * 4 + i]);
    T x = T(acc);
    auto p = 1 / (1 + metal::precise::exp(metal::abs(x)));
    T a = x * T(x < 0 ? p : 1 - p);
    values[c] = a;
    sum += float(a) * float(a);
}
if (first >= 4096) {
    for (uint c = 0; c < 4; ++c)
        v[row * 4096 + first - 4096 + c] = values[c];
} else {
    // Reproduce normalize_qk's RMS epsilon, head scale and rounding.
    float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + (1e-6f / 128.0f));
    for (uint c = 0; c < 4; ++c) {
        T a = T(float(values[c]) * inv);
        if (first < 2048)
            q[row * 2048 + first + c] = a * T(1.0f / 128.0f);
        else
            k[row * 2048 + first - 2048 + c] = a * T(0.08838834764831844f);
    }
}
