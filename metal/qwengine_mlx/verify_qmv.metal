// Reuse a Q4 weight tile across the verification rows while preserving
// the single-input affine MLX qmv scale, bias and summation order.
// A SIMD group owns two outputs, either adjacent channels or a gate/up
// pair for one channel. Each lane handles 8 or 16 inputs.
const uint lane = thread_index_in_simdgroup;
const uint channel = thread_position_in_grid.x / 32 * (GATED ? 1 : 2);
const uint n = threads_per_grid.x / (GATED ? 32 : 16);
constexpr uint E = K == 256 ? 8 : 16;
uint count = ROWS, base_channel = channel;
uint source[ROWS];
if constexpr (ROUTED) {
    const uint group = thread_position_in_grid.y * (ROWS + 2);
    count = groups[group];
    if (!count) return;
    base_channel += groups[group + 1] * n;
    #pragma unroll
    for (uint t = 0; t < ROWS; ++t)
        if (t < count) source[t] = groups[group + 2 + t];
} else {
    const uint start = TILED ? thread_position_in_grid.y * ROWS : 0;
    if constexpr (PARTIAL)
        count = min(uint(ROWS), uint(src_shape[1]) - start);
    for (uint t = 0; t < ROWS; ++t) source[t] = start + t;
}
float partial[ROWS][2] = {};

#pragma clang loop unroll(disable)
for (uint start = 0; start < K; start += 32 * E) {
    uint col = start + lane * E;
    // All sixteen possible nibbles are exact in half. Keep activations,
    // scale, bias and accumulation in float for the single-row reduction.
    half decoded[2][E];
    float scale[2], bias[2];
    #pragma unroll
    for (uint f = 0; f < 2; ++f) {
        const uint base = (base_channel + (GATED ? 0 : f)) * K + col;
        const bool up = GATED && f == 1;
        scale[f] = float((up ? us : sc)[base / 64]);
        bias[f] = float((up ? ub : bi)[base / 64]);
        #pragma unroll
        for (uint i = 0; i < E / 8; ++i) {
            ushort2 bits = as_type<ushort2>((up ? uw : w)[base / 8 + i]);
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                const ushort shift = 4 * (j % 4);
                if constexpr (PRECOMPUTE && K >= 512) {
                    // On wide blocks use constant masks and exact half
                    // scaling. Even 15 << 12 = 61440 fits, with only four
                    // significant bits. The smallest scale is 2^-12.
                    const ushort field = bits[j / 4] & ushort(15 << shift);
                    decoded[f][8 * i + j] = half(field) * half(1.0f / float(1 << shift));
                } else {
                    decoded[f][8 * i + j] = half((bits[j / 4] >> shift) & 15);
                }
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < ROWS; ++t) {
        if (t >= count) continue;
        uint row = source[t] / STRIDE;
        float x[E];
        #pragma unroll
        for (uint i = 0; i < E; ++i)
            x[i] = float(src[row * K + col + i]);
        float total = 0;
        if constexpr (PRECOMPUTE) {
            total = sums[(row * K + col) / E];
        } else {
            #pragma unroll
            for (uint i = 0; i < E; i += 4)
                total += x[i] + x[i+1] + x[i+2] + x[i+3];
        }
        #pragma unroll
        for (uint f = 0; f < 2; ++f) {
            float prod = 0;
            #pragma unroll
            for (uint i = 0; i < E; i += 4)
                prod += x[i] * decoded[f][i] + x[i+1] * decoded[f][i+1]
                        + x[i+2] * decoded[f][i+2] + x[i+3] * decoded[f][i+3];
            partial[t][f] += scale[f] * prod + bias[f] * total;
        }
    }
}
#pragma unroll
for (uint t = 0; t < ROWS; ++t) {
    if (t >= count) continue;
    T first = T(simd_sum(partial[t][0]));
    T second = T(simd_sum(partial[t][1]));
    if (!lane) {
        uint index = source[t] * n + channel;
        if constexpr (GATED) {
            // Preserve both BF16 roundings of SiLU before multiplying up.
            auto p = 1 / (1 + metal::precise::exp(metal::abs(first)));
            T weight = T(first < 0 ? p : 1 - p);
            out[index] = (first * weight) * second;
        } else {
            out[index] = first;
            out[index + 1] = second;
        }
    }
}
