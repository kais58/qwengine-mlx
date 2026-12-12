// Reuse a Q4 weight tile across the verification rows while preserving
// the single-input affine MLX qmv scale, bias and summation order.
// A SIMD group owns two output channels and 8 or 16 inputs per lane.
const uint lane = thread_index_in_simdgroup;
const uint channel = thread_position_in_grid.x / 32 * 2;
constexpr uint E = K == 256 ? 8 : 16;
float partial[ROWS][2] = {};

#pragma clang loop unroll(disable)
for (uint start = 0; start < K; start += 32 * E) {
    uint col = start + lane * E;
    float decoded[2][E];
    float scale[2], bias[2];
    #pragma unroll
    for (uint f = 0; f < 2; ++f) {
        uint base = (channel + f) * K + col;
        scale[f] = float(sc[base / 64]);
        bias[f] = float(bi[base / 64]);
        #pragma unroll
        for (uint i = 0; i < E / 8; ++i) {
            uint bits = w[base / 8 + i];
            #pragma unroll
            for (uint j = 0; j < 8; ++j)
                decoded[f][8 * i + j] = float((bits >> (4 * j)) & 15);
        }
    }
    #pragma unroll
    for (uint t = 0; t < ROWS; ++t) {
        float x[E];
        #pragma unroll
        for (uint i = 0; i < E; ++i)
            x[i] = float(src[t * K + col + i]);
        float total = 0;
        #pragma unroll
        for (uint i = 0; i < E; i += 4)
            total += x[i] + x[i+1] + x[i+2] + x[i+3];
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
    #pragma unroll
    for (uint f = 0; f < 2; ++f) {
        float v = simd_sum(partial[t][f]);
        if (!lane)
            out[t * (threads_per_grid.x / 16) + channel + f] = T(v);
    }
}
