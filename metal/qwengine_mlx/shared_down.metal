// Multiply 16 shared expert rows by 8 output channels, then reduce
// the routed experts in-place in registers (upstream 4ead38a).
const uint rows = uint(src_shape[1]);
using Mat = simdgroup_matrix<float, 8, 8>;
const uint lane = thread_index_in_simdgroup;
const uint r = (lane & 16) / 4 + ((lane >> 1) & 3);
const uint c = (lane & 8) / 2 + (lane & 1) * 2;
const uint first = thread_position_in_grid.x / 32 * 8 + c;
const uint row = thread_position_in_grid.y * 16 + r;
Mat acc[2];
for (uint i = 0; i < 2; ++i)
    acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(disable)
for (uint k = 0; k < 512; k += 64) {
    float scale[2], bias[2];
    #pragma unroll
    for (uint p = 0; p < 2; ++p) {
        const uint pos = (first + p) * 8 + k / 64;
        scale[p] = float(sc[pos]);
        bias[p] = float(bi[pos]);
    }
    #pragma unroll
    for (uint j = 0; j < 64; j += 8) {
        Mat q;
        #pragma unroll
        for (uint p = 0; p < 2; ++p) {
            const uint pos = (first + p) * 64 + (k + j) / 8;
            uint u = (w[pos] >> (r * 4)) & 15;
            q.thread_elements()[p] = float(T(float(u) * scale[p] + bias[p]));
        }
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            const uint pos = min(row + i * 8, rows - 1) * 512 + k + j + c;
            Mat x;
            x.thread_elements()[0] = float(src[pos]);
            x.thread_elements()[1] = float(src[pos + 1]);
            simdgroup_multiply_accumulate(acc[i], x, q, acc[i]);
        }
    }
}
#pragma unroll
for (uint i = 0; i < 2; ++i) {
    // Round each FP32 product before addition, just like experts.metal.
    #pragma clang fp contract(off)
    uint pos = row + 8 * i;
    if (pos >= rows) return;
    T x = gate[pos];
    auto z = 1 / (1 + metal::precise::exp(metal::abs(x)));
    T g = T(x < 0 ? z : 1 - z);
    float2 total = float2(0);
    #pragma unroll
    for (uint e = 0; e < 8; ++e) {
        const uint a = pos * 8 + e;
        uint idx = a * 2048 + first;
        total += float2(float(routed[idx]), float(routed[idx + 1])) * weights[a];
    }
    #pragma unroll
    for (uint p = 0; p < 2; ++p) {
        T shared = T(acc[i].thread_elements()[p]);
        out[pos * 2048 + first + p] = T(total[p]) + g * shared;
    }
}
