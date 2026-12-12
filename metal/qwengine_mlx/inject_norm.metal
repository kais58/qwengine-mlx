// One 512-thread group injects a single 2048-channel residual stream
// and computes its RMS. Keep both the raw stream and the weighted norm.
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint first = thread_position_in_grid.x * 4;
const uint row = thread_position_in_grid.y;
const uint base = row * 8192 + first;
const T g = gate[row * 4 + first / 2048];
float acc = 0;
T values[4];
for (uint j = 0; j < 4; ++j) {
    T v;
    {
        #pragma clang fp contract(off)
        v = h[base + j] + T(x[row * 2048 + first % 2048 + j] * g);
    }
    out[base + j] = v;
    values[j] = v;
    acc += float(v) * float(v);
}
threadgroup float sums[16];
float total = simd_sum(acc);
if (lane == 0)
    sums[group] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);
float v = (lane < 16) ? sums[lane] : 0;
float inv = metal::precise::rsqrt(simd_sum(v) / 2048.0f + 1e-6f);
for (uint c = 0; c < 4; ++c)
    norm[base + c] = w[first + c] * T(float(values[c]) * inv);
