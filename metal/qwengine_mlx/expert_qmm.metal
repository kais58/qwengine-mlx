// One SIMD group multiplies two sets of 8 channels by 8 or 16 rows
// routed to the same expert. Use W @ X.T to read two Q4 weights from
// one byte per lane. Keep the affine BF16 rounding before each matrix
// multiply, as in MLX's sorted gather_qmm. Accumulate in FP32.
uint block = thread_position_in_grid.y;
uint start = tiles[3 * block];
uint expert = tiles[3 * block + 1];
uint count = tiles[3 * block + 2];
if (count == 0) return;

// All lanes of a SIMD group see the same tile. Specialize once outside
// the K loop so a short last tile only loads and multiplies its first
// eight rows. Capture values directly, including the device pointers.
const uint lane = thread_index_in_simdgroup;
const uint simd = thread_position_in_grid.x / 32;
auto compute = [=](auto shape) {
    constexpr uint R = decltype(shape)::value;
    using Mat = simdgroup_matrix<float, 8, 8>;
    Mat acc[2][R];
    #pragma unroll
    for (uint f = 0; f < 2; ++f) {
        #pragma unroll
        for (uint i = 0; i < R; ++i)
            acc[f][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Row and starting column owned by this lane in an 8x8 fragment.
    uint r = (lane & 16) / 4 + ((lane >> 1) & 3);
    uint c = (lane & 8) / 2 + (lane & 1) * 2;
    uint channel = simd * (GATED ? 8 : 16) + r;
    uint first = expert * N + channel;
    uint rows[R][2];
    #pragma unroll
    for (uint i = 0; i < R; ++i) {
        #pragma unroll
        for (uint p = 0; p < 2; ++p) {
            uint pos = start + min(8 * i + c + p, count - 1);
            rows[i][p] = GATED ? order[pos] / 8 : pos;
        }
    }

    #pragma clang loop unroll(disable)
    for (uint base = 0; base < K; base += 64) {
        float scale[2], bias[2];
        #pragma unroll
        for (uint f = 0; f < 2; ++f) {
            uint at = (first + (GATED ? 0 : f * 8)) * (K / 64) + base / 64;
            bool up = GATED && f == 1;
            scale[f] = float((up ? us : sc)[at]);
            bias[f] = float((up ? ub : bi)[at]);
        }
        #pragma unroll
        for (uint j = 0; j < 64; j += 8) {
            Mat h[R];
            #pragma unroll
            for (uint i = 0; i < R; ++i) {
                h[i].thread_elements()[0] = float(src[rows[i][0] * K + base + j + r]);
                h[i].thread_elements()[1] = float(src[rows[i][1] * K + base + j + r]);
            }
            #pragma unroll
            for (uint f = 0; f < 2; ++f) {
                uint at = (first + (GATED ? 0 : f * 8)) * (K / 2) + (base + j + c) / 2;
                device const uchar* bytes = (device const uchar*)(GATED && f == 1 ? uw : w);
                uchar b = bytes[at];
                Mat q;
                q.thread_elements()[0] = float(T(float(b & 15) * scale[f] + bias[f]));
                q.thread_elements()[1] = float(T(float(b >> 4) * scale[f] + bias[f]));
                #pragma unroll
                for (uint i = 0; i < R; ++i)
                    simdgroup_multiply_accumulate(acc[f][i], q, h[i], acc[f][i]);
            }
        }
    }

    #pragma unroll
    for (uint i = 0; i < R; ++i) {
        #pragma unroll
        for (uint p = 0; p < 2; ++p) {
            if (8 * i + c + p >= count) continue;
            uint pos = start + 8 * i + c + p;
            T a = T(acc[0][i].thread_elements()[p]);
            T b = T(acc[1][i].thread_elements()[p]);
            if constexpr (GATED) {
                auto z = 1 / (1 + metal::precise::exp(metal::abs(a)));
                T weight = T(a < 0 ? z : 1 - z);
                out[pos * N + channel] = (a * weight) * b;
            } else {
                // Down writes to the original token and route, skipping a
                // separate inverse sort and a full scatter of 2048-wide rows.
                uint at = order[pos] * N + channel;
                out[at] = a;
                out[at + 8] = b;
            }
        }
    }
};
if (count <= 8)
    compute(metal::integral_constant<uint, 1>{});
else
    compute(metal::integral_constant<uint, 2>{});
