// Each SIMD group retains its best 16 keys for the next reduction.
// BF16 logits leave 16 bits for a stable shortlist position tie break.
const uint lane = thread_index_in_simdgroup;
const uint group = thread_position_in_grid.x / 32;
const uint row = thread_position_in_grid.y;
uint keys[R] = {};
#pragma unroll
for (uint j = 0; j < R; j++) {
    uint i = group * 32 * R + lane + j * 32;
    if (i >= length) continue;
    if constexpr (FIRST) {
        uint bits = as_type<uint>(float(x[row * length + i])) >> 16;
        if (bits == 0x8000) bits = 0;
        uint ordered = bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
        keys[j] = (ordered << 16) | (0xffff - i);
    } else {
        keys[j] = uint(x[row * length + i]);
    }
}
#pragma unroll
for (uint j = 0; j < 16; j++) {
    uint best = 0;
    for (uint i = 0; i < R; i++) best = max(best, keys[i]);
    uint pick = simd_max(best);
    if (lane == 0)
        out[(row * (threads_per_grid.x / 32) + group) * 16 + j] = pick;
    for (uint i = 0; i < R; i++)
        if (keys[i] == pick) keys[i] = 0;
}
