// A SIMD group owns 256 FP32 router logits. Keep the eight per-lane
// candidates in registers. Resolve ties in increasing expert index order.
uint t = thread_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
float values[8];
for (uint i = 0; i < 8; ++i)
    values[i] = logits[t * 256 + lane + 32 * i];

uint live = 255;
for (uint j = 0; j < 8; ++j) {
    float best = -INFINITY;
    uint id = 256;
    for (uint i = 0; i < 8; ++i) {
        if ((live & (1u << i)) && (id == 256 || values[i] > best)) {
            best = values[i];
            id = i * 32 + lane;
        }
    }
    float winner = simd_max(best);
    uint expert = simd_min(best == winner ? id : 256u);
    if (id == expert)
        live &= ~(1u << (id / 32));
    if (lane == 0) {
        indices[t * 8 + j] = min(expert, 255u);
        top[t * 8 + j] = winner;
    }
}
