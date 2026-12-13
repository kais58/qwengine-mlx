// Each route gets a slot within its chosen expert. Prefix sums over
// 256 expert totals assign disjoint runs of output groups. The slot
// order is immaterial because every route writes to its original row.
threadgroup atomic_uint counts[256];
threadgroup uint offsets[256];
threadgroup uint totals[8];
uint i = thread_position_in_grid.x;
uint n = idx_shape[1] * 8;
uint capacity = 256 + (n - 256) / ROWS;
if (i < 256) atomic_store_explicit(&counts[i], 0u, memory_order_relaxed);
if (i < capacity) groups[i * (ROWS + 2)] = 0;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint expert = 0, place = 0;
if (i < n) {
    expert = idx[i];
    place = atomic_fetch_add_explicit(&counts[expert], 1u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint local = 0;
if (i < 256) {
    uint count = atomic_load_explicit(&counts[i], memory_order_relaxed);
    uint size = (count + ROWS - 1) / ROWS;
    local = simd_prefix_exclusive_sum(size);
    if (i % 32 == 31) totals[i / 32] = local + size;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (i < 256) {
    uint start = local;
    for (uint j = 0; j < i / 32; ++j) start += totals[j];
    offsets[i] = start;
}
threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
if (i < n) {
    uint group = (offsets[expert] + place / ROWS) * (ROWS + 2);
    if (place % ROWS == 0) {
        uint count = atomic_load_explicit(&counts[expert], memory_order_relaxed);
        groups[group] = min(count - place, uint(ROWS));
        groups[group + 1] = expert;
    }
    groups[group + 2 + place % ROWS] = i;
}
