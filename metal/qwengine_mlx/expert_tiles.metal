// Assign sorted routes [start, end) to one expert per thread. Give it
// slots [expert + start/B, expert + end/B + 1). Adjacent ranges abut,
// and the extra slot always covers the last partial tile. Write a zero
// length to every unused slot, including those belonging to empty experts.
uint expert = thread_position_in_grid.x;
uint n = idx_shape[0];
uint low = 0, high = n;
while (low < high) {
    uint mid = (low + high) / 2;
    if (idx[mid] < expert) low = mid + 1;
    else high = mid;
}
uint start = low;
high = n;
while (low < high) {
    uint mid = (low + high) / 2;
    if (idx[mid] <= expert) low = mid + 1;
    else high = mid;
}
for (uint slot = expert + start / B; slot <= expert + low / B; ++slot) {
    uint count = min(low - start, uint(B));
    tiles[3 * slot] = start;
    tiles[3 * slot + 1] = expert;
    tiles[3 * slot + 2] = count;
    start += count;
}
