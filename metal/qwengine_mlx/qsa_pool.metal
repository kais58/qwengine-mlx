// Pool four FP32 prefill heads in MLX order, apply the per-query causal
// boundary and negate once for top-512 selection. One sequence per grid.
const uint col = thread_position_in_grid.x;
const uint t = thread_position_in_grid.y;
const uint n = threads_per_grid.x;
const uint rows = threads_per_grid.y;
const uint at = t * n + col;
const int end = int(col) * 4 + 3 + pad[0];
if (end >= length - int(rows - t - 1)) {
    out[at] = INFINITY;
    return;
}
float sum = 0;
for (uint h = 0; h < 4; ++h)
    sum += max(raw[at + h * rows * n], 0.0f);
out[at] = -sum / 11.313708498984761f;
