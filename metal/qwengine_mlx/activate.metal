// The final four down-projection channels set residual injection weights.
// Keep the evaluation and BF16 rounding order used by MLX sigmoid and SiLU.
uint col = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
T x = T(float(down[row * 260 + col]) * 0.25f);
auto p = 1 / (1 + metal::precise::exp(metal::abs(x)));
T g = T(x < 0 ? p : 1 - p);
if (col < 256)
    low[row * 256 + col] = x * g;
else
    inject[row * 4 + col - 256] = T(2 * float(g));
