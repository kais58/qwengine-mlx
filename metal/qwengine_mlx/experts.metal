// One thread combines the eight routed expert values for one channel.
// Materialized MLX multiplication rounds before the sum. Contracting this
// loop to FMAs can flip a BF16 rounding boundary and change later routes.
#pragma clang fp contract(off)
uint col = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
float value = 0;
for (uint i = 0; i < 8; ++i) {
    uint j = row * 8 + i;
    value += float(routed[j * 2048 + col]) * weights[j];
}
T x = gate[row];
auto p = 1 / (1 + metal::precise::exp(metal::abs(x)));
T g = T(x < 0 ? p : 1 - p);
uint idx = row * 2048 + col;
out[idx] = T(value) + g * shared[idx];
