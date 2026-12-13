// The affine Q4 offset multiplies the same activation sum in every
// output channel. Match the single-vector kernel's groups of four.
const uint i = thread_position_in_grid.x;
const uint start = i * E;
float total = 0;
#pragma unroll
for (uint j = 0; j < E; j += 4) {
    const uint p = start + j;
    total += float(src[p]) + float(src[p + 1])
             + float(src[p + 2]) + float(src[p + 3]);
}
sums[i] = total;
