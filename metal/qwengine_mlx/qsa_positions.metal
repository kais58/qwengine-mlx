// Expand 512 selected blocks and the query's own partial block.
const uint i = thread_position_in_grid.x;
const uint seq = thread_position_in_grid.y;
const uint t = thread_position_in_grid.z;
const uint row = seq * threads_per_grid.z + t;
const uint slot = row * 2052 + i;
const int visible = length - int(threads_per_grid.z - t - 1);
const int count = max(visible - pad[seq], 0) / 4;
const int block = i < 2048 ? int(top[row * 512 + i / 4]) : count;
const int pos = pad[seq] + block * 4 + int(i % 4);
tok[slot] = clamp(pos, 0, length - 1);
valid[slot] = pos >= 0 && pos < visible && (i >= 2048 || block < count);
