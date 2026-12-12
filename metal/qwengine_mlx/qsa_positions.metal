// Expand 512 selected blocks and the query's own partial block.
const uint i = thread_position_in_grid.x;
const int count = (length - pad[0]) / 4;
const int block = i < 2048 ? int(top[i / 4]) : count;
const int pos = pad[0] + block * 4 + int(i % 4);
tok[i] = clamp(pos, 0, length - 1);
valid[i] = pos >= 0 && pos < length && (i >= 2048 || block < count);
