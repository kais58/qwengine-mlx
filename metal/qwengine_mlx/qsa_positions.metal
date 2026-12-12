// Expand 512 selected blocks and the query's own partial block.
const uint i = thread_position_in_grid.x;
const uint seq = thread_position_in_grid.y;
const uint slot = seq * 2052 + i;
const int count = (length - pad[seq]) / 4;
const int block = i < 2048 ? int(top[seq * 512 + i / 4]) : count;
const int pos = pad[seq] + block * 4 + int(i % 4);
tok[slot] = clamp(pos, 0, length - 1);
valid[slot] = pos >= 0 && pos < length && (i >= 2048 || block < count);
