// Group up to four uses of one expert. The first route in a group owns
// the work, so every output has one writer and no atomic is needed.
// A route index encodes (token * 8 + expert rank).
const uint i = thread_position_in_grid.x;
const uint expert = idx[i];
uint earlier = 0;
for (uint j = 0; j < i; ++j)
    earlier += (idx[j] == expert);

const uint group = i * (ROWS + 2);
if (earlier % ROWS) {
    groups[group] = 0;
    return;
}
uint n = 0;
for (uint j = i; j < threads_per_grid.x && n < ROWS; ++j) {
    if (idx[j] == expert) {
        groups[group + 2 + n] = j;
        ++n;
    }
}
groups[group] = n;
groups[group + 1] = expert;
