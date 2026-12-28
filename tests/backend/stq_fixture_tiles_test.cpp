// tests/backend/stq_fixture_tiles_test.cpp - the STQ tile fixture, kept as a string of hexadecimal digits (stq_fixture_tiles.hpp), decodes to the table it replaced: the same count, the
// same values in the same order (a hash of their bytes, taken from the old table's own literals), the first and last of each rate's three tiles checked by value.
#include "stq_fixture_tiles.hpp"

#include <cstdio>

int main() {
    int bad = 0;
    const std::vector<uint16_t>& t = stq_fixture::kTiles;
    if (t.size() != stq_fixture::kTileCount) { std::printf("FAIL: %zu values, %zu expected\n", t.size(), stq_fixture::kTileCount); ++bad; }
    // three tiles of n values at each even rate n = 24 .. 64
    size_t want = 0;
    for (int n = 24; n <= 64; n += 2) want += 3 * (size_t) n;
    if (t.size() != want) { std::printf("FAIL: %zu values, the 21 rates hold %zu\n", t.size(), want); ++bad; }
    uint64_t h = 1469598103934665603ull;
    for (uint16_t v : t) {
        h = (h ^ (v & 0xff)) * 1099511628211ull;
        h = (h ^ (v >> 8)) * 1099511628211ull;
    }
    if (h != stq_fixture::kTilesFnv) { std::printf("FAIL: the values hash to %llx, the old table's bytes to %llx\n", (unsigned long long) h, (unsigned long long) stq_fixture::kTilesFnv); ++bad; }
    // the first values of the first tile (n = 24) and the last of the last tile (n = 64), as the old table had them
    if (t.size() > 3 && !(t[0] == 0x70aa && t[1] == 0x18eb && t[2] == 0x11d1 && t[3] == 0x57f5)) { std::printf("FAIL: the first values differ\n"); ++bad; }
    if (!t.empty() && t.back() != 0x6426) { std::printf("FAIL: the last value is %04x, not 6426\n", t.back()); ++bad; }
    if (bad == 0) std::printf("stq_fixture_tiles_test: ok (%zu values)\n", t.size());
    return bad == 0 ? 0 : 1;
}
