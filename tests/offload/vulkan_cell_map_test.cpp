// tests/offload/vulkan_cell_map_test.cpp - where a sequence's cells are in the pool through its page table (src/models/qwen4a3b/vulkan_cell_map.hpp), with no device: the identity table
// the model starts with, a table that places pages otherwise, a pool cut in banks of whole pages, and every byte of a stream checked against the place its page gives it.
#include "../../src/models/qwen4a3b/vulkan_cell_map.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>

using basalt::models::qwen4a3b::CellRun;
using basalt::models::qwen4a3b::locate_cells;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static bool at(const std::vector<int32_t>& pages, uint64_t per_bank, uint64_t pb, uint64_t byte, uint64_t bank, uint64_t off, uint64_t room) {
    CellRun r;
    return locate_cells(pages, per_bank, pb, byte, r) && r.bank == bank && r.at == off && r.room == room;
}

// every byte of the stream, run by run: its place is the place its page gives it
static size_t wrong_bytes(const std::vector<int32_t>& pages, uint64_t per_bank, uint64_t pb) {
    size_t wrong = 0;
    uint64_t byte = 0;
    const uint64_t total = pages.size() * pb;
    while (byte < total) {
        CellRun r;
        if (!locate_cells(pages, per_bank, pb, byte, r) || r.room == 0) return total;
        for (uint64_t k = 0; k < r.room; ++k) {
            const uint64_t page = (byte + k) / pb, inside = (byte + k) % pb;
            const uint64_t want = (uint64_t) pages[page] * pb + inside;                 // the byte in the pool as one buffer
            const uint64_t got = (per_bank == 0 ? 0 : r.bank * per_bank * pb) + r.at + k;   // the byte this run says
            wrong += want != got;
        }
        byte += r.room;
    }
    return wrong;
}

int main() {
    const uint64_t pb = 16;
    std::vector<int32_t> ident(8);
    std::iota(ident.begin(), ident.end(), 0);
    // the identity table, one pool: one run to the end
    CHECK(at(ident, 0, pb, 0, 0, 0, 128) && at(ident, 0, pb, 5, 0, 5, 123) && at(ident, 0, pb, 127, 0, 127, 1));
    // the identity table, banks of 3 pages: a run ends where its bank does
    CHECK(at(ident, 3, pb, 0, 0, 0, 48) && at(ident, 3, pb, 48, 1, 0, 48) && at(ident, 3, pb, 100, 2, 4, 28) && at(ident, 3, pb, 47, 0, 47, 1));
    // a table that places pages otherwise: logical pages 0..6 are physical 3, 2, 5, 6, 7, 0, 1
    const std::vector<int32_t> moved = {3, 2, 5, 6, 7, 0, 1};
    CHECK(at(moved, 0, pb, 0, 0, 48, 16));    // physical 3, the next is 2: a run of one page
    CHECK(at(moved, 0, pb, 16, 0, 32, 16));   // physical 2, the next is 5
    CHECK(at(moved, 0, pb, 32, 0, 80, 48));   // physical 5, 6, 7 follow one another
    CHECK(at(moved, 0, pb, 40, 0, 88, 40));
    CHECK(at(moved, 0, pb, 80, 0, 0, 32));    // physical 0 and 1
    // the same table in banks of 4 pages: physical 3 is bank 0, physical 4 starts bank 1 (a run does not cross), 5, 6, 7 are bank 1
    const std::vector<int32_t> across = {3, 4, 5, 6, 2};
    CHECK(at(across, 4, pb, 0, 0, 48, 16));   // physical 3 is the last of bank 0
    CHECK(at(across, 4, pb, 16, 1, 0, 48));   // physical 4, 5, 6: bank 1, from its start
    CHECK(at(across, 4, pb, 64, 0, 32, 16));  // physical 2
    // past the end, and a page of no bytes
    CellRun r;
    CHECK(!locate_cells(moved, 0, pb, 7 * pb, r) && !locate_cells(moved, 0, 0, 0, r));
    // every byte, for the identity, the moved table and a random permutation, with and without banks
    std::vector<int32_t> shuffled(64);
    std::iota(shuffled.begin(), shuffled.end(), 0);
    std::mt19937 rng(3);
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    for (const uint64_t per_bank : {0u, 1u, 3u, 8u, 64u}) {
        CHECK(wrong_bytes(ident, per_bank, pb) == 0);
        CHECK(wrong_bytes(moved, per_bank, pb) == 0);
        CHECK(wrong_bytes(shuffled, per_bank, 8) == 0);
    }
    std::printf(g_fail == 0 ? "vulkan_cell_map_test: ok\n" : "vulkan_cell_map_test: FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
