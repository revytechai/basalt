// src/models/qwen4a3b/vulkan_cell_map.hpp - where the bytes of a sequence's cells are in the pool, through the sequence's page table. No device: tested on its own
// (tests/offload/vulkan_cell_map_test.cpp).
//
// A part of an attention layer (the K values, the V values, their scales) is a stream of bytes in the sequence's own order, page after page. Logical page p of the sequence is
// physical page pages[p] of the layer's pool, and the pool is one buffer or banks of `pages_per_bank` whole pages. A run is the longest stretch of bytes that is in one place.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::models::qwen4a3b {

struct CellRun {
    uint64_t bank = 0;   ///< which bank (0 when the pool is one buffer)
    uint64_t at = 0;     ///< the byte offset in that bank
    uint64_t room = 0;   ///< the bytes that follow there: the rest of the page, and the pages after it that follow it in the pool and in the bank
};

/// The run that holds byte `at` of the stream: false when `at` is past the last page. `pages_per_bank` 0: the pool is not banked.
inline bool locate_cells(const std::vector<int32_t>& pages, uint64_t pages_per_bank, uint64_t page_bytes, uint64_t at, CellRun& out) {
    if (page_bytes == 0) return false;
    const uint64_t page = at / page_bytes, inside = at % page_bytes;
    if (page >= pages.size()) return false;
    const uint64_t phys = (uint64_t) pages[page];
    uint64_t run = 1;
    while (page + run < pages.size() && (uint64_t) pages[page + run] == (uint64_t) pages[page + run - 1] + 1 && (pages_per_bank == 0 || (uint64_t) pages[page + run] % pages_per_bank != 0)) ++run;
    out.bank = pages_per_bank == 0 ? 0 : phys / pages_per_bank;
    out.at = (pages_per_bank == 0 ? phys : phys % pages_per_bank) * page_bytes + inside;
    out.room = run * page_bytes - inside;
    return true;
}

}  // namespace basalt::models::qwen4a3b
