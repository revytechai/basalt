// src/backend/vulkan/vk_memory.hpp - the suballocator: a few large device memory blocks, buffers cut from them.
//
// A driver allows only so many allocations (maxMemoryAllocationCount is 4096 on real drivers), so one allocation per
// buffer is never made: each memory type has one pool, which asks for a block of a named chunk size when no free range
// fits, and hands out aligned ranges of the blocks. The pool knows nothing of Vulkan; the device makes and drops the
// blocks through two callbacks, so the logic runs under a counting stub as well as on a driver.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <vector>

namespace basalt::backend::vulkan_detail {

inline constexpr uint64_t kMiB = 1ull << 20;
/// The size of the n-th block of a pool (the last size repeats): small first, so a tiny program holds little, then larger.
inline constexpr uint64_t kBlockChunkBytes[] = {16 * kMiB, 64 * kMiB, 256 * kMiB};
inline constexpr size_t kBlockChunkCount = sizeof kBlockChunkBytes / sizeof kBlockChunkBytes[0];

/// A range of one block of a pool.
struct Allocation {
    uint32_t block = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;     ///< the range's size, a multiple of the pool's alignment
};

class Suballocator {
public:
    /// Makes the backing block number `index` of `bytes`; the reason names the API's text when it fails.
    using MakeBlock = std::function<Outcome(uint32_t index, uint64_t bytes)>;
    using DropBlock = std::function<void(uint32_t index)>;

    /// `alignment` is a power of two; no block is made larger than `max_block_bytes`.
    Suballocator(uint64_t alignment, uint64_t max_block_bytes, MakeBlock make, DropBlock drop);
    ~Suballocator();
    Suballocator(const Suballocator&) = delete;
    Suballocator& operator=(const Suballocator&) = delete;

    Outcome allocate(uint64_t bytes, Allocation& out);
    void release(const Allocation& a);

    size_t block_count() const { return blocks_.size(); }
    uint64_t live_bytes() const { return live_; }
    uint64_t alignment() const { return alignment_; }

private:
    struct Block {
        uint64_t size = 0;
        std::map<uint64_t, uint64_t> free;   ///< offset -> size of each free range, coalesced
    };
    uint64_t alignment_, max_block_;
    MakeBlock make_;
    DropBlock drop_;
    std::vector<Block> blocks_;
    uint64_t live_ = 0;
};

}  // namespace basalt::backend::vulkan_detail
