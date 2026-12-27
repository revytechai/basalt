// src/backend/vulkan/vk_memory.cpp - the suballocator.
#include "vk_memory.hpp"

#include <algorithm>

namespace basalt::backend::vulkan_detail {

namespace {
uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }
}  // namespace

Suballocator::Suballocator(uint64_t alignment, uint64_t max_block_bytes, MakeBlock make, DropBlock drop)
    : alignment_(alignment), max_block_(max_block_bytes), make_(std::move(make)), drop_(std::move(drop)) {}

Suballocator::~Suballocator() {
    for (uint32_t i = 0; i < blocks_.size(); ++i) drop_(i);
}

Outcome Suballocator::allocate(uint64_t bytes, Allocation& out) {
    const uint64_t need = align_up(std::max<uint64_t>(bytes, 1), alignment_);
    if (need > max_block_)
        return {false, "a range of " + std::to_string(need) + " bytes is larger than the largest block (" +
                           std::to_string(max_block_) + " bytes)"};
    for (uint32_t b = 0; b < blocks_.size(); ++b)
        for (auto it = blocks_[b].free.begin(); it != blocks_[b].free.end(); ++it) {
            if (it->second < need) continue;
            out = {b, it->first, need};
            const uint64_t left = it->second - need, at = it->first + need;
            blocks_[b].free.erase(it);
            if (left != 0) blocks_[b].free[at] = left;
            live_ += need;
            return {};
        }
    // no free range fits: a new block of the next chunk size, or exactly the request when that is larger
    const uint64_t chunk = kBlockChunkBytes[std::min(blocks_.size(), kBlockChunkCount - 1)];
    const uint64_t size = std::min(std::max(chunk, need), max_block_);
    const uint32_t index = (uint32_t) blocks_.size();
    Outcome o = make_(index, size);
    if (!o.ok) return o;
    Block blk;
    blk.size = size;
    if (size > need) blk.free[need] = size - need;
    blocks_.push_back(std::move(blk));
    out = {index, 0, need};
    live_ += need;
    return {};
}

void Suballocator::release(const Allocation& a) {
    if (a.block >= blocks_.size() || a.bytes == 0) return;
    auto& fr = blocks_[a.block].free;
    uint64_t off = a.offset, len = a.bytes;
    auto next = fr.lower_bound(off);
    if (next != fr.begin()) {   // merge with the range before
        auto prev = std::prev(next);
        if (prev->first + prev->second == off) {
            off = prev->first;
            len += prev->second;
            fr.erase(prev);
        }
    }
    if (next != fr.end() && off + len == next->first) {   // and with the range after
        len += next->second;
        fr.erase(next);
    }
    fr[off] = len;
    live_ -= std::min(live_, a.bytes);
}

}  // namespace basalt::backend::vulkan_detail
