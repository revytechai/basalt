// src/models/ergo/expert_cache.hpp - Amazon Ergo (2823): the expert cache, Ergo's own geometry over the shared
// module (src/moe/block_cache.hpp).  The bookkeeping itself (the block-level LFU with aging, the precision tiers,
// the pins) is the shared one; what stays here is Ergo's: the block unit, the fixed block size its packs are cut at,
// and the count of blocks one expert blob takes.
#pragma once

#include "moe/block_cache.hpp"

namespace basalt::models::ergo {

using basalt::moe::BlockLfu;
using basalt::moe::BlockState;
using basalt::moe::SnapshotBlock;
using basalt::moe::Tier;
using basalt::moe::TierChange;
using basalt::moe::block_key;
using basalt::moe::hotter;
using basalt::moe::kKeyBlocks;
using basalt::moe::kKeyExperts;
using basalt::moe::kKeyLayers;
using basalt::moe::kNoBlockKey;

/// The cache's block unit: 17 x 4 KiB.  In an expert blob, 16 up rows (8192 MXFP4 values each: 256 blocks of 17
/// bytes) or 32 down rows (4096 values each) are exactly one unit, so a block is one contiguous, 4 KiB-aligned read.
inline constexpr uint64_t kCacheBlockUnitBytes = 69632;

/// The cache block size: a fixed format constant, written into the pack header and identical on every machine,
/// never tuned per system.  PROVISIONAL at one unit until the slow USB drive's O_DIRECT measurements pick the
/// multiple; changing it changes the pack format.
inline constexpr uint64_t kCacheBlockBytes = kCacheBlockUnitBytes;

/// The blocks of one expert blob of blob_bytes (rounded up: a short last block still costs a whole read), at
/// Ergo's fixed block size.
inline int blocks_per_expert(uint64_t blob_bytes) {
    return basalt::moe::blocks_per_expert(blob_bytes, kCacheBlockBytes);
}

}  // namespace basalt::models::ergo
