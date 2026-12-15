// src/models/ergo/cache_snapshot.hpp - Amazon Ergo (2823): warm restart, Ergo's snapshot format over the shared
// module (src/moe/cache_snapshot.hpp).  The encoding, the refusals and the reload order are the shared ones; what
// stays here is Ergo's: the magic and version its snapshot files carry, and the block size they are matched against.
#pragma once

#include "moe/cache_snapshot.hpp"

#include "models/ergo/expert_cache.hpp"

namespace basalt::models::ergo {

using basalt::moe::CacheSnapshot;
using basalt::moe::SnapshotFormat;
using basalt::moe::SnapshotMatch;
using basalt::moe::kMaxSnapshotBytes;
using basalt::moe::preload_order;

/// The snapshot file's version: 2 is records carry no pin byte (pins come from code); 3 carries the 32-byte
/// source-pack identity (src/moe/pack_identity.hpp) instead of a 64-bit pack id, so an ERGOSNP2 file is refused.
inline constexpr uint32_t kSnapshotVersion = 3;

/// The snapshot file's format: Ergo's magic and the version above.
inline constexpr SnapshotFormat kSnapshotFormat{{'E', 'R', 'G', 'O', 'S', 'N', 'P', '3'}, kSnapshotVersion};

/// Ergo's one rule for a block size of 0 (a snapshot or a match built by hand leaves it unset): it is Ergo's own.
inline uint64_t ergo_block_bytes(uint64_t block_bytes) { return block_bytes ? block_bytes : kCacheBlockBytes; }

/// snap with an unset block size filled in as Ergo's own.
inline CacheSnapshot ergo_sized(const CacheSnapshot& snap) {
    CacheSnapshot s = snap;
    s.block_bytes = ergo_block_bytes(s.block_bytes);
    return s;
}

namespace detail {

using basalt::moe::detail::fnv1a64;
using basalt::moe::detail::kSnapBlockBytes;
using basalt::moe::detail::kSnapCountAt;
using basalt::moe::detail::kSnapHeaderBytes;
using basalt::moe::detail::kSnapLastAt;
using basalt::moe::detail::kSnapNAt;
using basalt::moe::detail::kSnapSumBytes;
using basalt::moe::detail::kSnapTierAt;
using basalt::moe::detail::kSnapVersionAt;

/// The snapshot's bytes, in Ergo's format.
inline std::vector<uint8_t> encode(const CacheSnapshot& snap) {
    return basalt::moe::detail::encode(ergo_sized(snap), kSnapshotFormat);
}

}  // namespace detail

/// The snapshot of cache taken on the pack with source identity identity with Ergo's fixed block size (or another one): what a clean shutdown
/// writes.  The clock and the decay setting come from the cache itself, so they cannot disagree.
inline CacheSnapshot take_snapshot(const BlockLfu& cache, const basalt::moe::PackIdentity& identity,
                                   uint64_t block_bytes = kCacheBlockBytes) {
    return basalt::moe::take_snapshot(cache, identity, block_bytes);
}

/// Writes snap (a block size of 0 meaning Ergo's own) to path through a uniquely named temp file beside it, synced and renamed into place; false with err,
/// the temp file removed and the old snapshot left in place, when the write, sync or rename fails.
inline bool write_cache_snapshot(const std::string& path, const CacheSnapshot& snap, std::string& err) {
    return basalt::moe::write_cache_snapshot(path, ergo_sized(snap), kSnapshotFormat, err);
}

/// Reads the snapshot at path for want (this pack, this decay setting and this block size: a block size of 0 means
/// Ergo's own); false with err naming the reason, snap untouched, so the caller starts cold.
inline bool read_cache_snapshot(const std::string& path, SnapshotMatch want, CacheSnapshot& snap, std::string& err) {
    want.block_bytes = ergo_block_bytes(want.block_bytes);
    return basalt::moe::read_cache_snapshot(path, want, kSnapshotFormat, snap, err);
}

/// The warm-restart entry point a startup calls after pinning its core blocks: reads the snapshot at path taken on
/// the pack with source identity identity under this cache's decay setting and block_bytes (0 is Ergo's own), imports it into cache and sets reload to the blocks
/// to load, hottest first.  False with err when there is no usable snapshot: cache untouched (it starts cold) and
/// reload empty.
inline bool restore_cache_snapshot(const std::string& path, const basalt::moe::PackIdentity& identity, BlockLfu& cache,
                                   std::vector<uint64_t>& reload, std::string& err,
                                   uint64_t block_bytes = kCacheBlockBytes) {
    return basalt::moe::restore_cache_snapshot(path, identity, cache, reload, kSnapshotFormat,
                                               ergo_block_bytes(block_bytes), err);
}

}  // namespace basalt::models::ergo
