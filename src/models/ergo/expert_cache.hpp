// src/models/ergo/expert_cache.hpp - Amazon Ergo (2823): the bookkeeping of the expert residency cache.  Expert
// weights are tracked and placed in fixed-size blocks (MXFP4-aligned row blocks of each expert's [up | down] blob),
// not whole experts.  Each block keeps a use count fed by routing (weighted by the routing weight and, when given,
// by how much each block's rows contributed); counts are halved every decay_every steps so a block that was hot once
// and went quiet ages out.  rebalance() ranks the blocks by count and places the top full_slots at full MXFP4, the
// next low_slots as low-precision (2-bit) copies and the rest on disk (the mapped pack file); pinned blocks always
// stay at full precision outside the slots.  This is placement only: it moves no bytes.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace basalt::models::ergo {

/// The cache's block unit: 17 x 4 KiB.  In an expert blob, 16 up rows (8192 MXFP4 values each: 256 blocks of 17
/// bytes) or 32 down rows (4096 values each) are exactly one unit, so a block is one contiguous, 4 KiB-aligned read.
inline constexpr uint64_t kCacheBlockUnitBytes = 69632;

/// The cache block size: a fixed format constant, written into the pack header and identical on every machine,
/// never tuned per system.  PROVISIONAL at one unit until the slow USB drive's O_DIRECT measurements pick the
/// multiple; changing it changes the pack format.
inline constexpr uint64_t kCacheBlockBytes = kCacheBlockUnitBytes;

/// Where a block's weights live.
enum class Tier : uint8_t { Disk = 0, Low = 1, Full = 2 };

/// The key fields' widths, the one source for both the limits and the shifts.  They add to 63, so no valid key has
/// the top bit set and kNoBlockKey can never be a real block's key.
inline constexpr int kBlockBits = 20, kExpertBits = 20, kLayerBits = 23;
static_assert(kLayerBits + kExpertBits + kBlockBits <= 63, "the top bit is kept free for kNoBlockKey");
inline constexpr int kKeyLayers = 1 << kLayerBits, kKeyExperts = 1 << kExpertBits, kKeyBlocks = 1 << kBlockBits;

/// What block_key returns for a field out of range; the cache ignores it (no hit, no pin), so two blocks never share
/// an entry.
inline constexpr uint64_t kNoBlockKey = ~uint64_t{0};

/// A block's key: layer, expert and the block's index inside that expert's blob; kNoBlockKey when any is negative or
/// too wide for its field.
inline uint64_t block_key(int layer, int expert, int block) {
    if (layer < 0 || layer >= kKeyLayers || expert < 0 || expert >= kKeyExperts || block < 0 || block >= kKeyBlocks)
        return kNoBlockKey;
    return ((uint64_t) layer << (kExpertBits + kBlockBits)) | ((uint64_t) expert << kBlockBits) | (uint64_t) block;
}

/// The blocks of one expert blob of blob_bytes (rounded up: a short last block still costs a whole read).
inline int blocks_per_expert(uint64_t blob_bytes) {
    return (int) ((blob_bytes + kCacheBlockBytes - 1) / kCacheBlockBytes);
}

/// A tier change rebalance() decided for one block.
struct TierChange {
    uint64_t key = 0;
    Tier from = Tier::Disk, to = Tier::Disk;
};

/// A block's persisted state (a warm-restart snapshot's record): its key, aged count, last use (the cache clock) and
/// tier as of the last rebalance; no pin, since pins come from code, never a file.
struct SnapshotBlock {
    uint64_t key = 0;
    double count = 0.0;
    uint64_t last = 0;
    Tier tier = Tier::Disk;
};

/// One tracked block as the cache holds it: the persisted state plus its pin (slices to a SnapshotBlock).
struct BlockState : SnapshotBlock {
    bool pinned = false;
};

/// The one "hotter" ranking, shared by the restore clamp and the reload order: the higher count, then the more
/// recent use, then the lower key (a total order, so ties never depend on table order).
inline bool hotter(const SnapshotBlock& a, const SnapshotBlock& b) {
    if (a.count != b.count) return a.count > b.count;
    if (a.last != b.last) return a.last > b.last;
    return a.key < b.key;
}

/// Block-level LFU with aging and precision tiers.
class BlockLfu {
public:
    struct Config {
        size_t full_slots = 0;     // blocks resident at full MXFP4
        size_t low_slots = 0;      // blocks resident as low-precision copies
        uint32_t decay_every = 0;  // halve every count after this many step() calls; 0 never decays
    };

    /// Where every pinned block sits, the one rule rebalance() and import_state() both apply.
    static constexpr Tier kPinnedTier = Tier::Full;

    explicit BlockLfu(Config c) : cfg_(c) {}

    /// A use of one block: its count grows by amount (a routing weight, or that times the block's share of the rows).
    /// An amount that is negative, NaN or infinite is ignored (it would break the ranking's order), as is kNoBlockKey.
    void hit(uint64_t key, double amount) {
        if (key == kNoBlockKey || !std::isfinite(amount) || amount < 0.0) return;
        Entry& e = map_[key];
        e.count += amount;
        e.last = clock_;
    }

    /// A routing pick of expert on layer with weight: every block of the expert counts weight, or weight times
    /// block_mass[b] when block_mass is given (the share each block's rows fed).  All or nothing: false, with nothing
    /// counted, for n_blocks outside [0, kKeyBlocks], a layer or expert out of range, a block_mass shorter than
    /// n_blocks, or a weight, block_mass entry or their product that is negative, NaN or infinite.
    bool hit_expert(int layer, int expert, int n_blocks, double weight, std::span<const double> block_mass = {}) {
        const auto good = [](double v) { return std::isfinite(v) && v >= 0.0; };
        if (n_blocks < 0 || n_blocks > kKeyBlocks || block_key(layer, expert, 0) == kNoBlockKey || !good(weight)) return false;
        if (!block_mass.empty() && block_mass.size() < (size_t) n_blocks) return false;
        if (!block_mass.empty() &&
            !std::all_of(block_mass.begin(), block_mass.begin() + n_blocks, [&](double v) { return good(v) && good(weight * v); }))
            return false;   // each product too: 1e300 x 1e300 is infinite, and hit would drop just that block
        for (int b = 0; b < n_blocks; ++b)
            hit(block_key(layer, expert, b), block_mass.empty() ? weight : weight * block_mass[(size_t) b]);
        return true;
    }

    /// Keeps a block at full precision outside the slots and out of the ranking, from the next rebalance() on (which
    /// reports the move).
    void pin(uint64_t key) {
        if (key != kNoBlockKey) map_[key].pinned = true;
    }

    /// One decode step: advances the clock and, every decay_every steps, halves every count; a block that has aged
    /// below kForgetCount while unpinned and on disk is forgotten, so the table holds only the live set.
    void step() {
        ++clock_;
        if (!cfg_.decay_every || clock_ % cfg_.decay_every != 0) return;
        for (auto it = map_.begin(); it != map_.end();) {
            it->second.count *= 0.5;
            const Entry& e = it->second;
            it = (!e.pinned && e.tier == Tier::Disk && e.count < kForgetCount) ? map_.erase(it) : std::next(it);
        }
    }

    /// The blocks the table tracks.
    size_t tracked() const { return map_.size(); }

    /// Ranks the unpinned blocks by count (ties: the more recent use, then the lower key) and places them: the first
    /// full_slots Full, the next low_slots Low, the rest Disk; pinned blocks go Full.  Returns every block whose tier
    /// changed, pinned ones included.
    std::vector<TierChange> rebalance() {
        std::vector<std::pair<uint64_t, const Entry*>> order;
        order.reserve(map_.size());
        for (const auto& [k, e] : map_)
            if (!e.pinned) order.emplace_back(k, &e);
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
            if (a.second->count != b.second->count) return a.second->count > b.second->count;
            if (a.second->last != b.second->last) return a.second->last > b.second->last;
            return a.first < b.first;
        });
        std::vector<TierChange> changes;
        for (size_t i = 0; i < order.size(); ++i) {
            const Tier to = i < cfg_.full_slots ? Tier::Full : i < cfg_.full_slots + cfg_.low_slots ? Tier::Low : Tier::Disk;
            Entry& e = map_[order[i].first];
            if (e.tier != to) changes.push_back({order[i].first, e.tier, to});
            e.tier = to;
        }
        for (auto& [k, e] : map_)
            if (e.pinned && e.tier != kPinnedTier) {
                changes.push_back({k, e.tier, kPinnedTier});
                e.tier = kPinnedTier;
            }
        return changes;
    }

    /// The block's tier after the last rebalance() (Disk for a block never seen).
    Tier tier(uint64_t key) const {
        auto it = map_.find(key);
        return it == map_.end() ? Tier::Disk : it->second.tier;
    }

    /// The block's current (decayed) count.
    double count(uint64_t key) const {
        auto it = map_.find(key);
        return it == map_.end() ? 0.0 : it->second.count;
    }

    /// How many tracked blocks sit in each tier as of the last rebalance(), indexed by Tier (a block pinned since
    /// then still counts in its old tier).
    std::vector<size_t> tier_counts() const {
        std::vector<size_t> n(3, 0);
        for (const auto& [k, e] : map_) ++n[(size_t) e.tier];
        return n;
    }

    /// The decay setting this cache ages under (step() calls between halvings; 0 never decays).
    uint32_t decay_every() const { return cfg_.decay_every; }

    /// The cache clock: step() calls so far (the aging state: the next decay is at the next multiple of decay_every).
    uint64_t clock() const { return clock_; }

    /// Every tracked block, ordered by key (a snapshot's content).
    std::vector<BlockState> export_state() const {
        std::vector<BlockState> out;
        out.reserve(map_.size());
        for (const auto& [k, e] : map_) out.push_back({{k, e.count, e.last, e.tier}, e.pinned});
        std::sort(out.begin(), out.end(), [](const BlockState& a, const BlockState& b) { return a.key < b.key; });
        return out;
    }

    /// Every tracked block's persisted state, ordered by key (a snapshot's records: export_state without the pins).
    std::vector<SnapshotBlock> snapshot_blocks() const {
        std::vector<SnapshotBlock> out;
        for (const BlockState& b : export_state()) out.push_back(b);   // the slice: every persisted field
        return out;
    }

    /// Replaces the table and the clock with a snapshot's (a warm restart).  The Config stays this cache's own, so
    /// restored tiers are clamped to it: unpinned Full blocks past full_slots drop to Low and unpinned Low blocks
    /// past low_slots to Disk, the hottest kept (by hotter(), as preload_order ranks them).  Pins come from
    /// code, not from the file (a SnapshotBlock has none): every block this cache pinned with pin() before the import
    /// stays pinned, and Full whatever tier the snapshot recorded (as rebalance places every pinned block), so the
    /// resident set holds every pinned block and a snapshot cannot pin blocks past the slots.
    void import_state(const std::vector<SnapshotBlock>& blocks, uint64_t clock) {
        std::unordered_map<uint64_t, Entry> kept;
        for (const auto& [k, en] : map_)
            if (en.pinned) kept[k] = {en.count, en.last, kPinnedTier, true};
        for (const SnapshotBlock& b : blocks) {
            const auto it = map_.find(b.key);   // the table before the import (test_import_duplicate_no_pin)
            const bool pinned = it != map_.end() && it->second.pinned;
            kept[b.key] = {b.count, b.last, pinned ? kPinnedTier : b.tier, pinned};
        }
        map_ = std::move(kept);
        clock_ = clock;
        clamp_tier(Tier::Full, cfg_.full_slots, Tier::Low);
        clamp_tier(Tier::Low, cfg_.low_slots, Tier::Disk);
    }

private:
    struct Entry {
        double count = 0.0;
        uint64_t last = 0;
        Tier tier = Tier::Disk;
        bool pinned = false;
    };
    /// Keeps the hottest slots unpinned blocks of tier t and moves the rest to down.
    void clamp_tier(Tier t, size_t slots, Tier down) {
        std::vector<std::pair<uint64_t, Entry*>> in;
        for (auto& [k, e] : map_)
            if (e.tier == t && !e.pinned) in.push_back({k, &e});
        if (in.size() <= slots) return;
        std::sort(in.begin(), in.end(), [](const auto& a, const auto& b) {
            return hotter(SnapshotBlock{a.first, a.second->count, a.second->last, Tier::Disk},
                          SnapshotBlock{b.first, b.second->count, b.second->last, Tier::Disk});
        });
        for (size_t i = slots; i < in.size(); ++i) in[i].second->tier = down;
    }
    Config cfg_;
    uint64_t clock_ = 0;
    static constexpr double kForgetCount = 1e-6;
    std::unordered_map<uint64_t, Entry> map_;
};

}  // namespace basalt::models::ergo
