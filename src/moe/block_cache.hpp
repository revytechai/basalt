// src/moe/block_cache.hpp - the shared MoE expert cache: the bookkeeping of the expert residency cache every MoE
// model that streams its experts from disk uses.  Expert weights are tracked and placed in fixed-size blocks (the
// model's own block size and layout, src/moe), not whole experts.  Each block keeps a use count fed by routing
// (weighted by the routing weight and, when given, by how much each block's rows contributed); counts are halved
// every decay_every steps so a block that was hot once and went quiet ages out.  rebalance() ranks the blocks by count
// and places the top full_slots at full precision, the next low_slots as low-precision copies and the rest on disk
// (the mapped pack file); pinned blocks always stay at full precision outside the slots.  This is placement only: it
// moves no bytes.
//
// A model states its own geometry in a Layout: the block size its experts are cut at, and the layers, experts per
// layer and blocks per expert it holds.  Nothing here is one model's numbers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::moe {

/// Where a block's weights live.
enum class Tier : uint8_t { Disk = 0, Low = 1, Full = 2 };

/// The pack key that states the cache block size: model-neutral, so every MoE model's pack names it the same way.
/// The value is the model's own block size (a format constant, never tuned per machine).
inline constexpr char kCacheBlockBytesKey[] = "moe.cache_block_bytes";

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

/// The blocks of one expert blob of blob_bytes at block_bytes (rounded up: a short last block still costs a whole
/// read).
inline int blocks_per_expert(uint64_t blob_bytes, uint64_t block_bytes) {
    if (block_bytes == 0) return 0;
    return (int) ((blob_bytes + block_bytes - 1) / block_bytes);
}

/// The geometry of one MoE model's expert streams: the layers it routes experts in, the experts per layer, the blocks
/// each expert's blob is cut into and the block size they are cut at.  A model states its own; the cache is told, it
/// does not assume.
struct ExpertLayout {
    int layers = 0;              ///< the MoE layers (the dense ones are not routed and are not counted)
    int experts_per_layer = 0;   ///< the routed experts per layer
    int blocks_per_expert = 0;   ///< the blocks one expert's blob is cut into
    uint64_t block_bytes = 0;    ///< the size of one block

    /// True when the model set any field: a layout it meant to state (valid() then says whether it is usable).
    bool stated() const { return layers != 0 || experts_per_layer != 0 || blocks_per_expert != 0 || block_bytes != 0; }

    /// True when the model has stated a layout the cache can hold keys against.
    bool valid() const {
        return layers > 0 && experts_per_layer > 0 && blocks_per_expert > 0 && block_bytes > 0;
    }

    /// The blocks an expert's blob of blob_bytes is cut into at this layout's block size (a short last block still
    /// costs a whole read).
    int blocks_for(uint64_t blob_bytes) const { return basalt::moe::blocks_per_expert(blob_bytes, block_bytes); }

    /// The key of one block of this layout, or kNoBlockKey when the block is outside it.
    uint64_t key(int layer, int expert, int block) const {
        if (!valid() || layer < 0 || layer >= layers || expert < 0 || expert >= experts_per_layer || block < 0 ||
            block >= blocks_per_expert)
            return kNoBlockKey;
        return block_key(layer, expert, block);
    }

    /// True when key is one this layout hands out (its layer, expert and block fields all inside it).
    bool holds(uint64_t key) const {
        if (key == kNoBlockKey) return false;
        constexpr uint64_t block_mask = (uint64_t{1} << kBlockBits) - 1, expert_mask = (uint64_t{1} << kExpertBits) - 1;
        const auto block = (int) (key & block_mask);
        const auto expert = (int) ((key >> kBlockBits) & expert_mask);
        const auto layer = (int) (key >> (kBlockBits + kExpertBits));
        return this->key(layer, expert, block) == key;
    }
};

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
        size_t full_slots = 0;     // blocks resident at full precision
        size_t low_slots = 0;      // blocks resident as low-precision copies
        uint32_t decay_every = 0;  // halve every count after this many step() calls; 0 never decays
        ExpertLayout layout = {};  // the model's own geometry; all fields 0 means the key field limits alone
    };

    /// Where every pinned block sits, the one rule rebalance() and import_state() both apply.
    static constexpr Tier kPinnedTier = Tier::Full;

    explicit BlockLfu(Config c) : cfg_(c) {}

    /// A use of one block: its count grows by amount (a routing weight, or that times the block's share of the rows).
    /// An amount that is negative, NaN or infinite is ignored (it would break the ranking's order), as is kNoBlockKey.
    void hit(uint64_t key, double amount) {
        if (!in_layout(key) || !std::isfinite(amount) || amount < 0.0) return;
        Entry& e = map_[key];
        e.count += amount;
        e.last = clock_;
    }

    /// A routing pick of expert on layer with weight: every block of the expert counts weight, or weight times
    /// block_mass[b] when block_mass is given (the share each block's rows fed).  All or nothing: false, with nothing
    /// counted, for n_blocks outside [0, kKeyBlocks], a layer or expert out of range, a block_mass shorter than
    /// n_blocks, or a weight, block_mass entry or their product that is negative, NaN or infinite.  With a layout
    /// stated, a layer, expert or block count outside it is refused too.
    bool hit_expert(int layer, int expert, int n_blocks, double weight, std::span<const double> block_mass = {}) {
        const auto good = [](double v) { return std::isfinite(v) && v >= 0.0; };
        if (n_blocks < 0 || n_blocks > kKeyBlocks || block_key(layer, expert, 0) == kNoBlockKey || !good(weight)) return false;
        if (cfg_.layout.stated() && (!cfg_.layout.valid() || layer >= cfg_.layout.layers ||
                                     expert >= cfg_.layout.experts_per_layer || n_blocks > cfg_.layout.blocks_per_expert))
            return false;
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
    bool pin(uint64_t key) {
        if (!in_layout(key)) return false;   // pins come from code: the caller hears of a key outside its layout
        map_[key].pinned = true;
        return true;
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
    size_t import_state(const std::vector<SnapshotBlock>& blocks, uint64_t clock) {
        size_t dropped = 0;
        std::unordered_map<uint64_t, Entry> kept;
        for (const auto& [k, en] : map_)
            if (en.pinned) kept[k] = {en.count, en.last, kPinnedTier, true};
        for (const SnapshotBlock& b : blocks) {
            if (!in_layout(b.key)) {   // a record of another layout (or a corrupt one) takes no slot
                ++dropped;
                continue;
            }
            const auto it = map_.find(b.key);   // the table before the import (test_import_duplicate_no_pin)
            const bool pinned = it != map_.end() && it->second.pinned;
            kept[b.key] = {b.count, b.last, pinned ? kPinnedTier : b.tier, pinned};
        }
        map_ = std::move(kept);
        clock_ = clock;
        clamp_tier(Tier::Full, cfg_.full_slots, Tier::Low);
        clamp_tier(Tier::Low, cfg_.low_slots, Tier::Disk);
        return dropped;
    }

    /// True when this cache would track key (a real key, inside the model's layout when it stated one).
    bool holds(uint64_t key) const { return in_layout(key); }

private:
    /// True when key may be tracked: a real key, and inside the model's layout when the model stated one.
    bool in_layout(uint64_t key) const {
        // a half-stated layout (a field set, another 0) bounds nothing, so it tracks nothing rather than everything
        return key != kNoBlockKey && (!cfg_.layout.stated() || (cfg_.layout.valid() && cfg_.layout.holds(key)));
    }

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

}  // namespace basalt::moe
