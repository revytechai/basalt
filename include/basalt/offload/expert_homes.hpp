// include/basalt/offload/expert_homes.hpp - where each routed expert lives (a slot on the card, a place in RAM, or the file)
// and the rules that move it: the pure half of the offload layer. It counts integer slots and places, never bytes or
// addresses, and names no device, so a host test drives it with a synthetic id stream and a reference model of the rules.
//
// The rules are core::policy's (tier_policy.hpp): the repeat-miss window or the use count admits an expert, the slot
// used longest ago gives way, the homes come from plan_homes. Three homes only: the card, RAM, the file. The second
// card, the segmented arena and the per-expert slot classes of the existing engine's tier are not here.
#pragma once

#include "basalt/core/tier_policy.hpp"
#include "basalt/offload/slot_classes.hpp"

#include <cstdint>
#include <vector>

namespace basalt::offload {

/// The three homes of an expert's blob.
enum class Where : uint8_t { Card, Ram, File };

/// A home and the index inside it: the card slot, the RAM place, or 0 for the file.
struct Spot {
    Where where = Where::File;
    int index = 0;
    bool operator==(const Spot& o) const { return where == o.where && index == o.index; }
    bool operator!=(const Spot& o) const { return !(*this == o); }
};

/// What the machine can give the tier, per layer, in experts (core::policy::plan_homes's inputs, without the second card).
struct Budgets {
    int n_expert = 0;
    int card_slots = 0;   ///< what the card can hold through a prompt
    int ram_slots = 0;    ///< RAM room right now
    int ram_cap = -1;     ///< places the machine has for the tier whatever else runs, or -1 when ram_slots is all there is

    /// RAM holds every expert and the file none, however many slots the card has (a pack whose arena sits wholly in RAM).
    static Budgets all_in_ram(int n_expert, int card_slots) { return {n_expert, card_slots, n_expert, -1}; }
};

struct Spec {
    int n_layers = 0;
    int n_expert = 0;
    int card_slots = 0;                 ///< slots per layer; seeded with experts 0..card_slots-1
    core::policy::Homes homes;          ///< from ExpertHomes::plan
    int admit_uses = 0;                 ///< >0: that many misses admit an expert (policy::count_use); 0: the repeat-miss window
    int promote_window = core::policy::kPromoteWindow;   ///< tokens within which a repeat miss admits (a test lowers it to bite)
    /// Bytes of each blob, [layer * n_expert + e]; empty: every blob one size, which the planner treats as one class.
    std::vector<uint64_t> expert_bytes;
    /// The routing rank, [layer * n_expert + r] is the expert of rank r (a profile's rank_rows); each layer a permutation.
    /// Empty: the experts in index order. The first card_slots ranks seed the card; a RAM place follows the rank.
    std::vector<int32_t> rank;
};

/// A copy the device half carries out: `expert`'s blob from `from` into card slot `to`, the slot's owner `evicts` leaving it.
struct Move {
    int layer = 0;
    int expert = 0;
    Spot from;
    int to = 0;
    int evicts = -1;   ///< the expert whose slot it was, -1 when the slot was empty
};
using Moves = std::vector<Move>;

/// What `lookup` found for each id of one call.
struct Lookup {
    struct Hit {
        int expert = 0;
        Spot at;
        bool again = false;   ///< a miss the admission rule says earns a slot
    };
    uint64_t tick = 0;        ///< the lookup's stamp
    std::vector<Hit> hits;
};

struct Report {
    int64_t lookups = 0;
    int64_t card_hits = 0;
    int64_t ram_hits = 0;
    int64_t file_hits = 0;
    int64_t promotions = 0;   ///< moves landed
};

class ExpertHomes {
public:
    /// The homes for `b`, through core::policy::plan_homes.
    static core::policy::Homes plan(const Budgets& b);

    explicit ExpertHomes(const Spec& spec);

    /// A token or window of `n` tokens starts (halves the use counts at their boundary, advances the token).
    void begin_token(int n = 1);
    /// Finds `ids[0..k)` of `layer`; false when an id is out of range. A miss gets its admission verdict and is remembered.
    bool lookup(int layer, const int32_t* ids, int k, Lookup& lk);
    /// Stamps the experts of `lk` as used now (the slots' LRU order).
    void stamp(int layer, const Lookup& lk);
    /// The moves the admitted misses of `lk` ask for, each into the slot that gives way first. The slots and experts are
    /// reserved until `land`, so one expert is never moved twice and one slot never taken twice.
    Moves promote(int layer, const Lookup& lk);
    /// A move's copy is done: the expert now lives in the slot, its victim in RAM or the file.
    bool land(const Move& m);
    /// A move's copy failed: nothing moved, and the slot and the expert are free to be promoted again.
    bool cancel(const Move& m);

    /// Where `expert` of `layer` lives now.
    Spot where(int layer, int expert) const;
    /// False when the spec's rank rows or byte table were malformed (they are then ignored: index order, one size).
    bool ok() const { return ok_; }
    /// The capacity classes of `layer`'s slots, smallest first; slot `s` has the capacity of its class (slots run in class order).
    const std::vector<SlotClass>& classes(int layer) const { return classes_[(size_t) layer]; }
    uint64_t slot_cap(int layer, int slot) const { return slot_cap_[slot_at(layer, slot)]; }
    /// The expert a card slot holds, -1 when empty.
    int slot_owner(int layer, int slot) const { return owner_[slot_at(layer, slot)]; }
    /// Where `expert` sits in `layer`'s RAM span, or UINT64_MAX when its blob is not in RAM. With the file holding none and
    /// sizes given, the blobs lie one after another at their exact sizes in expert order; otherwise a place is a stride of the
    /// layer's largest blob.
    uint64_t ram_offset(int layer, int expert) const { return ram_off_[at(layer, expert)]; }
    /// The bytes of `layer`'s RAM span.
    uint64_t ram_span(int layer) const { return ram_span_[(size_t) layer]; }
    Report report() const { return report_; }
    int card_slots() const { return card_slots_; }
    int n_layers() const { return n_layers_; }
    int n_expert() const { return n_expert_; }
    /// The bytes of one blob (0 when the spec gave no sizes).
    uint64_t blob_bytes(int layer, int expert) const { return bytes_of(layer, expert); }

private:
    /// the constructor's steps, in its order (expert_homes.cpp)
    void set_ranking(const Spec& spec);
    void plan_classes();
    void seed_card();
    void plan_ram_spans();
    size_t at(int layer, int expert) const { return (size_t) layer * n_expert_ + (size_t) expert; }
    size_t slot_at(int layer, int slot) const { return (size_t) layer * card_slots_ + (size_t) slot; }
    Spot backing(int layer, int expert) const;
    uint64_t bytes_of(int layer, int expert) const { return bytes_.empty() ? 0 : bytes_[at(layer, expert)]; }

    int n_layers_, n_expert_, card_slots_;
    core::policy::Homes homes_;
    int admit_uses_, window_;
    uint64_t token_ = 0, tick_ = 0;
    std::vector<int32_t> res_;          ///< [layer * n_expert + e] card slot, -1 when not on the card
    std::vector<int32_t> owner_;        ///< [layer * card_slots + s] expert, -1 when empty
    std::vector<uint64_t> stamp_;       ///< [layer * n_expert + e] last lookup
    std::vector<uint64_t> last_miss_;   ///< [layer * n_expert + e] token + 1 of the previous miss, 0 never
    std::vector<uint16_t> uses_;        ///< [layer * n_expert + e] misses counted (empty when admit_uses is 0)
    std::vector<uint8_t> incoming_;     ///< [layer * n_expert + e] a move into a slot is queued
    std::vector<uint8_t> taken_;        ///< [layer * card_slots + s] a move into the slot is queued
    bool ok_ = true;
    std::vector<uint64_t> bytes_;       ///< [layer * n_expert + e] blob bytes; empty: unsized
    std::vector<int32_t> rank_;         ///< [layer * n_expert + r] expert of rank r
    std::vector<int32_t> rank_of_;      ///< [layer * n_expert + e] rank of e
    std::vector<std::vector<SlotClass>> classes_;
    std::vector<uint64_t> slot_cap_;    ///< [layer * card_slots + s] capacity
    std::vector<uint64_t> ram_off_;     ///< [layer * n_expert + e] offset in the layer's RAM span, UINT64_MAX off RAM
    std::vector<uint64_t> ram_span_;    ///< [layer]
    Report report_;
};

}  // namespace basalt::offload
