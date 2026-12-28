// include/basalt/offload/expert_stream.hpp - the device half of the offload layer: where ExpertHomes' slots and places live on a
// backend::Device, and how its moves are carried out. It owns, per device: a bank of card slots per layer (one buffer, the slots at
// their capacities one after another), the RAM places per layer (pinned host memory, exact sizes when ExpertHomes says so), a fetch
// scratch, the table of (bank, offset) pairs a shader reads, a copy queue and a fetch queue, and the events its work is ordered by.
//
// Order. A promotion is the blob in pieces of core::policy::kPieceBytes on the copy queue BEHIND the window's gap (an event recorded on
// the compute queue after the window's last use of the slots), so a copy never overwrites a slot the window still reads; one record
// after the last piece is what `land` waits for. A fetch is one whole copy on the fetch queue and the compute queue waits for it.
// The contracts of backend.hpp hold: every buffer is freed after an event covering its work has completed, events are destroyed
// before the queues and the queues before the device (the destructor is written in that order).
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/offload/expert_homes.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::offload {

/// What a shader reads to find an expert: the bank, numbered from 1 over the banks of every layer (slot_bank numbers them within one), and the byte offset in it; all zero when the expert is off the card.
struct TableEntry {
    uint32_t bank = 0;
    uint32_t reserved = 0;
    uint64_t offset = 0;
};

class ExpertStream {
public:
    /// `max_bank_bytes`: the most one bank (one buffer, one binding of a shader) may hold; 0: what the device says one binding may span
    /// (Capabilities::max_storage_range_bytes), and no bound where it says nothing. A layer's slots are cut into as many banks as that needs.
    ExpertStream(backend::Device& dev, ExpertHomes& homes, uint64_t max_bank_bytes = 0);
    ~ExpertStream();
    ExpertStream(const ExpertStream&) = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;

    /// Allocates the banks, the places, the scratch, the table and the two queues.
    backend::Outcome open();

    /// Where the blob of `expert` goes in RAM (a file read lands here); null when the expert has no RAM place.
    uint8_t* ram_ptr(int layer, int expert) const;
    /// Where a slot lies: its bank (numbered within the layer) and its byte offset inside that bank.
    uint64_t slot_offset(int layer, int slot) const { return slot_off_[(size_t) layer * homes_.card_slots() + (size_t) slot]; }
    int slot_bank(int layer, int slot) const { return slot_bank_[(size_t) layer * homes_.card_slots() + (size_t) slot]; }
    int bank_count(int layer) const { return bank_n_[(size_t) layer]; }
    backend::Buffer bank(int layer, int index = 0) const { return banks_[(size_t) bank_first_[(size_t) layer] + (size_t) index]; }
    backend::Buffer table() const { return table_; }
    backend::Buffer scratch() const { return scratch_; }

    /// Copies the blob of every expert the card holds at the start from its RAM place into its slot, and waits for it (bounded).
    backend::Outcome seed();
    /// Records the gap on the compute queue: everything the window has queued so far. The copies of `carry` and `publish` wait for it.
    backend::Outcome mark_gap();
    /// Queues the moves' copies behind the gap; refused (nothing queued) when no gap was marked or a move's blob is not in RAM.
    backend::Outcome carry(const Moves& moves);
    /// Waits (bounded) for `layer`'s carried copies and lands them in ExpertHomes; a copy that failed or timed out lands nothing,
    /// its reservation is cancelled, and the error names why.
    backend::Outcome land(int layer);
    /// Whether every copy carried for `layer` has settled (completed or failed); a poll, never a wait.
    bool ready(int layer) const;
    /// Copies the placement into the table behind the gap; the compute queue waits for it.
    backend::Outcome publish();
    // ---- the experts copied ahead (2.6's device half) ----
    /// Places in the ahead scratch, a blob each (the largest blob's size); before open(). 0 (the default): no ahead scratch, no copy ahead.
    void set_ahead_places(int n) { ahead_places_ = n; }
    int ahead_places() const { return ahead_places_; }
    backend::Buffer ahead_scratch() const { return ahead_; }
    struct AheadStats {
        int64_t queued = 0;      ///< blobs copied ahead
        int64_t served = 0;      ///< lookups that found their blob already ahead: no copy at lookup time
        int64_t wasted = 0;      ///< blobs copied ahead that the routing did not use
        int64_t fetched = 0;     ///< lookups that had to fetch (a copy at lookup time)
        uint64_t bytes = 0;      ///< bytes copied ahead
    };
    const AheadStats& ahead_stats() const { return ahead_stats_; }
    /// Queues the blobs of `experts` of `layer` into ahead places, on the copy queue behind the gap (mark_gap first: refused, nothing queued, without
    /// one). Only experts in RAM and not on the card, not already ahead, and only as many as there are free or reusable places (a place whose blob
    /// was used or resolved unused; one still waiting for its routing is not taken); `queued` says how many. A place is reused only behind a gap marked
    /// after its old blob was located, so the compute queue's reads of that blob are done.
    backend::Outcome carry_ahead(int layer, const std::vector<int>& experts, int& queued);
    /// `layer`'s true routing arrived (`ids[0..k)`): the blobs ahead for it that were not routed to are freed (counted wasted).
    void resolve_ahead(int layer, const int32_t* ids, int k);
    /// Whether the blob of (layer, expert) is ahead and its copy has settled; a poll.
    bool ahead_ready(int layer, int expert) const;
    /// Where the compute queue reads (layer, expert)'s blob: its ahead place (the compute queue waits for the copy, none is issued) or, when it was
    /// not copied ahead, a fetch into the scratch now (a copy at lookup time; release_fetch after).
    struct Located {
        backend::Buffer buf;
        uint64_t offset = 0;
        bool ahead = false;
    };
    backend::Outcome locate(int layer, int expert, Located& out);

    /// One whole copy of the blob from its RAM place into the scratch on the fetch queue; the compute queue waits for it. One at a time.
    backend::Outcome fetch(int layer, int expert, uint64_t& scratch_offset);
    backend::Outcome release_fetch();

private:
    /// carry_ahead(), in its two steps (expert_stream.cpp): which experts take which places, then the copies.
    struct AheadPick;
    void choose_ahead(int layer, const std::vector<int>& experts, std::vector<AheadPick>& picks);
    backend::Outcome queue_ahead(int layer, const std::vector<AheadPick>& picks, int& queued);
    struct Carried {
        Move move;
        std::unique_ptr<backend::Event> done;
    };
    uint64_t ram_off(int layer, int expert) const { return homes_.ram_offset(layer, expert); }
    void close();

    backend::Device& dev_;
    ExpertHomes& homes_;
    bool open_ = false;
    uint64_t max_bank_bytes_;
    std::vector<backend::Buffer> banks_;        // every layer's banks, one after another
    std::vector<int> bank_first_, bank_n_;      // [layer] the layer's first bank in banks_, and how many it has
    std::vector<int> slot_bank_;                // [layer * slots + slot] the slot's bank within its layer
    std::vector<uint64_t> slot_off_;            // and its offset in that bank
    std::vector<backend::HostBuffer> rams_;
    struct AheadPlace {
        int layer = -1, expert = -1;     ///< -1: free
        bool pending = true;             ///< copied ahead and its routing not yet resolved
        uint64_t stamp = 0;
        uint64_t read_gap = 0;           ///< the gap that was the last one when the compute read it (0: never read)
        std::unique_ptr<backend::Event> done;
    };
    int ahead_places_ = 0;
    backend::Buffer ahead_;
    std::vector<AheadPlace> ahead_slot_;
    AheadStats ahead_stats_;
    uint64_t ahead_clock_ = 0;   ///< LRU stamps of the ahead places
    uint64_t gap_no_ = 0;        ///< gaps marked so far
    int ahead_pick();
    backend::Buffer scratch_, table_;
    backend::HostBuffer staging_;
    uint64_t scratch_bytes_ = 0;
    std::unique_ptr<backend::Queue> copy_q_, fetch_q_;
    std::unique_ptr<backend::Event> gap_, fetch_ev_, publish_ev_;
    std::vector<std::vector<Carried>> carried_;   // [layer]
};

/// The rate a copy of `chunk` bytes from `src` into a device buffer achieves on a queue of its own: `iters` copies, one wait.
/// Printed by the start, so the planner on any backend knows what a per-expert copy gets on this bus at this granularity.
backend::Outcome stream_bandwidth(backend::Device& dev, const backend::HostBuffer& src, uint64_t chunk, int iters, double& gib_per_s);

}  // namespace basalt::offload
