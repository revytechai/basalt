// src/offload/expert_stream.cpp - the device half of the offload layer (see expert_stream.hpp).
#include "basalt/offload/expert_stream.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace basalt::offload {

using backend::Buffer;
using backend::Event;
using backend::HostBuffer;
using backend::Outcome;
using backend::QueuePriority;

ExpertStream::ExpertStream(backend::Device& dev, ExpertHomes& homes, uint64_t max_bank_bytes)
    : dev_(dev), homes_(homes), max_bank_bytes_(max_bank_bytes != 0 ? max_bank_bytes : backend::binding_limit(dev.desc().caps).bytes) {}

ExpertStream::~ExpertStream() { close(); }

Outcome ExpertStream::open() {
    const int n_layers = homes_.n_layers(), n_expert = homes_.n_expert(), slots = homes_.card_slots();
    carried_.resize((size_t) n_layers);
    slot_off_.assign((size_t) n_layers * slots, 0);
    slot_bank_.assign((size_t) n_layers * slots, 0);
    bank_first_.assign((size_t) n_layers, 0);
    bank_n_.assign((size_t) n_layers, 0);
    banks_.clear();
    rams_.assign((size_t) n_layers, HostBuffer{});
    open_ = true;   // from here close() frees what was made, whatever fails
    for (int l = 0; l < n_layers; ++l) {
        // the slots in order, a new bank when the next would pass the bound: a slot lies wholly in one bank
        std::vector<uint64_t> bank_bytes(1, 0);
        for (int s = 0; s < slots; ++s) {
            const uint64_t cap = homes_.slot_cap(l, s);
            if (max_bank_bytes_ != 0 && cap > max_bank_bytes_)
                return {false, "slot " + std::to_string(s) + " of layer " + std::to_string(l) + " is " + std::to_string(cap) + " bytes, more than a bank may hold (" + std::to_string(max_bank_bytes_) + ")"};
            if (max_bank_bytes_ != 0 && bank_bytes.back() != 0 && bank_bytes.back() + cap > max_bank_bytes_) bank_bytes.push_back(0);
            slot_bank_[(size_t) l * slots + (size_t) s] = (int) bank_bytes.size() - 1;
            slot_off_[(size_t) l * slots + (size_t) s] = bank_bytes.back();
            bank_bytes.back() += cap;
        }
        bank_first_[(size_t) l] = (int) banks_.size();
        bank_n_[(size_t) l] = (int) bank_bytes.size();
        for (uint64_t bytes : bank_bytes) {
            banks_.push_back(Buffer{});
            if (Outcome o = dev_.alloc(std::max<uint64_t>(bytes, 4), false, banks_.back()); !o.ok) return {false, "bank of layer " + std::to_string(l) + ": " + o.why};
        }
        if (homes_.ram_span(l) > 0)
            if (Outcome o = dev_.alloc_host(homes_.ram_span(l), rams_[(size_t) l]); !o.ok) return {false, "RAM places of layer " + std::to_string(l) + ": " + o.why};
        for (int e = 0; e < n_expert; ++e) scratch_bytes_ = std::max(scratch_bytes_, homes_.blob_bytes(l, e));
    }
    if (Outcome o = dev_.alloc(std::max<uint64_t>(scratch_bytes_, 4), false, scratch_); !o.ok) return {false, "fetch scratch: " + o.why};
    if (ahead_places_ > 0) {
        if (Outcome o = dev_.alloc((uint64_t) ahead_places_ * std::max<uint64_t>(scratch_bytes_, 4), false, ahead_); !o.ok) return {false, "ahead scratch: " + o.why};
        ahead_slot_.clear();
        ahead_slot_.resize((size_t) ahead_places_);
    }
    const uint64_t table_bytes = (uint64_t) n_layers * n_expert * sizeof(TableEntry);
    if (Outcome o = dev_.alloc(std::max<uint64_t>(table_bytes, 4), false, table_); !o.ok) return {false, "table: " + o.why};
    if (Outcome o = dev_.alloc_host(std::max<uint64_t>(table_bytes, 4), staging_); !o.ok) return {false, "table staging: " + o.why};
    if (Outcome o = dev_.make_queue(copy_q_, QueuePriority::Normal); !o.ok) return {false, "copy queue: " + o.why};
    if (Outcome o = dev_.make_queue(fetch_q_, QueuePriority::High); !o.ok) return {false, "fetch queue: " + o.why};
    return {};
}

uint8_t* ExpertStream::ram_ptr(int layer, int expert) const {
    const uint64_t off = ram_off(layer, expert);
    if (off == UINT64_MAX || rams_[(size_t) layer].ptr == nullptr) return nullptr;
    return static_cast<uint8_t*>(rams_[(size_t) layer].ptr) + off;
}

Outcome ExpertStream::seed() {
    std::unique_ptr<Event> done;
    for (int l = 0; l < homes_.n_layers(); ++l)
        for (int s = 0; s < homes_.card_slots(); ++s) {
            const int e = homes_.slot_owner(l, s);
            if (e < 0) continue;
            const uint64_t bytes = homes_.blob_bytes(l, e), src = ram_off(l, e);
            if (src == UINT64_MAX || bytes == 0) return {false, "seed: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no blob in RAM"};
            for (uint64_t at = 0; at < bytes; at += core::policy::kPieceBytes)
                if (Outcome o = dev_.copy_async(*copy_q_, bank(l, slot_bank(l, s)), slot_offset(l, s) + at, rams_[(size_t) l], src + at,
                                                std::min<uint64_t>(core::policy::kPieceBytes, bytes - at)); !o.ok) return o;
        }
    if (Outcome o = dev_.record(*copy_q_, done); !o.ok) return o;
    if (Outcome o = done->wait_for(dev_.host_wait_bound_ns()); !o.ok) return o;
    // the compute queue starts after the copies: its next work waits for the same event
    return dev_.wait(dev_.queue(), *done);
}

Outcome ExpertStream::mark_gap() {
    gap_.reset();
    const Outcome o = dev_.record(dev_.queue(), gap_);
    if (o.ok) ++gap_no_;   // a gap that could not be recorded covers no read
    return o;
}

Outcome ExpertStream::carry(const Moves& moves) {
    if (!gap_) return {false, "carry: no gap marked: a promotion must queue behind the window's compute (call mark_gap first)"};
    for (const Move& m : moves) {   // checked before anything is queued
        if (ram_off(m.layer, m.expert) == UINT64_MAX || m.from.where != Where::Ram)
            return {false, "carry: expert " + std::to_string(m.expert) + " of layer " + std::to_string(m.layer) + " has no blob in RAM to copy"};
        if (homes_.blob_bytes(m.layer, m.expert) == 0) return {false, "carry: expert " + std::to_string(m.expert) + " has no size"};
    }
    if (moves.empty()) return {};
    // a move whose copies could not all be queued is cancelled, with every move after it: nothing moved, the slots are free again
    size_t at_move = 0;
    const auto refuse = [&](const Outcome& o) {
        for (size_t j = at_move; j < moves.size(); ++j) homes_.cancel(moves[j]);
        return o;
    };
    if (Outcome o = dev_.wait(*copy_q_, *gap_); !o.ok) return refuse(o);
    for (; at_move < moves.size(); ++at_move) {
        const Move& m = moves[at_move];
        const uint64_t bytes = homes_.blob_bytes(m.layer, m.expert), src = ram_off(m.layer, m.expert), dst = slot_offset(m.layer, m.to);
        for (uint64_t at = 0; at < bytes; at += core::policy::kPieceBytes) {
            const uint64_t n = std::min<uint64_t>(core::policy::kPieceBytes, bytes - at);
            if (Outcome o = dev_.copy_async(*copy_q_, bank(m.layer, slot_bank(m.layer, m.to)), dst + at, rams_[(size_t) m.layer], src + at, n); !o.ok) return refuse(o);
        }
        Carried c;
        c.move = m;
        if (Outcome o = dev_.record(*copy_q_, c.done); !o.ok) return refuse(o);
        carried_[(size_t) m.layer].push_back(std::move(c));
    }
    return {};
}

bool ExpertStream::ready(int layer) const {
    for (const Carried& c : carried_[(size_t) layer])
        if (!c.done->ready()) return false;
    return true;
}

Outcome ExpertStream::land(int layer) {
    Outcome first;
    for (Carried& c : carried_[(size_t) layer]) {
        Outcome o = c.done->wait_for(dev_.host_wait_bound_ns());
        if (o.ok && homes_.land(c.move)) continue;
        homes_.cancel(c.move);
        if (first.ok) first = o.ok ? Outcome{false, "land: the move was not the one reserved"} : Outcome{false, "land: expert " + std::to_string(c.move.expert) + " of layer " + std::to_string(layer) + ": " + o.why};
    }
    carried_[(size_t) layer].clear();   // the events go before anything else is queued
    return first;
}

Outcome ExpertStream::publish() {
    if (!gap_) return {false, "publish: no gap marked (call mark_gap first)"};
    if (publish_ev_) {   // the staging copy of the last publish is done before it is written again
        if (Outcome o = publish_ev_->wait_for(dev_.host_wait_bound_ns()); !o.ok) return o;
        publish_ev_.reset();
    }
    TableEntry* t = static_cast<TableEntry*>(staging_.ptr);
    for (int l = 0; l < homes_.n_layers(); ++l)
        for (int e = 0; e < homes_.n_expert(); ++e) {
            const Spot at = homes_.where(l, e);
            t[(size_t) l * homes_.n_expert() + (size_t) e] = at.where == Where::Card ? TableEntry{(uint32_t) (bank_first_[(size_t) l] + slot_bank(l, at.index)) + 1, 0, slot_offset(l, at.index)} : TableEntry{};
        }
    const uint64_t bytes = (uint64_t) homes_.n_layers() * homes_.n_expert() * sizeof(TableEntry);
    if (Outcome o = dev_.wait(*copy_q_, *gap_); !o.ok) return o;
    if (Outcome o = dev_.copy_async(*copy_q_, table_, 0, staging_, 0, bytes); !o.ok) return o;
    if (Outcome o = dev_.record(*copy_q_, publish_ev_); !o.ok) return o;
    return dev_.wait(dev_.queue(), *publish_ev_);
}

// ---- the experts copied ahead ----

// a free place, else the oldest one whose blob was read before the last gap (one still waiting for its routing is not taken, nor one read since: the gap does not cover that read)
int ExpertStream::ahead_pick() {
    int best = -1;
    for (int p = 0; p < (int) ahead_slot_.size(); ++p) {
        const AheadPlace& pl = ahead_slot_[(size_t) p];
        if (pl.layer < 0) return p;
        if (!pl.pending && pl.read_gap < gap_no_ && (best < 0 || pl.stamp < ahead_slot_[(size_t) best].stamp)) best = p;
    }
    return best;
}

struct ExpertStream::AheadPick {
    int place, expert;
};

// the experts to copy ahead, each with the place it takes; chosen first, so a refusal leaves nothing half queued
void ExpertStream::choose_ahead(int layer, const std::vector<int>& experts, std::vector<AheadPick>& picks) {
    for (int e : experts) {   // chosen first, so a refusal leaves nothing half queued
        if (e < 0 || e >= homes_.n_expert() || homes_.where(layer, e).where == Where::Card || ram_off(layer, e) == UINT64_MAX || homes_.blob_bytes(layer, e) == 0) continue;
        bool there = false;
        for (const AheadPlace& pl : ahead_slot_) there = there || (pl.layer == layer && pl.expert == e);
        for (const AheadPick& pk : picks) there = there || pk.expert == e;
        if (there) continue;
        const int p = ahead_pick();
        if (p < 0) break;
        AheadPlace& pl = ahead_slot_[(size_t) p];
        pl.done.reset();
        pl.layer = layer;
        pl.expert = e;
        pl.pending = true;
        pl.stamp = ++ahead_clock_;
        picks.push_back({p, e});
    }
}

// the copies behind the window's compute, a piece at a time, each place's event recorded after its last piece
Outcome ExpertStream::queue_ahead(int layer, const std::vector<AheadPick>& picks, int& queued) {
    const auto undo = [&](size_t from) {
        for (size_t j = from; j < picks.size(); ++j) ahead_slot_[(size_t) picks[j].place] = AheadPlace{};
    };
    if (Outcome o = dev_.wait(*copy_q_, *gap_); !o.ok) { undo(0); return o; }
    for (size_t i = 0; i < picks.size(); ++i) {
        const int e = picks[i].expert;
        const uint64_t bytes = homes_.blob_bytes(layer, e), src = ram_off(layer, e), dst = (uint64_t) picks[i].place * scratch_bytes_;
        for (uint64_t at = 0; at < bytes; at += core::policy::kPieceBytes) {
            const uint64_t n = std::min<uint64_t>(core::policy::kPieceBytes, bytes - at);
            if (Outcome o = dev_.copy_async(*copy_q_, ahead_, dst + at, rams_[(size_t) layer], src + at, n); !o.ok) { undo(i); return o; }
        }
        if (Outcome o = dev_.record(*copy_q_, ahead_slot_[(size_t) picks[i].place].done); !o.ok) { undo(i); return o; }
        ++queued;
        ++ahead_stats_.queued;
        ahead_stats_.bytes += bytes;
    }
    return {};
}


Outcome ExpertStream::carry_ahead(int layer, const std::vector<int>& experts, int& queued) {
    queued = 0;
    if (!gap_) return {false, "carry_ahead: no gap marked: a copy ahead must queue behind the window's compute (call mark_gap first)"};
    if (ahead_slot_.empty() || layer < 0 || layer >= homes_.n_layers()) return {};
    std::vector<AheadPick> picks;
    choose_ahead(layer, experts, picks);
    if (picks.empty()) return {};
    return queue_ahead(layer, picks, queued);
}

void ExpertStream::resolve_ahead(int layer, const int32_t* ids, int k) {
    for (AheadPlace& pl : ahead_slot_) {
        if (pl.layer != layer || !pl.pending) continue;
        bool routed = false;
        for (int i = 0; i < k; ++i) routed = routed || ids[i] == pl.expert;
        if (routed) continue;   // wanted: it stays until the lookup takes it
        ++ahead_stats_.wasted;
        pl = AheadPlace{};
    }
}

bool ExpertStream::ahead_ready(int layer, int expert) const {
    for (const AheadPlace& pl : ahead_slot_)
        if (pl.layer == layer && pl.expert == expert) return pl.done && pl.done->ready();
    return false;
}

Outcome ExpertStream::locate(int layer, int expert, Located& out) {
    for (size_t p = 0; p < ahead_slot_.size(); ++p) {
        AheadPlace& pl = ahead_slot_[p];
        if (pl.layer != layer || pl.expert != expert || !pl.done) continue;
        if (Outcome o = dev_.wait(dev_.queue(), *pl.done); !o.ok) return o;   // the compute queue waits for the copy; none is issued here
        pl.pending = false;
        pl.read_gap = gap_no_;
        pl.stamp = ++ahead_clock_;
        out = {ahead_, (uint64_t) p * scratch_bytes_, true};
        ++ahead_stats_.served;
        return {};
    }
    uint64_t at = 0;
    if (Outcome o = fetch(layer, expert, at); !o.ok) return o;   // not copied ahead: a copy now
    out = {scratch_, at, false};
    ++ahead_stats_.fetched;
    return {};
}

Outcome ExpertStream::fetch(int layer, int expert, uint64_t& scratch_offset) {
    if (fetch_ev_) return {false, "fetch: the scratch is still in use (release_fetch first)"};
    const uint64_t bytes = homes_.blob_bytes(layer, expert), src = ram_off(layer, expert);
    if (src == UINT64_MAX || bytes == 0) return {false, "fetch: expert " + std::to_string(expert) + " of layer " + std::to_string(layer) + " has no blob in RAM"};
    if (Outcome o = dev_.copy_async(*fetch_q_, scratch_, 0, rams_[(size_t) layer], src, bytes); !o.ok) return o;
    if (Outcome o = dev_.record(*fetch_q_, fetch_ev_); !o.ok) return o;
    scratch_offset = 0;
    return dev_.wait(dev_.queue(), *fetch_ev_);
}

Outcome ExpertStream::release_fetch() {
    if (!fetch_ev_) return {};
    Outcome o = fetch_ev_->wait_for(dev_.host_wait_bound_ns());
    if (o.ok) fetch_ev_.reset();   // else the copy may still run: the scratch stays in use, and a later release may ask again
    return o;
}

void ExpertStream::close() {
    if (!open_) return;
    open_ = false;
    for (auto& layer : carried_) layer.clear();
    gap_.reset();
    fetch_ev_.reset();
    publish_ev_.reset();
    ahead_slot_.clear();   // the events of the copies ahead
    // every buffer is freed after an event that covers the work on it has completed: one record per queue, waited for
    for (backend::Queue* q : {copy_q_.get(), fetch_q_.get(), &dev_.queue()}) {
        if (!q) continue;
        std::unique_ptr<Event> e;
        if (dev_.record(*q, e).ok) e->wait_for(dev_.host_wait_bound_ns());
    }
    copy_q_.reset();
    fetch_q_.reset();
    for (Buffer& b : banks_) if (b.id) dev_.free(b);
    for (HostBuffer& h : rams_) if (h.ptr) dev_.free_host(h);
    if (scratch_.id) dev_.free(scratch_);
    if (ahead_.id) dev_.free(ahead_);
    if (table_.id) dev_.free(table_);
    if (staging_.ptr) dev_.free_host(staging_);
}

Outcome stream_bandwidth(backend::Device& dev, const HostBuffer& src, uint64_t chunk, int iters, double& gib_per_s) {
    if (chunk == 0 || iters <= 0) return {false, "stream_bandwidth: a chunk and a count are needed"};
    if (chunk > src.bytes) return {false, "stream_bandwidth: the chunk of " + std::to_string(chunk) + " bytes is larger than the host buffer of " + std::to_string(src.bytes)};
    Buffer dst;
    if (Outcome o = dev.alloc(chunk, false, dst); !o.ok) return o;
    std::unique_ptr<backend::Queue> q;
    Outcome result = dev.make_queue(q, QueuePriority::Normal);
    if (result.ok) {
        std::unique_ptr<Event> done;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters && result.ok; ++i) result = dev.copy_async(*q, dst, 0, src, 0, chunk);
        if (result.ok) result = dev.record(*q, done);
        if (result.ok) result = done->wait_for(dev.host_wait_bound_ns());
        const double secs = std::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 1e-9);
        if (result.ok) gib_per_s = (double) chunk * (double) iters / secs / (double) (1ull << 30);
        done.reset();   // the event before its queue, the queue before the buffer it copied into
        q.reset();
    }
    dev.free(dst);
    return result;
}

}  // namespace basalt::offload
