// src/offload/expert_homes.cpp - the placement rules of the offload layer on integer slots (see expert_homes.hpp).
#include "basalt/offload/expert_homes.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::offload {

core::policy::Homes ExpertHomes::plan(const Budgets& b) {
    return core::policy::plan_homes(b.n_expert, b.card_slots, /*peer_slots=*/0, b.ram_slots, b.ram_cap);
}

ExpertHomes::ExpertHomes(const Spec& spec)
    : n_layers_(std::max(spec.n_layers, 0)),
      n_expert_(std::max(spec.n_expert, 0)),
      card_slots_(std::clamp(spec.card_slots, 0, std::max(spec.n_expert, 0))),
      homes_(spec.homes),
      admit_uses_(spec.admit_uses),
      window_(spec.promote_window) {
    const size_t n = (size_t) n_layers_ * n_expert_, s = (size_t) n_layers_ * card_slots_;
    res_.assign(n, -1);
    stamp_.assign(n, 0);
    last_miss_.assign(n, 0);
    incoming_.assign(n, 0);
    owner_.assign(s, -1);
    taken_.assign(s, 0);
    slot_cap_.assign(s, 0);
    ram_off_.assign(n, UINT64_MAX);
    ram_span_.assign((size_t) n_layers_, 0);
    if (admit_uses_ > 0) uses_.assign(n, 0);

    set_ranking(spec);
    plan_classes();
    seed_card();
    plan_ram_spans();
}

// the sizes and the ranking, each only when well formed
void ExpertHomes::set_ranking(const Spec& spec) {
    const size_t n = (size_t) n_layers_ * n_expert_;
    if (!spec.expert_bytes.empty()) {
        if (spec.expert_bytes.size() == n) bytes_ = spec.expert_bytes;
        else ok_ = false;
    }
    rank_.resize(n);
    rank_of_.resize(n);
    bool ranked = !spec.rank.empty();
    if (ranked && spec.rank.size() != n) ranked = ok_ = false;
    for (int l = 0; l < n_layers_ && ranked; ++l) {
        std::vector<uint8_t> seen((size_t) n_expert_, 0);
        for (int r = 0; r < n_expert_ && ranked; ++r) {
            const int32_t e = spec.rank[at(l, r)];
            ranked = e >= 0 && e < n_expert_ && !seen[(size_t) e];
            if (ranked) seen[(size_t) e] = 1;
        }
        if (!ranked) ok_ = false;
    }
    for (int l = 0; l < n_layers_; ++l)
        for (int r = 0; r < n_expert_; ++r) {
            const int32_t e = ranked ? spec.rank[at(l, r)] : r;
            rank_[at(l, r)] = e;
            rank_of_[at(l, e)] = r;
        }

}

// each layer's slots in classes, smallest capacity first: slot s takes the capacity of its class
void ExpertHomes::plan_classes() {
    classes_.resize((size_t) n_layers_);
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<uint64_t> row((size_t) n_expert_, 0);
        std::vector<int32_t> order((size_t) n_expert_);
        for (int e = 0; e < n_expert_; ++e) row[(size_t) e] = bytes_of(l, e);
        for (int r = 0; r < n_expert_; ++r) order[(size_t) r] = rank_[at(l, r)];
        classes_[(size_t) l] = plan_layer_classes(row, order, card_slots_);
        int slot = 0;
        for (const SlotClass& c : classes_[(size_t) l])
            for (int64_t i = 0; i < c.count; ++i) slot_cap_[slot_at(l, slot++)] = c.cap;
    }

}

// the card starts holding the hottest experts, the hottest the oldest stamp, each in the smallest free slot that holds it
void ExpertHomes::seed_card() {
    for (int l = 0; l < n_layers_; ++l)
        for (int r = 0; r < card_slots_; ++r) {
            const int e = rank_[at(l, r)];
            for (int sl = 0; sl < card_slots_; ++sl)
                if (owner_[slot_at(l, sl)] < 0 && slot_cap_[slot_at(l, sl)] >= bytes_of(l, e)) {
                    res_[at(l, e)] = sl;
                    owner_[slot_at(l, sl)] = e;
                    stamp_[at(l, e)] = (uint64_t) r;
                    break;
                }
        }
    tick_ = (uint64_t) card_slots_;   // the seeding's own stamps: only their order matters

}

// the RAM span: exact sizes one after another when the file holds nothing, else a stride of the largest blob per place
void ExpertHomes::plan_ram_spans() {
    for (int l = 0; l < n_layers_; ++l) {
        uint64_t most = 0, off = 0;
        for (int e = 0; e < n_expert_; ++e) most = std::max(most, bytes_of(l, e));
        const bool compact = homes_.file == 0 && !bytes_.empty();
        for (int e = 0; e < n_expert_; ++e) {
            const Spot b = backing(l, e);
            if (b.where != Where::Ram) continue;
            if (compact) {
                ram_off_[at(l, e)] = off;
                off += bytes_of(l, e);
            } else {
                ram_off_[at(l, e)] = (uint64_t) b.index * most;
            }
        }
        ram_span_[(size_t) l] = compact ? off : (uint64_t) std::max(homes_.ram, 0) * most;
    }
}

void ExpertHomes::begin_token(int n) {
    const uint64_t t = (uint64_t) std::max(n, 1);
    if (!uses_.empty() && core::policy::use_half_life(token_, t))
        for (uint16_t& u : uses_) u >>= 1;
    token_ += t;
}

Spot ExpertHomes::backing(int layer, int expert) const {
    // an expert off the card is in RAM or the file; the file holds every blob, so a home the card gave up goes back there
    const int copies = card_slots_, rank = rank_of_[at(layer, expert)];
    switch (core::policy::place_of_rank(homes_, copies, rank)) {
        case core::policy::Place::Ram: return {Where::Ram, rank - homes_.main};
        default: return {Where::File, 0};
    }
}

Spot ExpertHomes::where(int layer, int expert) const {
    const int s = res_[at(layer, expert)];
    return s >= 0 ? Spot{Where::Card, s} : backing(layer, expert);
}

bool ExpertHomes::lookup(int layer, const int32_t* ids, int k, Lookup& lk) {
    lk.hits.clear();
    if (layer < 0 || layer >= n_layers_) return false;
    for (int i = 0; i < k; ++i)
        if (ids[i] < 0 || ids[i] >= n_expert_) return false;
    lk.tick = ++tick_;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        const size_t idx = at(layer, e);
        Lookup::Hit h;
        h.expert = e;
        h.at = where(layer, e);
        ++report_.lookups;
        if (h.at.where == Where::Card) {
            ++report_.card_hits;
        } else {
            h.again = admit_uses_ > 0 ? core::policy::count_use(uses_[idx], admit_uses_)
                                      : core::policy::repeat_miss(last_miss_[idx], token_, window_);
            last_miss_[idx] = token_ + 1;
            ++(h.at.where == Where::Ram ? report_.ram_hits : report_.file_hits);
        }
        lk.hits.push_back(h);
    }
    return true;
}

void ExpertHomes::stamp(int layer, const Lookup& lk) {
    for (const Lookup::Hit& h : lk.hits) stamp_[at(layer, h.expert)] = lk.tick;
}

Moves ExpertHomes::promote(int layer, const Lookup& lk) {
    Moves out;
    for (const Lookup::Hit& h : lk.hits) {
        if (h.at.where == Where::Card || !h.again || incoming_[at(layer, h.expert)]) continue;
        // the slot whose expert was used longest ago, never one this lookup uses or one already promised
        int victim = -1;
        for (int s = 0; s < card_slots_; ++s) {
            const int o = owner_[slot_at(layer, s)];
            if (taken_[slot_at(layer, s)] || slot_cap_[slot_at(layer, s)] < bytes_of(layer, h.expert)) continue;
            if (o >= 0 && stamp_[at(layer, o)] == lk.tick) continue;
            if (victim < 0) {
                victim = s;
                continue;
            }
            const int vo = owner_[slot_at(layer, victim)];
            const uint64_t sv = vo >= 0 ? stamp_[at(layer, vo)] : 0, ss = o >= 0 ? stamp_[at(layer, o)] : 0;
            if (vo >= 0 && (o < 0 || core::policy::yields_before(0, ss, 0, sv))) victim = s;
        }
        if (victim < 0) continue;
        Move m;
        m.layer = layer;
        m.expert = h.expert;
        m.from = h.at;
        m.to = victim;
        m.evicts = owner_[slot_at(layer, victim)];
        taken_[slot_at(layer, victim)] = 1;
        incoming_[at(layer, h.expert)] = 1;
        out.push_back(m);
    }
    return out;
}

bool ExpertHomes::land(const Move& m) {
    if (m.layer < 0 || m.layer >= n_layers_ || m.to < 0 || m.to >= card_slots_) return false;
    if (m.expert < 0 || m.expert >= n_expert_ || slot_cap_[slot_at(m.layer, m.to)] < bytes_of(m.layer, m.expert)) return false;
    if (!taken_[slot_at(m.layer, m.to)] || !incoming_[at(m.layer, m.expert)]) return false;
    if (m.evicts >= 0) res_[at(m.layer, m.evicts)] = -1;
    res_[at(m.layer, m.expert)] = m.to;
    owner_[slot_at(m.layer, m.to)] = m.expert;
    taken_[slot_at(m.layer, m.to)] = 0;
    incoming_[at(m.layer, m.expert)] = 0;
    ++report_.promotions;
    return true;
}

bool ExpertHomes::cancel(const Move& m) {
    if (m.layer < 0 || m.layer >= n_layers_ || m.to < 0 || m.to >= card_slots_) return false;
    if (m.expert < 0 || m.expert >= n_expert_ || !taken_[slot_at(m.layer, m.to)] || !incoming_[at(m.layer, m.expert)]) return false;
    taken_[slot_at(m.layer, m.to)] = 0;
    incoming_[at(m.layer, m.expert)] = 0;
    return true;
}

}  // namespace basalt::offload
