// src/offload/layer_ring.cpp - the layer ring (see layer_ring.hpp).
#include "basalt/offload/layer_ring.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace basalt::offload {

using backend::Buffer;
using backend::Event;
using backend::HostBuffer;
using backend::Outcome;
using backend::Queue;

namespace {

std::string num(uint64_t v) { return std::to_string(v); }
std::string mib_text(uint64_t bytes) {
    char b[48];
    constexpr uint64_t kMiB = 1ull << 20;
    if (bytes < kMiB && bytes % kMiB != 0) std::snprintf(b, sizeof b, "%.1f KiB", (double) bytes / 1024.0);
    else if (bytes % kMiB == 0) std::snprintf(b, sizeof b, "%llu MiB", (unsigned long long) (bytes / kMiB));
    else std::snprintf(b, sizeof b, "%.1f MiB", (double) bytes / (double) kMiB);
    return b;
}

uint64_t sum_range(const std::vector<uint64_t>& v, int from, int to) {
    uint64_t s = 0;
    for (int i = from; i < to; ++i) s += v[(size_t) i];
    return s;
}
uint64_t widest_from(const std::vector<uint64_t>& v, int from) {
    uint64_t m = 0;
    for (size_t i = (size_t) from; i < v.size(); ++i) m = std::max(m, v[i]);
    return m;
}

}  // namespace

namespace {

// the geometry of a plan: the layers' bytes, the options, and what k resident layers and the slots behind them take
struct RingGeometry {
    const std::vector<uint64_t>& layer_bytes;
    const LayerRingOptions& opt;
    int L;
    uint64_t total;
    int slots_at(int k) const { return std::min(opt.slots, L - k); }
    uint64_t slot_at(int k) const { return opt.slot_bytes ? opt.slot_bytes : widest_from(layer_bytes, k); }
    uint64_t need(int k) const { return k >= L ? sum_range(layer_bytes, 0, L) : sum_range(layer_bytes, 0, k) + (uint64_t) slots_at(k) * slot_at(k); }
};

// how many layers stay resident: as asked (refused when the budget cannot hold them), all of them, or the most the budget holds beside a ring (down to a ring of fewer slots)
Outcome choose_resident(const RingGeometry& g, LayerRingPlan& p, int& K) {
    const LayerRingOptions& opt = g.opt;
    const std::vector<uint64_t>& layer_bytes = g.layer_bytes;
    const int L = g.L;
    const uint64_t total = g.total;
    const auto slots_at = [&](int k) { return g.slots_at(k); };
    const auto slot_at = [&](int k) { return g.slot_at(k); };
    const auto need = [&](int k) { return g.need(k); };
    K = -1;
    if (opt.resident_layers >= 0) {
        K = std::min(opt.resident_layers, L);
        if (opt.budget_bytes != 0 && need(K) > opt.budget_bytes)
            return {false, "layer ring: the first " + std::to_string(K) + " layers are " + num(sum_range(layer_bytes, 0, K)) + " B and with " +
                               std::to_string(slots_at(K)) + " slots of " + num(slot_at(K)) + " B they need " + num(need(K)) + " B, the budget is " + num(opt.budget_bytes) + " B"};
    } else if (opt.budget_bytes == 0 || total <= opt.budget_bytes) {
        K = L;
    } else {
        for (int k = L - 1; k >= 0; --k)
            if (need(k) <= opt.budget_bytes) { K = k; break; }
        if (K < 0) {   // not even the wanted slots: as many slots as the budget holds, down to one
            const uint64_t slot = slot_at(0);
            const uint64_t fit = slot ? opt.budget_bytes / slot : 0;
            if (fit < 1) return {false, "layer ring: one ring slot is " + num(slot) + " B and the budget is " + num(opt.budget_bytes) + " B"};
            K = 0;
            p.slots = (int) std::min<uint64_t>((uint64_t) slots_at(0), fit);
        }
    }
    return {};
}

}  // namespace

Outcome plan_layer_ring(const std::vector<uint64_t>& layer_bytes, const LayerRingOptions& opt, uint64_t host_visible, LayerRingPlan& out) {
    const int L = (int) layer_bytes.size();
    if (L == 0) return {false, "layer ring: no layers"};
    if (opt.slots < 1) return {false, "layer ring: slots must be at least 1 (asked for " + std::to_string(opt.slots) + ")"};
    for (int l = 0; l < L; ++l)
        if (layer_bytes[(size_t) l] == 0) return {false, "layer ring: layer " + std::to_string(l) + " has no bytes"};
    LayerRingPlan p;
    p.n_layers = L;
    const RingGeometry g{layer_bytes, opt, L, sum_range(layer_bytes, 0, L)};
    int K = -1;
    if (Outcome o = choose_resident(g, p, K); !o.ok) return o;
    p.resident = K;
    if (K < L) {
        if (p.slots == 0) p.slots = g.slots_at(K);
        p.slot_bytes = g.slot_at(K);
        for (int l = K; l < L; ++l)
            if (layer_bytes[(size_t) l] > p.slot_bytes)
                return {false, "layer ring: layer " + std::to_string(l) + " is " + num(layer_bytes[(size_t) l]) + " B, a ring slot holds " + num(p.slot_bytes) + " B"};
    }
    p.resident_bytes = sum_range(layer_bytes, 0, K);
    p.ring_bytes = (uint64_t) p.slots * p.slot_bytes;
    p.streamed_bytes_per_pass = sum_range(layer_bytes, K, L);
    if (p.slots == 0) {
        p.why_not_direct = "nothing is streamed";
    } else if (opt.direct == RingDirect::Off) {
        p.why_not_direct = "turned off";
    } else if (host_visible == 0) {
        p.why_not_direct = "the device reports no host-visible device-local memory";
    } else if (host_visible < p.ring_bytes) {
        p.why_not_direct = "the ring needs " + num(p.ring_bytes) + " B of host-visible device memory, the device offers " + num(host_visible);
    } else {
        p.direct = true;
    }
    if (opt.direct == RingDirect::On && !p.direct) return {false, "layer ring: direct writes were asked for but " + p.why_not_direct};
    out = p;
    return {};
}

RingCeiling ring_ceiling(const LayerRingPlan& plan, double bus, bool ci, bool measured) {
    RingCeiling c;
    c.bus_bytes_per_s = bus;
    c.streamed_bytes_per_pass = (double) plan.streamed_bytes_per_pass;
    c.ci_stand_in = ci;
    c.measured = measured;
    if (plan.streamed_bytes_per_pass == 0) c.tokens_per_s = std::numeric_limits<double>::infinity();
    else if (bus > 0) c.tokens_per_s = bus / c.streamed_bytes_per_pass;
    return c;
}

std::string ring_report(const LayerRingPlan& p, const RingCeiling& c) {
    char b[64];
    std::string s = "layer ring: ";
    if (p.slots == 0) return s + "all " + std::to_string(p.n_layers) + " layers resident (" + mib_text(p.resident_bytes) + "), no streaming";
    s += std::to_string(p.resident) + " of " + std::to_string(p.n_layers) + " layers resident (" + mib_text(p.resident_bytes) + "), " + std::to_string(p.slots) +
         " ring slots of " + mib_text(p.slot_bytes) + (p.direct ? " written by the host into host-visible device memory" : "") + ", streaming " +
         mib_text(p.streamed_bytes_per_pass) + " a token";
    if (c.bus_bytes_per_s <= 0) return s + ": no bandwidth figure, so no ceiling";
    std::snprintf(b, sizeof b, "%.1f GiB/s", c.bus_bytes_per_s / (1024.0 * 1024.0 * 1024.0));
    s += std::string(" over a bus of ") + b + (c.measured ? " (measured" : " (assumed");
    if (c.ci_stand_in) s += "; CI stand-in: a software device's copy, not a bus";
    std::snprintf(b, sizeof b, "%.1f", c.tokens_per_s);
    s += std::string("): bus ceiling ") + b + " tokens/s (the bus alone: never a speed)";
    return s;
}

Outcome measure_bus(backend::Device& dev, uint64_t bytes, int repeats, double& bytes_per_s) {
    if (bytes == 0 || repeats < 1) return {false, "measure_bus: bytes and repeats must be positive"};
    HostBuffer h;
    Buffer d;
    std::unique_ptr<Queue> q;
    std::unique_ptr<Event> ev;
    Outcome o = dev.alloc_host(bytes, h);
    if (o.ok) o = dev.alloc(bytes, false, d);
    if (o.ok) o = dev.make_queue(q);
    auto done = [&](Outcome r) {
        dev.sync();
        ev.reset();
        if (d.id) dev.free(d);
        if (h.ptr) dev.free_host(h);
        q.reset();
        return r;
    };
    if (!o.ok) return done(o);
    std::memset(h.ptr, 1, (size_t) bytes);
    o = dev.copy_async(*q, d, 0, h, 0, bytes);   // the first copy pays for the driver's lazy setup; not timed
    if (o.ok) o = dev.record(*q, ev);
    if (o.ok) o = ev->wait();
    if (!o.ok) return done(o);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats && o.ok; ++i) o = dev.copy_async(*q, d, 0, h, 0, bytes);
    std::unique_ptr<Event> last;
    if (o.ok) o = dev.record(*q, last);
    if (o.ok) o = last->wait();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    last.reset();
    if (!o.ok) return done(o);
    bytes_per_s = s > 0 ? (double) bytes * repeats / s : 0;
    return done({});
}

// ------------------------------------------------------------------------------------------------------------------------------ the ring

struct LayerRing::Impl {
    struct Slot {
        Buffer buf;
        HostBuffer staging;
        std::shared_ptr<Event> release_ev;   // recorded on the compute queue by the release of the layer that last used the slot
        std::shared_ptr<Event> landed_ev;    // the copy that last filled it (its staging may be refilled once it has landed)
        bool busy = false;
    };

    explicit Impl(backend::Device& d) : dev(d) {}
    ~Impl() {
        dev.sync();
        retired.clear();
        for (Slot& s : slots) {
            s.release_ev.reset();
            s.landed_ev.reset();
        }
        landed.clear();
        copy_q.reset();
        for (Slot& s : slots) {
            if (s.buf.id) dev.free(s.buf);
            if (s.staging.ptr) dev.free_host(s.staging);
        }
        for (Buffer& b : resident) dev.free(b);
    }

    backend::Device& dev;
    LayerSource* src = nullptr;
    LayerRingOptions opt;
    LayerRingPlan plan;
    std::vector<uint64_t> bytes;
    std::vector<Buffer> resident;
    std::vector<Slot> slots;
    std::vector<std::shared_ptr<Event>> landed;   // per layer: the copy of its latest issue
    std::vector<uint64_t> issued_count, acquired_count;
    std::vector<int> slot_of;
    std::vector<std::shared_ptr<Event>> retired;
    std::unique_ptr<Queue> copy_q;
    RingCounters counters;
    uint64_t seq = 0;                // copies issued so far (streamed ones)
    int next_acquire = 0;
    int acquired = -1;
    bool open = false;

    int streamed() const { return plan.n_layers - plan.resident; }
    void retire(std::shared_ptr<Event>& e) {
        if (e) retired.push_back(std::move(e));
    }
    void collect() {
        retired.erase(std::remove_if(retired.begin(), retired.end(), [](const std::shared_ptr<Event>& e) { return e->ready(); }), retired.end());
    }
    Outcome wait_host(Event& e, const char* what) {
        ++counters.host_waits;
        Outcome o = e.wait_for(dev.host_wait_bound_ns());
        if (!o.ok) return {false, std::string("layer ring: ") + what + ": " + o.why};
        return {};
    }

    // The next copy: layer K + seq % S into slot seq % N. `block`: wait for the slot to be free on the host; false: return `false` in `issued`
    // instead of waiting (an opportunistic prefetch).
    // the slot is written by the host straight into the device-visible memory (once the last compute on it has finished); `go` goes false when the host would have to block and may not
    Outcome issue_direct(int layer, Slot& slot, bool block, uint64_t n, bool pinned, const HostBuffer& pin, uint64_t off, bool& go) {
        if (slot.release_ev && opt.fault != RingFault::SkipComputeWait) {
            if (!slot.release_ev->ready()) {
                if (!block) { go = false; return {}; }
                Outcome w = wait_host(*slot.release_ev, "waiting for a slot's last compute");
                if (!w.ok) return w;
            }
            ++counters.compute_waits;
        }
        uint8_t* dst = static_cast<uint8_t*>(slot.buf.host);
        if (pinned) std::memcpy(dst, static_cast<const uint8_t*>(pin.ptr) + off, (size_t) n);
        else {
            ++counters.fills;
            Outcome f = src->fill(layer, dst, n);
            if (!f.ok) return {false, "layer ring: layer " + std::to_string(layer) + ": " + f.why};
        }
        ++counters.direct_writes;
        return {};
    }

    // the slot is filled through its staging and a copy on the copy queue; `go` goes false when the host would have to block and may not
    Outcome issue_copy(int layer, Slot& slot, bool block, uint64_t n, bool pinned, HostBuffer pin, uint64_t off, bool& go) {
        if (!pinned) {   // the staging of this slot is free once the copy it fed has landed
            if (slot.landed_ev && !slot.landed_ev->ready()) {
                if (!block) { go = false; return {}; }
                Outcome w = wait_host(*slot.landed_ev, "waiting for a slot's staging");
                if (!w.ok) return w;
            }
            ++counters.fills;
            Outcome f = src->fill(layer, static_cast<uint8_t*>(slot.staging.ptr), n);
            if (!f.ok) return {false, "layer ring: layer " + std::to_string(layer) + ": " + f.why};
            pin = slot.staging;
            off = 0;
        }
        if (slot.release_ev && opt.fault != RingFault::SkipComputeWait) {
            Outcome w = dev.wait(*copy_q, *slot.release_ev);
            if (!w.ok) return w;
            ++counters.compute_waits;
        }
        Outcome c = dev.copy_async(*copy_q, slot.buf, 0, pin, off, n);
        if (!c.ok) return c;
        ++counters.copies;
        std::unique_ptr<Event> ev;
        c = dev.record(*copy_q, ev);
        if (!c.ok) return c;
        retire(landed[(size_t) layer]);
        landed[(size_t) layer] = std::move(ev);
        slot.landed_ev = landed[(size_t) layer];
        return {};
    }

    Outcome issue(bool block, bool& issued) {
        issued = false;
        const int S = streamed();
        const int layer = plan.resident + (int) (seq % (uint64_t) S);
        const size_t s = (size_t) (seq % (uint64_t) plan.slots);
        Slot& slot = slots[s];
        if (slot.busy) {
            if (block) return {false, "layer ring: the slot layer " + std::to_string(layer) + " needs is held by an unreleased layer"};
            return {};
        }
        const uint64_t n = bytes[(size_t) layer];
        HostBuffer pin;
        uint64_t off = 0;
        const bool pinned = src->pinned(layer, pin, off);
        bool go = true;
        const Outcome r = plan.direct ? issue_direct(layer, slot, block, n, pinned, pin, off, go) : issue_copy(layer, slot, block, n, pinned, pin, off, go);
        if (!r.ok || !go) return r;
        slot.busy = true;
        slot_of[(size_t) layer] = (int) s;
        ++issued_count[(size_t) layer];
        ++seq;
        issued = true;
        return {};
    }

    // every layer has a way in: pinned memory, or a source that fills
    Outcome check_sources(const std::vector<uint64_t>& layer_bytes, LayerSource& src) {
        const int L = plan.n_layers;
        for (int l = 0; l < L; ++l) {
            HostBuffer h;
            uint64_t off = 0;
            if (src.pinned(l, h, off) && (h.ptr == nullptr || off + layer_bytes[(size_t) l] > h.bytes))
                return {false, "layer ring: layer " + std::to_string(l) + " is " + num(layer_bytes[(size_t) l]) + " B and its pinned buffer holds " + num(h.bytes > off ? h.bytes - off : 0) + " B past its offset"};
        }
        return {};
    }

    // the resident prefix: loaded once, waited for
    Outcome load_resident(const std::vector<uint64_t>& layer_bytes, LayerSource& src) {
        Outcome o;
        const int K = plan.resident;
        HostBuffer temp;
        uint64_t temp_bytes = 0;
        for (int l = 0; l < K && o.ok; ++l) {
            Buffer b;
            o = dev.alloc(layer_bytes[(size_t) l], false, b);
            if (!o.ok) { if (temp.ptr) dev.free_host(temp); return {false, "layer ring: resident layer " + std::to_string(l) + ": " + o.why}; }
            resident.push_back(b);
            HostBuffer pin;
            uint64_t off = 0;
            if (!src.pinned(l, pin, off)) {
                if (layer_bytes[(size_t) l] > temp_bytes) {
                    if (temp.ptr) dev.free_host(temp);
                    temp = {};
                    o = dev.alloc_host(layer_bytes[(size_t) l], temp);
                    if (!o.ok) return o;
                    temp_bytes = layer_bytes[(size_t) l];
                }
                ++counters.fills;
                o = src.fill(l, static_cast<uint8_t*>(temp.ptr), layer_bytes[(size_t) l]);
                if (!o.ok) { if (temp.ptr) dev.free_host(temp); return {false, "layer ring: layer " + std::to_string(l) + ": " + o.why}; }
                pin = temp;
                off = 0;
            }
            o = dev.copy_async(*copy_q, b, 0, pin, off, layer_bytes[(size_t) l]);
            std::unique_ptr<Event> ev;
            if (o.ok) o = dev.record(*copy_q, ev);
            if (o.ok) o = ev->wait_for(dev.host_wait_bound_ns());
            if (!o.ok) { dev.sync(); if (temp.ptr) dev.free_host(temp); return {false, "layer ring: loading layer " + std::to_string(l) + ": " + o.why}; }
            ++counters.copies;
        }
        if (temp.ptr) dev.free_host(temp);
        return {};
    }

    // the ring: the slots on the device, and their staging unless the host writes straight into them
    Outcome make_ring(const LayerRingOptions& opt) {
        Outcome o;
        slots.resize((size_t) plan.slots);
        for (Impl::Slot& s : slots) {
            o = dev.alloc(plan.slot_bytes, plan.direct, s.buf);
            if (!o.ok) return {false, "layer ring: a ring slot of " + num(plan.slot_bytes) + " B: " + o.why};
            if (plan.direct && s.buf.host == nullptr) {
                if (opt.direct == RingDirect::On) return {false, "layer ring: the device gave a host-visible slot with no mapping"};
                plan.direct = false;
                plan.why_not_direct = "the device gave a host-visible slot with no mapping";
            }
        }
        if (!plan.direct)
            for (Impl::Slot& s : slots) {
            o = dev.alloc_host(plan.slot_bytes, s.staging);
            if (!o.ok) return {false, "layer ring: staging of " + num(plan.slot_bytes) + " B: " + o.why};
        }
        return {};
    }

    // prefetch as far as the slots allow, without blocking the host
    Outcome prefetch() {
        if (plan.slots == 0) return {};
        for (int i = 0; i < plan.slots; ++i) {
            bool issued = false;
            Outcome o = issue(false, issued);
            if (!o.ok) return o;
            if (!issued) break;
        }
        return {};
    }
};

LayerRing::LayerRing(backend::Device& dev) : impl_(new Impl(dev)) {}
LayerRing::~LayerRing() = default;
const LayerRingPlan& LayerRing::plan() const { return impl_->plan; }
bool LayerRing::is_open() const { return impl_->open; }
RingCounters LayerRing::counters() const { return impl_->counters; }
void LayerRing::collect() { impl_->collect(); }

Outcome LayerRing::open(const std::vector<uint64_t>& layer_bytes, LayerSource& src, const LayerRingOptions& opt) {
    Impl& m = *impl_;
    if (m.open) return {false, "layer ring: already open"};
    Outcome o = plan_layer_ring(layer_bytes, opt, m.dev.desc().caps.host_visible_device_bytes, m.plan);
    if (!o.ok) return o;
    m.src = &src;
    m.opt = opt;
    m.bytes = layer_bytes;
    const int L = m.plan.n_layers;
    if (Outcome c = m.check_sources(layer_bytes, src); !c.ok) return c;
    o = m.dev.make_queue(m.copy_q, backend::QueuePriority::High);
    if (!o.ok) return o;
    m.landed.resize((size_t) L);
    m.issued_count.assign((size_t) L, 0);
    m.acquired_count.assign((size_t) L, 0);
    m.slot_of.assign((size_t) L, -1);
    if (Outcome c = m.load_resident(layer_bytes, src); !c.ok) return c;
    if (Outcome c = m.make_ring(opt); !c.ok) return c;
    m.open = true;
    return m.prefetch();
}

Outcome LayerRing::acquire(int layer, Buffer& weights) {
    Impl& m = *impl_;
    if (!m.open) return {false, "layer ring: not open"};
    if (layer < 0 || layer >= m.plan.n_layers) return {false, "layer ring: no layer " + std::to_string(layer) + " (the stack has " + std::to_string(m.plan.n_layers) + ")"};
    if (m.acquired >= 0) return {false, "layer ring: layer " + std::to_string(m.acquired) + " is acquired and not released"};
    if (layer != m.next_acquire) return {false, "layer ring: layers are taken in order: layer " + std::to_string(m.next_acquire) + " is next, not " + std::to_string(layer)};
    if (layer < m.plan.resident) {
        weights = m.resident[(size_t) layer];
        m.acquired = layer;
        return {};
    }
    while (m.issued_count[(size_t) layer] <= m.acquired_count[(size_t) layer]) {
        bool issued = false;
        Outcome o = m.issue(true, issued);
        if (!o.ok) return o;
    }
    const int s = m.slot_of[(size_t) layer];
    if (!m.plan.direct && m.opt.fault != RingFault::SkipLandedWait) {
        Outcome o = m.dev.wait(m.dev.queue(), *m.landed[(size_t) layer]);
        if (!o.ok) return o;
        ++m.counters.landed_waits;
    }
    weights = m.slots[(size_t) s].buf;
    m.acquired = layer;
    return {};
}

Outcome LayerRing::release(int layer) {
    Impl& m = *impl_;
    if (!m.open) return {false, "layer ring: not open"};
    if (m.acquired != layer) return {false, "layer ring: layer " + std::to_string(layer) + " is not the acquired layer"};
    m.acquired = -1;
    m.next_acquire = (layer + 1) % m.plan.n_layers;
    if (layer >= m.plan.resident) {
        Impl::Slot& slot = m.slots[(size_t) m.slot_of[(size_t) layer]];
        std::unique_ptr<Event> ev;
        Outcome o = m.dev.record(m.dev.queue(), ev);
        if (!o.ok) return o;
        m.retire(slot.release_ev);
        slot.release_ev = std::move(ev);
        slot.busy = false;
        ++m.acquired_count[(size_t) layer];
        m.collect();
        return m.prefetch();
    }
    return {};
}

}  // namespace basalt::offload
