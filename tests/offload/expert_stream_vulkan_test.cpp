// tests/offload/expert_stream_vulkan_test.cpp - ExpertStream on a real Vulkan device (lavapipe in the host build): the scenarios of
// expert_stream_test with the bytes, the order and the failures coming from the device. A promotion held behind the window's gap
// stays unlanded until the compute queue passes the gap; a fetch lands in the scratch; the table holds the (bank, offset) pairs; a
// submit that fails cancels its reservations; a lost device fails the landing and cancels it; and the whole run frees nothing under
// queued work (the lifetime check of the device stays at zero). A fault is injected here by replacing vkQueueSubmit in the device's
// API table, which fails a submit the way a lost device does; a failure of one copy among many, with the rest still running, only
// the recording device (expert_stream_test) can make.
#include "basalt/offload/expert_stream.hpp"
#include "basalt/platform/clock.hpp"
#include "vulkan_test.hpp"

#include <thread>

using namespace vkt;
using basalt::offload::ExpertHomes;
using basalt::offload::ExpertStream;
using basalt::offload::Moves;
using basalt::offload::Where;

namespace {

constexpr int kLayers = 2, kExperts = 8, kSlots = 2;
constexpr uint64_t kBlob = 3ull << 20;

VkResult submit_lost(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) { return VK_ERROR_DEVICE_LOST; }

basalt::offload::Spec make_spec() {
    basalt::offload::Spec spec;
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.card_slots = kSlots;
    spec.homes = ExpertHomes::plan(basalt::offload::Budgets::all_in_ram(kExperts, kSlots));
    spec.expert_bytes.assign((size_t) kLayers * kExperts, kBlob);
    return spec;
}

void pattern(uint8_t* p, int layer, int expert) {
    for (uint64_t i = 0; i < kBlob; ++i) p[i] = (uint8_t) (layer * 37 + expert * 11 + i * 7 + (i >> 12));
}

Moves one_promotion(ExpertHomes& h) {
    const int32_t id = 5;
    basalt::offload::Lookup lk;
    h.begin_token(1);
    h.lookup(0, &id, 1, lk);
    h.stamp(0, lk);
    h.promote(0, lk);
    h.begin_token(2);
    h.lookup(0, &id, 1, lk);
    h.stamp(0, lk);
    return h.promote(0, lk);
}

bool same(const std::vector<uint8_t>& a, int layer, int expert) {
    std::vector<uint8_t> want(kBlob);
    pattern(want.data(), layer, expert);
    return a.size() == want.size() && std::memcmp(a.data(), want.data(), a.size()) == 0;
}

void promotion_behind_the_gap() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    {
        ExpertHomes homes(make_spec());
        ExpertStream stream(dev, homes);
        CHECK_MSG(stream.open().ok, "open");
        for (int l = 0; l < kLayers; ++l)
            for (int x = 0; x < kExperts; ++x) pattern(stream.ram_ptr(l, x), l, x);
        const Moves mv = one_promotion(homes);
        CHECK(mv.size() == 1);
        if (mv.size() != 1) return;
        CHECK(!stream.carry(mv).ok);   // no gap yet
        // the compute queue is held by an event only the host completes; the gap is behind it, so the copy must be too
        std::unique_ptr<Event> gate;
        CHECK(dev.signal_from_host(dev.queue(), gate).ok);
        CHECK(stream.mark_gap().ok);
        CHECK(stream.carry(mv).ok);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(!stream.ready(0));   // the copy has not run: the gap has not been reached
        CHECK(gate->fire().ok);
        CHECK(stream.land(0).ok);
        CHECK(homes.where(0, 5) == (basalt::offload::Spot{Where::Card, mv[0].to}));
        std::vector<uint8_t> back(kBlob);
        CHECK(dev.download(stream.bank(0), stream.slot_offset(0, mv[0].to), back.data(), kBlob, dev.queue()).ok);
        CHECK(same(back, 0, 5));
        // the table
        CHECK(stream.publish().ok);
        CHECK(dev.sync().ok);
        std::vector<basalt::offload::TableEntry> t((size_t) kLayers * kExperts);
        CHECK(dev.download(stream.table(), 0, t.data(), t.size() * sizeof(basalt::offload::TableEntry), dev.queue()).ok);
        for (int l = 0; l < kLayers; ++l)
            for (int x = 0; x < kExperts; ++x) {
                const basalt::offload::Spot at = homes.where(l, x);
                const basalt::offload::TableEntry& te = t[(size_t) l * kExperts + x];
                if (at.where == Where::Card) CHECK(te.bank == (uint32_t) l + 1 && te.offset == stream.slot_offset(l, at.index));
                else CHECK(te.bank == 0 && te.offset == 0);
            }
        // a fetch
        uint64_t at = 99;
        CHECK(stream.fetch(1, 6, at).ok);
        CHECK(!stream.fetch(1, 7, at).ok);
        std::unique_ptr<Event> seen;
        CHECK(dev.record(dev.queue(), seen).ok && seen && seen->wait().ok);
        std::vector<uint8_t> fetched(kBlob);
        CHECK(dev.download(stream.scratch(), at, fetched.data(), kBlob, dev.queue()).ok);
        CHECK(same(fetched, 1, 6));
        CHECK(stream.release_fetch().ok);
        seen.reset();
        gate.reset();
    }
    CHECK_MSG(dev.lifetime_breaches() == 0, "the stream freed under queued work: %s", dev.last_lifetime_breach().c_str());
}

void failures(int which) {
    if (which == 0 || which == 1) {   // a submit that fails while the moves are being queued cancels the reservations
        Env e;
        open_or_skip(e);
        VulkanDevice& dev = *e.dev;
        ExpertHomes homes(make_spec());
        ExpertStream stream(dev, homes);
        CHECK(stream.open().ok);
        const Moves mv = one_promotion(homes);
        CHECK(mv.size() == 1);
        CHECK(stream.mark_gap().ok);
        dev.api().QueueSubmit = submit_lost;
        const Outcome o = stream.carry(mv);
        CHECK(!o.ok && has(o.why, "VK_ERROR_DEVICE_LOST"));
        CHECK(homes.where(0, 5).where == Where::Ram);
        CHECK(!homes.promote(0, [&] { basalt::offload::Lookup lk; const int32_t id = 5; homes.begin_token(1); homes.lookup(0, &id, 1, lk); homes.stamp(0, lk); return lk; }()).empty());   // free to be promoted again
    }
    if (which == 0 || which == 2) {   // a device lost after the copies are queued: land says so, lands nothing, cancels
        Env e;
        open_or_skip(e);
        VulkanDevice& dev = *e.dev;
        ExpertHomes homes(make_spec());
        ExpertStream stream(dev, homes);
        CHECK(stream.open().ok);
        const Moves mv = one_promotion(homes);
        std::unique_ptr<Event> gate;
        CHECK(dev.signal_from_host(dev.queue(), gate).ok);
        CHECK(stream.mark_gap().ok && stream.carry(mv).ok);
        // the lost device here is a stub: the work behind the gate is real, so the gate is opened first (on a really lost device the
        // driver ends the work; dropping an event whose signal is still pending is not valid)
        CHECK(gate->fire().ok);
        dev.api().QueueSubmit = submit_lost;
        std::unique_ptr<Event> boom;
        CHECK(!dev.record(dev.queue(), boom).ok);
        CHECK(dev.lost());
        dev.set_sync_timeout_ns(200'000'000);
        const auto t0 = std::chrono::steady_clock::now();
        const Outcome o = stream.land(0);
        CHECK(!o.ok && has(o.why, "lost"));
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
        CHECK(homes.where(0, 5).where == Where::Ram);
        gate.reset();
    }
}

// the experts copied ahead, on the device: a copy held behind the gap waits for it; the lookup finds the blob already there (no copy is issued
// at lookup time, the lookup only waits on the copy's event); a wrong prediction wastes bandwidth and its place is reused with the right bytes
void ahead_copies() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    {
        ExpertHomes homes(make_spec());
        ExpertStream stream(dev, homes);
        stream.set_ahead_places(3);
        CHECK_MSG(stream.open().ok, "open");
        for (int l = 0; l < kLayers; ++l)
            for (int x = 0; x < kExperts; ++x) pattern(stream.ram_ptr(l, x), l, x);
        std::unique_ptr<Event> gate;
        CHECK(dev.signal_from_host(dev.queue(), gate).ok);   // the compute queue is held; the gap is behind it
        int queued = -1;
        CHECK(!stream.carry_ahead(1, {4, 5}, queued).ok && queued == 0);   // no gap yet
        CHECK(stream.mark_gap().ok);
        CHECK(stream.carry_ahead(1, {4, 6, 5}, queued).ok && queued == 3);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(!stream.ahead_ready(1, 4) && !stream.ahead_ready(1, 6));   // the copies wait for the gap, which waits for the gate
        const int64_t fetched_before = stream.ahead_stats().fetched;
        ExpertStream::Located loc;
        CHECK(stream.locate(1, 6, loc).ok && loc.ahead);   // found ahead: the lookup issues no copy of its own
        CHECK(stream.ahead_stats().fetched == fetched_before && stream.ahead_stats().served == 1);
        CHECK(gate->fire().ok);
        std::unique_ptr<Event> seen;
        CHECK(dev.record(dev.queue(), seen).ok && seen && seen->wait().ok);   // the compute queue passed the wait for the copy
        CHECK(stream.ahead_ready(1, 6));
        std::vector<uint8_t> back(kBlob);
        CHECK(dev.download(loc.buf, loc.offset, back.data(), kBlob, dev.queue()).ok);
        CHECK(same(back, 1, 6));
        // a wrong prediction (4 and 5 were not routed to): freed, and their places take layer 0's experts with their own bytes
        const int32_t truth[2] = {6, 3};
        stream.resolve_ahead(1, truth, 2);
        CHECK(stream.ahead_stats().wasted == 2);
        CHECK(stream.mark_gap().ok);
        CHECK(stream.carry_ahead(0, {2, 3, 7}, queued).ok && queued == 3);
        for (int x : {2, 3, 7}) {
            CHECK(stream.locate(0, x, loc).ok && loc.ahead);
            CHECK(dev.download(loc.buf, loc.offset, back.data(), kBlob, dev.queue()).ok);
            CHECK_MSG(same(back, 0, x), "the reused place of expert %d holds other bytes", x);
        }
        CHECK(stream.locate(1, 4, loc).ok && !loc.ahead);   // the wrong prediction is gone: a fetch now
        CHECK(stream.release_fetch().ok);
        std::printf("ahead copies on %s: %lld queued, %lld served with no copy at lookup, %lld wasted, %lld fetched\n", dev.desc().name.c_str(),
                    (long long) stream.ahead_stats().queued, (long long) stream.ahead_stats().served, (long long) stream.ahead_stats().wasted,
                    (long long) stream.ahead_stats().fetched);
        seen.reset();
        gate.reset();
    }
    CHECK_MSG(dev.lifetime_breaches() == 0, "the stream freed under queued work: %s", dev.last_lifetime_breach().c_str());
}

void bandwidth() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    HostBuffer src;
    CHECK(dev.alloc_host(8ull << 20, src).ok);
    for (uint64_t chunk : {64ull << 10, 1ull << 20, 4ull << 20}) {
        double gib = 0;
        const Outcome o = basalt::offload::stream_bandwidth(dev, src, chunk, 8, gib);
        CHECK_MSG(o.ok, "stream_bandwidth: %s", o.why.c_str());
        std::printf("stream bandwidth, %llu KiB chunks: %.2f GiB/s\n", (unsigned long long) (chunk >> 10), gib);
        CHECK(gib > 0);
    }
    CHECK(dev.sync().ok);
    dev.free_host(src);
}

}  // namespace

int main(int argc, char** argv) {
    const int only = argc > 1 ? std::atoi(argv[1]) : -1;   // a debugging aid: 0 promotion, 1 or 2 one failure, 3 bandwidth
    if (only < 0 || only == 0) promotion_behind_the_gap();
    if (only < 0) failures(0);
    else if (only == 1 || only == 2) failures(only);
    if (only < 0 || only == 3) bandwidth();
    if (only < 0 || only == 4) ahead_copies();
    return finish("expert_stream_vulkan_test");
}
