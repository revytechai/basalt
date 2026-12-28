// tests/backend/vulkan_submit_path_test.cpp - the submit path at its limits (#2901): the pending-submit limit (kMaxPendingSubmits) and the host events the queue waits behind.
//   - a command buffer begun and ended must be submitted as it is: a drain at the limit resets the command pools, so the submit that carries a command buffer never drains (the drain is made
//     before the next command buffer is begun). Reached with the commands gathered into a batch behind a host event: the fences grow past the limit while the event is open, the host fires it,
//     and the batch is submitted at a count over the limit with no event open;
//   - the host-event bookkeeping (host_events_open): one more with signal_from_host, one less when the host fires it or lets it go unfired;
//   - commands queued behind an open host event are gathered into a batch even with batching off (10000 copies make a handful of submissions, and all land once the event fires);
//   - submissions made one by one behind an event that never fires are bounded: a clean refusal that says why, the device alive, not an unbounded growth of fences and command buffers.
#include "vulkan_test.hpp"

#include <cstring>

using namespace vkt;

namespace {

constexpr uint64_t kSlot = 1024;   // bytes a copy moves
constexpr int kSlots = 128;

struct Pair {
    Buffer src, dst;
};

std::vector<uint8_t> pattern() {
    std::vector<uint8_t> v((size_t) (kSlot * kSlots));
    for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t) ((i * 31 + (i >> 10) * 7 + 1) & 0xFF);
    return v;
}

Pair make_pair(VulkanDevice& dev) {
    Pair p;
    CHECK(dev.alloc(kSlot * kSlots, false, p.src).ok);
    CHECK(dev.alloc(kSlot * kSlots, false, p.dst).ok);
    const std::vector<uint8_t> v = pattern();
    CHECK(dev.upload(p.src, 0, v.data(), v.size(), dev.queue()).ok);
    const std::vector<uint8_t> z(v.size(), 0);
    CHECK(dev.upload(p.dst, 0, z.data(), z.size(), dev.queue()).ok);
    CHECK(dev.sync().ok);
    return p;
}

void free_pair(VulkanDevice& dev, Pair& p) {
    dev.free(p.src);
    dev.free(p.dst);
}

Outcome copy_slot(VulkanDevice& dev, const Pair& p, int slot) { return dev.copy_async(dev.queue(), p.dst, (uint64_t) slot * kSlot, p.src, (uint64_t) slot * kSlot, kSlot); }

/// How many slots of dst hold src's bytes for the slots in [from, to).
int slots_equal(VulkanDevice& dev, const Pair& p, int from, int to) {
    std::vector<uint8_t> got((size_t) (kSlot * kSlots));
    if (!dev.sync().ok || !dev.download(p.dst, 0, got.data(), got.size(), dev.queue()).ok) return -1;
    const std::vector<uint8_t> want = pattern();
    int n = 0;
    for (int s = from; s < to; ++s) n += std::memcmp(got.data() + (size_t) s * kSlot, want.data() + (size_t) s * kSlot, kSlot) == 0 ? 1 : 0;
    return n;
}

/// 10000 commands queued behind an open host event, through the normal path (batching off), must SUCCEED, by batching: nothing behind the event can start before the host fires it, so one
/// submission each would only grow what the queue holds pending (a driver loses the device at some thousands of submissions waiting on one semaphore).
void behind_open_event_gathered(VulkanDevice& dev) {
    Pair p = make_pair(dev);
    CHECK(dev.set_batching(false).ok);
    std::unique_ptr<Event> ev;
    CHECK(dev.signal_from_host(dev.queue(), ev).ok);
    const uint64_t s0 = dev.submit_count();
    const int n = 10000;
    Outcome o;
    for (int i = 0; i < n && (i == 0 || o.ok); ++i) o = copy_slot(dev, p, i % kSlots);
    const uint64_t used = dev.submit_count() - s0;
    std::printf("%d copies queued behind an open host event with batching off: %s, %llu submissions\n", n, o.ok ? "all accepted" : o.why.c_str(), (unsigned long long) used);
    CHECK_MSG(o.ok, "the copies behind an open host event were refused: %s", o.why.c_str());
    CHECK_MSG(used < 64, "%llu submissions for %d copies behind an open host event: one each is what a driver loses the device on (batching them costs nothing there)", (unsigned long long) used, n);
    CHECK(ev->fire().ok);
    CHECK(dev.host_events_open() == 0);
    CHECK(dev.sync().ok);
    const int all = slots_equal(dev, p, 0, kSlots);
    CHECK_MSG(all == kSlots, "the batched copies' slots after the event fired: %d of %d", all, kSlots);
    CHECK_MSG(dev.submit_count() - s0 < 64, "submissions in all, fired and synced: %llu", (unsigned long long) (dev.submit_count() - s0));
    CHECK_MSG(dev.host_queue_peak().commands >= (uint64_t) n, "the commands counted behind the event: %llu", (unsigned long long) dev.host_queue_peak().commands);
    free_pair(dev, p);
}

/// The refusal, as the last safety net: work submitted one by one behind an event that never fires (a flush after each copy) is bounded, by the production bound (kMaxQueuedBehindHost). The bound
/// is under what the GB10's driver takes (it lost the device at 2520 submissions with a wait and a signal each, 5460 without), so the test reaches the refusal and never the driver's limit.
void behind_unfired_event_refused(VulkanDevice& dev) {
    CHECK_MSG(kMaxQueuedBehindHost <= 1024 && kMaxQueuedBehindHost >= 64, "kMaxQueuedBehindHost is %u: it must stay at 1024 or less (the GB10 lost the device at about 5000 submissions queued behind one unfired semaphore)", kMaxQueuedBehindHost);
    Pair p = make_pair(dev);
    CHECK(dev.set_batching(false).ok);
    const uint32_t limit = kMaxQueuedBehindHost;
    std::unique_ptr<Event> ev;
    CHECK(dev.signal_from_host(dev.queue(), ev).ok);
    Outcome o;
    int queued = 0;
    const int try_up_to = 40000;
    for (; queued < try_up_to; ++queued) {
        o = copy_slot(dev, p, queued % kSlots);
        if (o.ok) o = dev.flush(dev.queue());
        if (!o.ok) break;
    }
    std::printf("copies flushed one by one behind a host event that is never fired: refused after %d (%s)\n", queued, o.ok ? "no refusal" : o.why.c_str());
    CHECK_MSG(!o.ok, "%d copies flushed behind an unfired host event: no refusal, the fences and command buffers grow without bound", try_up_to);
    CHECK_MSG(queued >= (int) limit - 8, "refused at %d, well before the bound %u", queued, limit);
    CHECK_MSG(queued <= (int) limit + 2, "refused at %d, past the bound %u", queued, limit);
    CHECK_MSG(o.ok || o.why.find("host event") != std::string::npos, "the refusal does not say why: %s", o.why.c_str());
    ev.reset();   // let go unfired: the queue is released
    CHECK(dev.host_events_open() == 0);
    const Outcome s = dev.sync();
    CHECK_MSG(s.ok, "sync after the unfired event was let go: %s", s.why.c_str());
    CHECK(copy_slot(dev, p, 7).ok);   // the queue works again
    CHECK(dev.sync().ok);
    CHECK_MSG(!dev.lost(), "the device is lost: %s", dev.lost_reason().c_str());
    dev.set_queued_behind_host_limit(kMaxQueuedBehindHost);
    free_pair(dev, p);
}

/// The same in the engine's shape: every submission behind the unfired event carries a wait (on the event the one before it signalled) and a signal of its own, as a layer's hand-off does. The GB10's
/// driver lost the device at 2520 of these where it took 5460 plain copies, so this is the shape the bound has to hold in: refused at the bound with the event's words, the device alive, the sync
/// after the event is let go working.
void behind_unfired_event_engine_shape(VulkanDevice& dev) {
    Pair p = make_pair(dev);
    CHECK(dev.set_batching(true).ok);   // the commands of a submission share one command buffer; a flush submits it with its wait and its signal
    const uint32_t limit = kMaxQueuedBehindHost;
    std::unique_ptr<Event> gate;
    CHECK(dev.signal_from_host(dev.queue(), gate).ok);
    std::vector<std::unique_ptr<Event>> events;   // alive until after the sync: letting go of a thousand of them one by one is slow and is not what is tested
    Outcome o;
    int queued = 0;   // rounds; a round is two submissions (the wait starts a new batch), so the bound is read in submissions below
    const uint64_t s0 = dev.submit_count();
    const int try_up_to = 40000;
    for (; queued < try_up_to; ++queued) {
        o = copy_slot(dev, p, queued % kSlots);
        if (o.ok && !events.empty()) o = dev.wait(dev.queue(), *events.back());
        if (o.ok) {
            std::unique_ptr<Event> ev;
            o = dev.record(dev.queue(), ev);
            if (o.ok) events.push_back(std::move(ev));
        }
        if (o.ok) o = dev.flush(dev.queue());
        if (!o.ok) break;
    }
    const uint64_t used = dev.submit_count() - s0;
    std::printf("rounds of a copy, a wait and a signal behind a host event that is never fired: refused after %d rounds, %llu submissions (%s)\n", queued, (unsigned long long) used, o.ok ? "no refusal" : o.why.c_str());
    CHECK_MSG(!o.ok, "%d such rounds behind an unfired host event: no refusal", try_up_to);
    CHECK_MSG(used >= (uint64_t) limit - 8, "refused at %llu submissions, well before the bound %u", (unsigned long long) used, limit);
    CHECK_MSG(used <= (uint64_t) limit + 4, "refused at %llu submissions, past the bound %u (the GB10 lost the device at about 5000)", (unsigned long long) used, limit);
    CHECK_MSG(o.ok || o.why.find("host event") != std::string::npos, "the refusal does not say why: %s", o.why.c_str());
    CHECK_MSG(!dev.lost(), "the device is lost: %s", dev.lost_reason().c_str());
    gate.reset();   // let go unfired: the queue is released
    CHECK(dev.host_events_open() == 0);
    const Outcome s = dev.sync();
    CHECK_MSG(s.ok, "sync after the unfired event was let go: %s", s.why.c_str());
    events.clear();
    CHECK(dev.set_batching(false).ok);
    CHECK(copy_slot(dev, p, 7).ok);   // the queue works again
    CHECK(dev.sync().ok);
    CHECK_MSG(!dev.lost(), "the device is lost after the sync: %s", dev.lost_reason().c_str());
    free_pair(dev, p);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // a crash in the reset command buffer case must not lose the lines before it
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_sync_timeout_ns(60ull * 1000000000ull);

    // ---- the host-event bookkeeping
    {
        CHECK(dev.host_events_open() == 0);
        std::unique_ptr<Event> a, b;
        CHECK(dev.signal_from_host(dev.queue(), a).ok);
        CHECK_MSG(dev.host_events_open() == 1, "one host event open, counted %d", dev.host_events_open());
        CHECK(dev.signal_from_host(dev.queue(), b).ok);
        CHECK_MSG(dev.host_events_open() == 2, "two host events open, counted %d", dev.host_events_open());
        CHECK(a->fire().ok);
        CHECK_MSG(dev.host_events_open() == 1, "one fired, one open: counted %d", dev.host_events_open());
        a.reset();             // let go after it fired: nothing more closes
        CHECK_MSG(dev.host_events_open() == 1, "a fired event let go: counted %d", dev.host_events_open());
        b.reset();             // let go unfired: its wait closes
        CHECK_MSG(dev.host_events_open() == 0, "an unfired event let go: counted %d", dev.host_events_open());
        CHECK(dev.sync().ok);
    }

    // ---- a batch begun behind an open host event, submitted after the host fired it: over the pending limit, no event open
    {
        Pair p = make_pair(dev);
        CHECK(dev.set_batching(true).ok);
        std::unique_ptr<Event> ev;
        CHECK(dev.signal_from_host(dev.queue(), ev).ok);
        Outcome o;
        dev.set_queued_behind_host_limit(2000);   // over the pending limit: the production bound (kMaxQueuedBehindHost, 1024) is equal to it, so this case needs the hook; 2000 is far under the driver's loss (about 5000)
        const int behind = 1100;   // more submissions than kMaxPendingSubmits (1024): each copy is flushed, so each is its own submit
        for (int i = 0; i < behind && (i == 0 || o.ok); ++i) {
            o = copy_slot(dev, p, i % 64);
            if (o.ok) o = dev.flush(dev.queue());
        }
        CHECK_MSG(o.ok, "%d flushed copies behind a host event: %s", behind, o.why.c_str());
        CHECK(copy_slot(dev, p, 100).ok);   // gathered into a batch, begun with the host event open and the count over the limit; not submitted yet
        CHECK(dev.host_events_open() == 1);
        CHECK(ev->fire().ok);
        CHECK(dev.host_events_open() == 0);
        o = dev.flush(dev.queue());         // submitted now: the count is over the limit and no event is open
        CHECK_MSG(o.ok, "the batch behind the fired event: %s", o.why.c_str());
        o = dev.sync();
        CHECK_MSG(o.ok, "sync: %s", o.why.c_str());
        const int first = slots_equal(dev, p, 0, 64), marker = slots_equal(dev, p, 100, 101);
        std::printf("a batch gathered behind a host event past the pending limit, fired, then submitted: the %d flushed copies' slots %d of 64, the batch's copy %d of 1\n", behind, first, marker);
        CHECK_MSG(first == 64, "the flushed copies' slots: %d of 64", first);
        CHECK_MSG(marker == 1, "the batch submitted after the event fired lost its copy (%d of 1): its command buffer was reset by a drain at the pending limit", marker);
        ev.reset();
        CHECK(dev.set_batching(false).ok);
        CHECK(dev.sync().ok);
        dev.set_queued_behind_host_limit(kMaxQueuedBehindHost);
        free_pair(dev, p);
    }

    // ---- the same without a host event: copies flushed one by one across the limit in both modes, the data all there
    for (const bool batched : {false, true})
        for (const int every : {1, 2, 5}) {
            Pair p = make_pair(dev);
            CHECK(dev.set_batching(batched).ok);
            Outcome o;
            const int n = 2600;
            for (int i = 0; i < n && (i == 0 || o.ok); ++i) {
                o = copy_slot(dev, p, i % kSlots);
                if (o.ok && i % every == 0) o = dev.flush(dev.queue());
            }
            CHECK_MSG(o.ok, "batching %d, a flush every %d: %s", batched ? 1 : 0, every, o.why.c_str());
            const int all = slots_equal(dev, p, 0, kSlots);
            CHECK_MSG(all == kSlots, "batching %d, a flush every %d: %d of %d slots right", batched ? 1 : 0, every, all, kSlots);
            CHECK(dev.set_batching(false).ok);
            free_pair(dev, p);
        }
    std::printf("2600 copies across the pending limit, flushed every 1, 2 and 5, with and without batching: every slot right\n");

    behind_open_event_gathered(dev);
    behind_unfired_event_refused(dev);
    behind_unfired_event_engine_shape(dev);
    return finish("vulkan_submit_path_test");
}
