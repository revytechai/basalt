// tests/backend/vulkan_retire_test.cpp - what the Vulkan device does when an event, a queue, a buffer or the device itself is let go
// while work behind an event nobody completed is still pending. A driver aborts the process when a semaphore with a pending signal is
// destroyed or a command pool is destroyed under a pending submit, so the device never does either: it parks the object, reaps it
// when its work is done, and at teardown, after a bounded drain, logs and leaks it rather than aborting. Every wait here is bounded.
//
//   vulkan_retire_test event     an event dropped with its gate unopened, then the gate opened
//   vulkan_retire_test queue     a queue dropped with a submit pending behind the gate, then the gate opened
//   vulkan_retire_test buffer    a buffer freed under queued work stays alive until the work is done
//   vulkan_retire_test teardown  a device dropped with work that nothing will ever release: logged and leaked, not aborted
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"

#include <thread>

using namespace vkt;

static void event_dropped_with_the_gate_unopened() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_sync_timeout_ns(100'000'000);
    std::unique_ptr<Event> gate, ev;
    CHECK(dev.signal_from_host(dev.queue(), gate).ok);
    CHECK(dev.record(dev.queue(), ev).ok);
    ev.reset();   // its signal is pending behind the gate: the semaphore is parked, not destroyed
    CHECK(dev.parked_events() == 1);
    dev.set_settled_lag_for_test(2);   // the fence of the work is signalled before the semaphore's counter shows it: the first two looks say "not yet"
    CHECK(gate->fire().ok);   // the pending submit runs; a driver that lost its semaphore aborts here
    CHECK(dev.sync().ok);
    std::unique_ptr<Event> later;
    CHECK(dev.record(dev.queue(), later).ok);   // a later call reaps the parked semaphore
    CHECK(later && later->wait().ok);
    // The spec does not promise that a semaphore's counter shows the work when the fence does, so one look may still find the semaphore parked: it is reaped at the
    // next call that looks (a parked semaphore is one per dropped event and is looked at by every sync and every new event). Bounded: it must be gone in a few calls.
    for (int tries = 0; tries < 50 && dev.parked_events() != 0; ++tries) {
        CHECK(dev.sync().ok);
        std::unique_ptr<Event> again;
        CHECK(dev.record(dev.queue(), again).ok);
        CHECK(again && again->wait().ok);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(dev.parked_events() == 0);
    later.reset();
    gate.reset();
}

static void queue_dropped_with_work_pending() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_sync_timeout_ns(100'000'000);
    std::unique_ptr<Event> gate;
    std::unique_ptr<Queue> q;
    CHECK(dev.make_queue(q).ok);
    CHECK(dev.signal_from_host(*q, gate).ok);
    Buffer b;
    CHECK(dev.alloc(4096, false, b).ok);
    CHECK(dev.fill_async(*q, b, 0, 4096, 0x01010101u).ok);   // pending behind the gate
    q.reset();   // the queue's command pool and fences are in use by that submit: kept, not destroyed
    CHECK(gate->fire().ok);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::vector<unsigned char> v(4096);
    CHECK(dev.download(b, 0, v.data(), 4096, dev.queue()).ok);
    CHECK(v[0] == 1 && v[4095] == 1);
    gate.reset();
    dev.free(b);
}

static void buffer_freed_under_queued_work() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_sync_timeout_ns(100'000'000);
    dev.set_lifetime_check(true);
    std::unique_ptr<Event> gate;
    CHECK(dev.signal_from_host(dev.queue(), gate).ok);
    Buffer b;
    CHECK(dev.alloc(1 << 20, false, b).ok);
    const uint64_t held = dev.memory_allocated_bytes();
    CHECK(dev.fill_async(dev.queue(), b, 0, 1 << 20, 7).ok);
    dev.free(b);   // a breach of the contract, and kept safe: the memory stays until the work is done
    CHECK(dev.lifetime_breaches() == 1);
    CHECK(dev.deferred_buffers() == 1);
    CHECK(!dev.sync().ok);   // bounded: the gate is shut
    CHECK(dev.deferred_buffers() == 1 && dev.memory_allocated_bytes() == held);
    CHECK(gate->fire().ok);
    CHECK(dev.sync().ok);
    CHECK(dev.deferred_buffers() == 0);
    gate.reset();
}

static int teardown_with_work_nobody_releases() {
    {
        Env e;
        open_or_skip(e);
        VulkanDevice& dev = *e.dev;
        dev.set_sync_timeout_ns(100'000'000);
        Event* gate = nullptr;
        {
            std::unique_ptr<Event> g;
            CHECK(dev.signal_from_host(dev.queue(), g).ok);
            gate = g.release();   // deliberately never destroyed or fired: the work behind it can never end
        }
        Buffer b;
        CHECK(dev.alloc(4096, false, b).ok);
        CHECK(dev.fill_async(dev.queue(), b, 0, 4096, 1).ok);
        (void) gate;
    }   // the device goes with that work pending: it is leaked, with a log, and the process goes on
    return finish("vulkan_retire_test teardown");
}

int main(int argc, char** argv) {
    const std::string which = argc > 1 ? argv[1] : "all";
    if (which == "teardown") {
        const int rc = teardown_with_work_nobody_releases();
        std::fflush(stdout);
        std::_Exit(rc);   // the leaked device's driver threads are still blocked: skip the exit handlers
    }
    if (which == "all" || which == "event") event_dropped_with_the_gate_unopened();
    if (which == "all" || which == "queue") queue_dropped_with_work_pending();
    if (which == "all" || which == "buffer") buffer_freed_under_queued_work();
    return finish("vulkan_retire_test");
}
