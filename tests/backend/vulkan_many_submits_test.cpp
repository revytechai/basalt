// tests/backend/vulkan_many_submits_test.cpp - a long stream of small commands, each its own submission (no batching), then one sync: it must finish (#2901).
// The batched prefill's sparse-attention layer sends hundreds of 1 KiB copies between its dispatches; on lavapipe that stream did not finish within minutes.
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"


using namespace vkt;

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

int main(int argc, char** argv) {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_sync_timeout_ns(60ull * 1000000000ull);
    CHECK(dev.set_batching(false).ok);
    const int copies = argc > 1 ? std::atoi(argv[1]) : 256;
    const uint64_t slot = 1024;   // bytes a copy moves: a head's query row
    Buffer a, b;
    CHECK(dev.alloc(slot * 512, false, a).ok);
    CHECK(dev.alloc(slot * 512, false, b).ok);
    for (const int n : {16, 64, 256, 512, 1024, 2048, copies}) {
        const double t0 = now_s();
        Outcome o;
        for (int i = 0; i < n && (i == 0 || o.ok); ++i) o = dev.copy_async(dev.queue(), b, (uint64_t) (i % 512) * slot, a, (uint64_t) ((i * 7) % 512) * slot, slot);
        CHECK_MSG(o.ok, "copies %d: %s", n, o.why.c_str());
        o = dev.sync();
        CHECK_MSG(o.ok, "sync after %d copies: %s", n, o.why.c_str());
        std::printf("%d single-copy submissions then one sync: %s in %.2f s\n", n, o.ok ? "done" : "FAILED", now_s() - t0);
        if (!o.ok) break;
    }
    // behind a host event: the queue waits for the host to fire it, and more commands than one drain's worth (kMaxPendingSubmits, 1024) are queued behind it. A drain at the limit would wait for
    // the very submit that waits for the host, so it must not be made: the commands queue on, the host fires, and everything finishes. (The batched prefill's hand-off queues the host's rows
    // behind such an event, a copy each, and 16 rows of a sparse-attention layer made more than 1024 submits before it: the run hung on lavapipe.)
    for (const bool batched : {false, true}) {
        CHECK(dev.set_batching(batched).ok);
        dev.set_sync_timeout_ns(8ull * 1000000000ull);
        const double t0 = now_s();
        std::unique_ptr<Event> ev;
        Outcome o = dev.signal_from_host(dev.queue(), ev);
        CHECK_MSG(o.ok, "signal_from_host: %s", o.why.c_str());
        const int n = 2600;
        for (int i = 0; i < n && o.ok; ++i) o = dev.copy_async(dev.queue(), b, (uint64_t) (i % 512) * slot, a, (uint64_t) ((i * 7) % 512) * slot, slot);
        CHECK_MSG(o.ok, "%d copies queued behind a host event (batching %d): %s", n, batched ? 1 : 0, o.why.c_str());
        if (ev) CHECK(ev->fire().ok);
        o = dev.sync();
        CHECK_MSG(o.ok, "sync after the host event fired (batching %d): %s", batched ? 1 : 0, o.why.c_str());
        std::printf("%d copies queued behind a host event, fired, one sync, batching %d: %s in %.2f s\n", n, batched ? 1 : 0, o.ok ? "done" : "FAILED", now_s() - t0);
        ev.reset();
        (void) dev.sync();
    }
    dev.free(a);
    dev.free(b);
    return finish("vulkan_many_submits_test");
}
