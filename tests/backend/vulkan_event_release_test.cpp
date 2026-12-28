// tests/backend/vulkan_event_release_test.cpp - events the host fires or waits on (#2901).
//  host_barrier: an event the host will wait on (record) carries a barrier to the HOST stage (flags read back from the device, which counts them): without it a semaphore wait does
//    not make the device's writes visible to the host's reads (the hand-off's router ids and weights are such reads).
//  host_reads: a readback (download) and a copy into host memory carry the same barrier: the host waits with a fence there, which makes nothing visible to it either, and may read what a shader wrote
//    into other host memory after that one wait.
//  host_writes: the first command behind an event the host fires has a barrier FROM the host stage and its writes: the hand-off's host rows are written after the copies that read them were
//    submitted, and a submit makes only earlier host writes visible. Once an event, with and without batching and hazard barriers.
//  release: the hand-off keeps a host event (held_e_) past its fire and lets it go at the next layer. A host event that is FIRED and let go while the queue is still held ahead of the
//    copies queued behind it does not release them (nor is its semaphore destroyed under a submit that waits on it); one let go UNFIRED does release the queue behind it (the error path).
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"


using namespace vkt;

namespace {

constexpr uint64_t kBytes = 1024;

bool all_equal(const Buffer& b, uint8_t v) {
    const uint8_t* p = static_cast<const uint8_t*>(b.host);
    for (uint64_t i = 0; i < kBytes; ++i)
        if (p[i] != v) return false;
    return true;
}

}  // namespace

// the host barrier on a recorded event
static void the_host_barrier_on_a_recorded_event(VulkanDevice& dev, const char* mode) {
    Queue& q = dev.queue();
    const uint64_t before = dev.host_barrier_commands();
    std::unique_ptr<Event> ev;
    CHECK(dev.record(q, ev).ok);
    CHECK_MSG(dev.host_barrier_commands() == before + 1, "%s: record() recorded %llu host barriers, one expected", mode, (unsigned long long) (dev.host_barrier_commands() - before));
    const VulkanDevice::HostBarrier& hb = dev.last_host_barrier();
    CHECK_MSG(hb.stage_dst == VK_PIPELINE_STAGE_HOST_BIT && (hb.access_dst & VK_ACCESS_HOST_READ_BIT) != 0, "%s: the barrier's destination is stage %llx access %llx, not HOST / HOST_READ", mode,
              (unsigned long long) hb.stage_dst, (unsigned long long) hb.access_dst);
    CHECK_MSG((hb.access_src & VK_ACCESS_SHADER_WRITE_BIT) != 0 && (hb.access_src & VK_ACCESS_TRANSFER_WRITE_BIT) != 0, "%s: the barrier does not cover shader and transfer writes (src access %llx)", mode,
              (unsigned long long) hb.access_src);
    if (ev) CHECK(ev->wait_for(5ull * 1000000000ull).ok);
}

// the same barrier behind a readback and behind a copy into host memory
static void the_host_barrier_behind_a_readback(VulkanDevice& dev, const char* mode) {
    Queue& q = dev.queue();
    Buffer from;
    HostBuffer to;
    CHECK(dev.alloc(kBytes, false, from).ok && dev.alloc_host(kBytes, to).ok);
    CHECK(dev.fill_async(q, from, 0, kBytes, 0x33333333u).ok);
    const auto covered = [&](const char* what, uint64_t before) {
        const VulkanDevice::HostBarrier& hb = dev.last_host_barrier();
        CHECK_MSG(dev.host_barrier_commands() == before + 1, "%s: %s recorded %llu host barriers, one expected", mode, what, (unsigned long long) (dev.host_barrier_commands() - before));
        CHECK_MSG(hb.stage_dst == VK_PIPELINE_STAGE_HOST_BIT && (hb.access_dst & VK_ACCESS_HOST_READ_BIT) != 0 && (hb.access_src & VK_ACCESS_SHADER_WRITE_BIT) != 0 && (hb.access_src & VK_ACCESS_TRANSFER_WRITE_BIT) != 0,
                  "%s: %s: the barrier does not make shader and transfer writes visible to the host", mode, what);
    };
    uint64_t before = dev.host_barrier_commands();
    uint32_t word = 0;
    CHECK(dev.download(from, 0, &word, 4, q).ok && word == 0x33333333u);
    covered("a readback", before);
    before = dev.host_barrier_commands();
    CHECK(dev.copy_async(q, to, 0, from, 0, kBytes).ok);
    covered("a copy into host memory", before);
    CHECK(dev.sync().ok && static_cast<const uint8_t*>(to.ptr)[kBytes - 1] == 0x33);
    dev.free(from);
    dev.free_host(to);
}

// the barrier behind an event the host fires: the first command has it, the ones after it need none of their own
static void the_barrier_behind_an_event_the_host_fires(VulkanDevice& dev, const char* mode, bool hazards) {
    Queue& q = dev.queue();
    Buffer rows, a, b;
    CHECK(dev.alloc(kBytes, true, rows).ok && dev.alloc(kBytes, true, a).ok && dev.alloc(kBytes, true, b).ok);
    std::unique_ptr<Event> ev;
    const uint64_t before = dev.host_write_barrier_commands();
    CHECK(dev.signal_from_host(q, ev).ok);
    CHECK(dev.copy_async(q, a, 0, rows, 0, kBytes).ok);
    const VulkanDevice::HostBarrier& hb = dev.last_host_write_barrier();
    CHECK_MSG(dev.host_write_barrier_commands() == before + 1 && (hb.stage_src & VK_PIPELINE_STAGE_HOST_BIT) != 0 && (hb.access_src & VK_ACCESS_HOST_WRITE_BIT) != 0 && (hb.access_dst & VK_ACCESS_TRANSFER_READ_BIT) != 0 &&
              (hb.access_dst & VK_ACCESS_SHADER_READ_BIT) != 0, "%s, hazard barriers %d: the first command behind the host's event has no barrier for the host's writes", mode, (int) hazards);
    CHECK(dev.copy_async(q, b, 0, rows, 0, kBytes).ok);
    CHECK_MSG(dev.host_write_barrier_commands() == before + 1, "%s, hazard barriers %d: a second barrier for the same event", mode, (int) hazards);
    CHECK(dev.flush(q).ok);                   // on its way before the host writes, as the hand-off does it
    std::memset(rows.host, 0x44, kBytes);
    CHECK(ev->fire().ok && dev.sync().ok);
    CHECK(all_equal(a, 0x44) && all_equal(b, 0x44));
    for (Buffer* x : {&rows, &a, &b}) dev.free(*x);
}

// fired, then let go, with the queue held ahead of the copies
static void a_fired_event_let_go(VulkanDevice& dev, const char* mode) {
    Queue& q = dev.queue();
    dev.set_sync_timeout_ns(1500ull * 1000000ull);
    Buffer src, dst;
    CHECK(dev.alloc(kBytes, true, src).ok);
    CHECK(dev.alloc(kBytes, true, dst).ok);
    std::memset(src.host, 0x11, kBytes);
    std::memset(dst.host, 0x00, kBytes);
    std::unique_ptr<Event> hold, ev;
    CHECK(dev.signal_from_host(q, hold).ok);   // the queue is held here until the test fires it
    CHECK(dev.signal_from_host(q, ev).ok);     // the hand-off's e_
    CHECK(dev.copy_async(q, dst, 0, src, 0, kBytes).ok);   // "host rows in": queued behind both
    std::memset(src.host, 0x22, kBytes);       // the host's rows, written before the fire
    CHECK(ev->fire().ok);
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    ev.reset();                                // the next layer's release of held_e_ (the bounded wait for the fences may time out: the queue is held)
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
    CHECK_MSG(all_equal(dst, 0x00), "%s: the copy ran while the queue was held, after the fired event was let go (dst[0] = %02x)", mode, static_cast<const uint8_t*>(dst.host)[0]);
    std::printf("%s: a fired event let go behind a held queue: the copy did not run (the release took %.2f s), ", mode, dt);
    CHECK(hold->fire().ok);
    dev.set_sync_timeout_ns(10ull * 1000000000ull);
    Outcome o = dev.sync();
    CHECK_MSG(o.ok, "%s: sync after the hold fired: %s", mode, o.why.c_str());
    CHECK_MSG(all_equal(dst, 0x22), "%s: after the hold fired the copy did not deliver the host's rows (dst[0] = %02x)", mode, static_cast<const uint8_t*>(dst.host)[0]);
    std::printf("then it delivered the rows written before the fire\n");
    hold.reset();
    (void) dev.sync();
    dev.free(src);
    dev.free(dst);
}

// let go UNFIRED: the queue behind it is released (the error path), as the device's contract says
static void an_event_let_go_unfired(VulkanDevice& dev, const char* mode) {
    Queue& q = dev.queue();
    Buffer src, dst;
    CHECK(dev.alloc(kBytes, true, src).ok);
    CHECK(dev.alloc(kBytes, true, dst).ok);
    std::memset(src.host, 0x33, kBytes);
    std::memset(dst.host, 0x00, kBytes);
    std::unique_ptr<Event> ev;
    CHECK(dev.signal_from_host(q, ev).ok);
    CHECK(dev.copy_async(q, dst, 0, src, 0, kBytes).ok);
    ev.reset();   // never fired
    Outcome o = dev.sync();
    CHECK_MSG(o.ok, "%s: sync after an unfired event was let go: %s", mode, o.why.c_str());
    CHECK_MSG(all_equal(dst, 0x33), "%s: an unfired event let go did not release the queue behind it", mode);
    std::printf("%s: an event let go unfired released the queue behind it\n", mode);
    dev.free(src);
    dev.free(dst);
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    for (const bool batched : {false, true}) {
        CHECK(dev.set_batching(batched).ok);
        const char* mode = batched ? "batched" : "unbatched";
        the_host_barrier_on_a_recorded_event(dev, mode);
        the_host_barrier_behind_a_readback(dev, mode);
        for (const bool hazards : {false, true}) {
            dev.set_hazard_barriers(hazards);
            the_barrier_behind_an_event_the_host_fires(dev, mode, hazards);
        }
        dev.set_hazard_barriers(false);
        a_fired_event_let_go(dev, mode);
        an_event_let_go_unfired(dev, mode);
    }
    return finish("vulkan_event_release_test");
}
