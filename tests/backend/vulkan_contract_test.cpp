// tests/backend/vulkan_contract_test.cpp - the Vulkan device against the contracts of backend.hpp, on whatever Vulkan driver the
// test finds (lavapipe in the host build): fill_async as a fill command, a bounded wait on a timeline semaphore, the queue priority
// said honestly, host-visible device memory from the heaps, the lifetime contract checked in debug builds, and the failure contract
// with a failed submit injected through the API table. Every wait here is bounded.
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"


using namespace vkt;

static VkResult submit_lost(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) { return VK_ERROR_DEVICE_LOST; }

static void fill(VulkanDevice& dev) {
    Buffer buf;
    CHECK(dev.alloc(256, false, buf).ok);
    std::vector<unsigned char> zeros(256, 0);
    CHECK(dev.upload(buf, 0, zeros.data(), 256, dev.queue()).ok);
    std::unique_ptr<Queue> q2;
    CHECK(dev.make_queue(q2).ok);
    const uint64_t before = dev.fill_commands();
    CHECK(dev.fill_async(dev.queue(), buf, 16, 64, 0xAABBCCDDu).ok);
    CHECK(dev.fill_async(*q2, buf, 128, 32, 0x01020304u).ok);   // on the second queue as well
    CHECK(dev.fill_commands() == before + 2);                     // the fill command, not an upload
    std::unique_ptr<Event> e1, e2;
    CHECK(dev.record(dev.queue(), e1).ok && dev.record(*q2, e2).ok);
    CHECK(e1 && e2 && e1->wait().ok && e2->wait().ok);
    std::vector<unsigned char> v(256);
    CHECK(dev.download(buf, 0, v.data(), 256, dev.queue()).ok);
    static const unsigned char a[4] = {0xDD, 0xCC, 0xBB, 0xAA}, b[4] = {4, 3, 2, 1};
    for (int i = 0; i < 256; ++i) {
        unsigned char want = 0;
        if (i >= 16 && i < 80) want = a[(i - 16) % 4];
        if (i >= 128 && i < 160) want = b[(i - 128) % 4];
        CHECK_MSG(v[(size_t) i] == want, "byte %d is %02x, wanted %02x", i, v[(size_t) i], want);
    }
    CHECK(!dev.fill_async(dev.queue(), buf, 3, 8, 1).ok);
    CHECK(!dev.fill_async(dev.queue(), buf, 252, 8, 1).ok);   // past the end
    e1.reset();
    e2.reset();
    q2.reset();
    dev.free(buf);
}

static void bounded_wait(VulkanDevice& dev) {
    std::unique_ptr<Event> gate, after;
    CHECK(dev.signal_from_host(dev.queue(), gate).ok);
    CHECK(dev.record(dev.queue(), after).ok);
    if (!gate || !after) return;
    const uint64_t waits = dev.semaphore_waits();
    const auto t0 = std::chrono::steady_clock::now();
    const Outcome o = after->wait_for(1);
    CHECK(!o.ok);
    CHECK(has(o.why, "1 ns"));
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
    CHECK(dev.semaphore_waits() == waits + 1);   // vkWaitSemaphores with the bound, not a poll
    CHECK(!dev.lost());
    CHECK(gate->fire().ok);
    CHECK(after->wait_for(5'000'000'000ull).ok);
    after.reset();
    gate.reset();
}

static void queue_priority(VulkanDevice& dev) {
    std::unique_ptr<Queue> lo, hi;
    CHECK(dev.make_queue(lo, QueuePriority::Low).ok && dev.make_queue(hi, QueuePriority::High).ok);
    CHECK(static_cast<VulkanQueue&>(*lo).requested == QueuePriority::Low);
    CHECK(static_cast<VulkanQueue&>(*hi).requested == QueuePriority::High);
    CHECK(!dev.priority_note().empty());
    std::printf("queue priority: %s\n", dev.priority_note().c_str());
}

static void host_visible(VulkanDevice& dev) {
    const Capabilities& c = dev.desc().caps;
    std::printf("host-visible device memory: %llu bytes of %llu\n", (unsigned long long) c.host_visible_device_bytes, (unsigned long long) c.total_bytes);
    if (c.unified_memory) CHECK(c.host_visible_device_bytes > 0 && c.host_visible_device_bytes == c.total_bytes);   // UMA: the whole heap
    else CHECK(c.host_visible_device_bytes <= c.total_bytes);
}

static void lifetime(VulkanDevice& dev) {
    dev.set_lifetime_check(true);
    std::unique_ptr<Queue> q;
    CHECK(dev.make_queue(q).ok);
    HostBuffer src;
    CHECK(dev.alloc_host(4096, src).ok);
    // the library's own staging (upload, download, host copies) frees under queued work by design: no report
    Buffer a;
    CHECK(dev.alloc(4096, false, a).ok);
    std::vector<unsigned char> bytes(4096, 7);
    CHECK(dev.upload(a, 0, bytes.data(), 4096, dev.queue()).ok);
    CHECK(dev.download(a, 0, bytes.data(), 4096, dev.queue()).ok);
    CHECK(dev.lifetime_breaches() == 0);
    // freed after an event that covers the work has completed: no report
    CHECK(dev.copy_async(*q, a, 0, src, 0, 4096).ok);
    std::unique_ptr<Event> e;
    CHECK(dev.record(*q, e).ok && e && e->wait().ok);
    dev.free(a);
    CHECK(dev.lifetime_breaches() == 0);
    // freed under queued work: reported, and the work is still done safely
    Buffer b;
    CHECK(dev.alloc(4096, false, b).ok);
    CHECK(dev.copy_async(*q, b, 0, src, 0, 4096).ok);
    dev.free(b);
    CHECK(dev.lifetime_breaches() == 1);
    CHECK(has(dev.last_lifetime_breach(), "freed with queued work"));
    CHECK(dev.sync().ok);
    // another queue's work does not hide it, and an event of a different queue does not cover it
    Buffer c;
    CHECK(dev.alloc(4096, false, c).ok);
    CHECK(dev.copy_async(*q, c, 0, src, 0, 4096).ok);
    std::unique_ptr<Event> other;
    CHECK(dev.record(dev.queue(), other).ok && other && other->wait().ok);
    dev.free(c);
    CHECK(dev.lifetime_breaches() == 2);
    CHECK(dev.sync().ok);
    dev.set_lifetime_check(false);
    Buffer d;
    CHECK(dev.alloc(4096, false, d).ok && dev.copy_async(*q, d, 0, src, 0, 4096).ok);
    dev.free(d);
    CHECK(dev.lifetime_breaches() == 2);   // off: nothing counted
    CHECK(dev.sync().ok);
    e.reset();
    other.reset();
    q.reset();
    dev.free_host(src);
}

static void failure() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::unique_ptr<Event> gate, behind;
    CHECK(dev.signal_from_host(dev.queue(), gate).ok);
    CHECK(dev.record(dev.queue(), behind).ok);
    if (!gate || !behind) return;
    CHECK(!behind->ready());
    // a submit that fails and loses the device: every event settles failed, with the reason, and nothing hangs
    HostBuffer h;
    CHECK(dev.alloc_host(256, h).ok);
    Buffer b;
    CHECK(dev.alloc(256, false, b).ok);
    dev.api().QueueSubmit = submit_lost;
    Outcome c = dev.copy_async(dev.queue(), b, 0, h, 0, 256);
    if (c.ok) c = dev.flush(dev.queue());   // the copy is gathered while the host event is open: the flush is the submit that fails
    CHECK(!c.ok && has(c.why, "VK_ERROR_DEVICE_LOST"));
    CHECK(dev.lost());
    dev.set_sync_timeout_ns(200'000'000);
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(behind->ready());                      // settled: failed, so a poll ends
    const Outcome w = behind->wait();
    CHECK(!w.ok && has(w.why, "lost"));
    const Outcome wf = behind->wait_for(5'000'000'000ull);
    CHECK(!wf.ok && has(wf.why, "lost"));
    CHECK(gate->ready());
    CHECK(!gate->wait().ok);
    std::unique_ptr<Event> after;
    CHECK(!dev.record(dev.queue(), after).ok);   // nothing is recorded behind a failure
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3));
    // destroy order: events, then queues, then the device
    gate.reset();
    behind.reset();
}

int main() {
    {
        Env e;
        open_or_skip(e);
        fill(*e.dev);
        bounded_wait(*e.dev);
        queue_priority(*e.dev);
        host_visible(*e.dev);
        lifetime(*e.dev);
    }
    failure();
    return finish("vulkan_contract_test");
}
