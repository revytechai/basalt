// tests/backend/vulkan_queue_test.cpp - a second queue, events and host-signalled events, on a device.
//
// What is shown is ORDER, never timing: a copy on the second queue is held by an event only the host can complete; the
// compute queue is made to wait on the copy's event; both queues hold submitted work at once (the compute queue's dispatch is
// already submitted while the copy is not done), neither event is ready, and when the host fires the first, the second can
// become ready only after the copy's event is. Every wait is bounded; a stubbed answer shows the named timeout and the lost
// device. Which queue the second one is (a transfer-only family, a second compute queue, or the same queue) is printed.
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"

#include <thread>

using namespace vkt;

static constexpr int kElements = 4096;
static constexpr auto kHold = std::chrono::milliseconds(100);   // how long blocked work is observed to stay blocked

static VkResult sem_wait_times_out(VkDevice, const VkSemaphoreWaitInfo*, uint64_t) { return VK_TIMEOUT; }
static VkResult sem_wait_lost(VkDevice, const VkSemaphoreWaitInfo*, uint64_t) { return VK_ERROR_DEVICE_LOST; }

static void ordering_across_queues(VulkanDevice& dev) {
    Queue& cq = dev.queue();
    std::unique_ptr<Queue> tq;
    Outcome o = dev.make_queue(tq);
    CHECK_MSG(o.ok, "make_queue: %s", o.why.c_str());
    if (!o.ok) return;
    std::printf("second queue: %s\n", second_queue_name(dev.second_queue_kind()));
    // lavapipe of Mesa 25.2 and later has a second compute queue; an older one has a single queue, and then the copies share it. Both are said, never silent.
    if (dev.desc().name.find("llvmpipe") != std::string::npos) {
        const SecondQueue k = dev.second_queue_kind();
        CHECK_MSG(k == SecondQueue::SecondQueueOfComputeFamily || k == SecondQueue::SameQueue, "lavapipe's second queue is %s", second_queue_name(k));
        if (k == SecondQueue::SameQueue) std::printf("NOTE: this lavapipe has one queue, so the second queue is the compute queue itself; the order shown below is on one queue\n");
    }

    std::vector<float> data = random_floats(kElements, -2.0f, 2.0f, 21);
    HostBuffer hb;
    CHECK(dev.alloc_host(kElements * sizeof(float), hb).ok);
    if (hb.ptr == nullptr) return;
    std::memcpy(hb.ptr, data.data(), kElements * sizeof(float));
    Buffer d;
    CHECK(dev.alloc(kElements * sizeof(float), false, d).ok);
    Span x;
    x.buf = d;
    x.count = kElements;

    std::unique_ptr<Event> held, copied, scaled;
    CHECK_MSG((o = dev.signal_from_host(*tq, held)).ok, "signal_from_host: %s", o.why.c_str());
    CHECK_MSG((o = dev.copy_async(*tq, d, 0, hb, 0, kElements * sizeof(float))).ok, "copy_async: %s", o.why.c_str());
    CHECK_MSG((o = dev.record(*tq, copied)).ok, "record: %s", o.why.c_str());
    CHECK_MSG((o = dev.wait(cq, *copied)).ok, "wait: %s", o.why.c_str());
    CHECK((o = dev.ops().scale(dev, cq, x, 2.0f)).ok);   // already submitted: the compute queue holds work beside the copy
    CHECK_MSG((o = dev.record(cq, scaled)).ok, "record: %s", o.why.c_str());
    if (!held || !copied || !scaled) return;

    std::this_thread::sleep_for(kHold);
    CHECK(!held->ready());
    CHECK_MSG(!copied->ready(), "the copy ran before the host released it");
    CHECK_MSG(!scaled->ready(), "the dispatch ran before the copy it waits on");
    CHECK((o = held->fire()).ok);
    CHECK_MSG((o = scaled->wait()).ok, "wait: %s", o.why.c_str());
    // the order: read the later event first; if it is ready, the earlier one must be
    const bool later = scaled->ready(), earlier = copied->ready();
    CHECK(later && earlier);
    CHECK(held->ready());
    const std::vector<float> back = download_floats(dev, x);
    size_t bad = 0;
    for (int i = 0; i < kElements; ++i) bad += back[i] != 2.0f * data[i];
    CHECK_MSG(bad == 0, "%zu of %d elements are not twice the copied value", bad, kElements);

    // and back to the host through the second queue, ordered after the compute work by its event
    HostBuffer out;
    CHECK(dev.alloc_host(kElements * sizeof(float), out).ok);
    if (out.ptr != nullptr) {
        std::memset(out.ptr, 0, kElements * sizeof(float));
        CHECK((o = dev.wait(*tq, *scaled)).ok);
        CHECK_MSG((o = dev.copy_async(*tq, out, 0, d, 0, kElements * sizeof(float))).ok, "copy_async to host: %s", o.why.c_str());
        CHECK((o = dev.sync()).ok);
        CHECK(std::memcmp(out.ptr, back.data(), kElements * sizeof(float)) == 0);
        dev.free_host(out);
    }
    dev.free_host(hb);
    dev.free(d);
}

static void host_event_releases_a_submit(VulkanDevice& dev) {
    Queue& cq = dev.queue();
    Buffer d;
    CHECK(dev.alloc(64 * sizeof(float), false, d).ok);
    std::vector<float> ones(64, 1.0f);
    CHECK(dev.upload(d, 0, ones.data(), ones.size() * sizeof(float), cq).ok);
    Span x;
    x.buf = d;
    x.count = 64;
    std::unique_ptr<Event> gate, done;
    Outcome o = dev.signal_from_host(cq, gate);
    CHECK_MSG(o.ok, "signal_from_host: %s", o.why.c_str());
    if (!o.ok) return;
    CHECK(dev.ops().scale(dev, cq, x, 3.0f).ok);
    CHECK((o = dev.record(cq, done)).ok);
    if (!gate || !done) return;
    std::this_thread::sleep_for(kHold);
    CHECK_MSG(!done->ready(), "work behind a host event ran before the host fired it");
    if (d.host != nullptr) CHECK_MSG(static_cast<float*>(d.host)[0] == 1.0f, "the buffer changed before the event");
    CHECK((o = gate->fire()).ok);
    CHECK_MSG((o = done->wait()).ok, "wait: %s", o.why.c_str());
    CHECK(done->ready());
    const std::vector<float> back = download_floats(dev, x);
    CHECK(back[0] == 3.0f && back[63] == 3.0f);
    // an event the backend recorded is not one the host can fire
    std::unique_ptr<Event> recorded;
    CHECK(dev.record(cq, recorded).ok);
    if (recorded) CHECK(!recorded->fire().ok);
    CHECK(dev.sync().ok);
    dev.free(d);
}

static void bounded_waits() {
    {   // a timeout is a named error and the device stays usable
        Env e;
        open_or_skip(e);
        VulkanDevice& dev = *e.dev;
        std::unique_ptr<Event> gate;
        CHECK(dev.signal_from_host(dev.queue(), gate).ok);
        if (!gate) return;
        PFN_vkWaitSemaphores real = dev.api().WaitSemaphores;
        dev.api().WaitSemaphores = sem_wait_times_out;
        dev.set_sync_timeout_ns(200'000'000);
        const Outcome o = gate->wait();
        std::printf("event timeout: %s\n", o.why.c_str());
        CHECK(!o.ok && has(o.why, "VK_TIMEOUT") && has(o.why, "200 ms"));
        CHECK(!dev.lost());
        dev.api().WaitSemaphores = real;
        CHECK(gate->fire().ok);
        CHECK(gate->wait().ok);
        CHECK(dev.sync().ok);
    }
    {   // a lost device is named and marks the device
        Env e;
        open_or_skip(e);
        VulkanDevice& dev = *e.dev;
        std::unique_ptr<Event> gate;
        CHECK(dev.signal_from_host(dev.queue(), gate).ok);
        if (!gate) return;
        dev.api().WaitSemaphores = sem_wait_lost;
        dev.set_sync_timeout_ns(600'000'000'000ull);   // the longest bound there is: a lost device does not take it, the driver's first answer ends the wait
        const auto t0 = std::chrono::steady_clock::now();
        const Outcome o = gate->wait_for(static_cast<const Device&>(dev).host_wait_bound_ns());
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
        std::printf("event lost: %s\n", o.why.c_str());
        CHECK(!o.ok && has(o.why, "VK_ERROR_DEVICE_LOST"));
        CHECK(dev.lost());
        std::unique_ptr<Event> another;
        const Outcome after = dev.record(dev.queue(), another);
        CHECK(!after.ok && has(after.why, "unusable"));
    }
}

int main() {
    {
        Env e;
        open_or_skip(e);
        ordering_across_queues(*e.dev);
    }
    {
        Env e;
        open_or_skip(e);
        host_event_releases_a_submit(*e.dev);
    }
    bounded_waits();
    return finish("vulkan_queue_test");
}
