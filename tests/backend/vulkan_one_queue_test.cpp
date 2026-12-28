// tests/backend/vulkan_one_queue_test.cpp - a device with ONE queue only (a driver whose compute family has one queue and no other family to copy on:
// the copy queue the expert stream asks for is then the compute queue itself): work for another Queue object runs behind the work gathered on the
// device's own queue, in the order it was asked for, however the two are batched.
//
// The failure it guards: with a host event open the device's own queue gathers its commands into a batch that is submitted later. A copy queue is another
// Queue object over the SAME VkQueue, and its submit goes straight to the VkQueue. A copy that waits for an event recorded on the device's own queue
// (the gap of the expert stream) then reached the VkQueue before the batch that holds the signal: the VkQueue waits for a signal that stands behind the
// wait in its own order, and nothing completes. A device with two queues does not show it (the copy queue waits on its own queue), so the test runs
// both: one queue (the open option) and the device's own plan.
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"


using namespace vkt;

namespace {
constexpr uint64_t kBytes = 4096;
constexpr uint64_t kBoundNs = 2'000'000'000ull;   // a hang is a failure within seconds, not a stuck test

void copy_behind_the_gap(bool one_queue) {
    Env e;
    e.backend->set_one_queue(one_queue);   // this device only: the option is the device's own
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_sync_timeout_ns(kBoundNs);
    const std::string what = one_queue ? "one queue only" : "the device's own queue plan";
    std::unique_ptr<Queue> copy_q;
    CHECK(dev.make_queue(copy_q, QueuePriority::High).ok);
    Buffer bank;
    HostBuffer ram;
    CHECK(dev.alloc(kBytes, false, bank).ok);
    CHECK(dev.alloc_host(kBytes, ram).ok);
    for (uint64_t i = 0; i < kBytes; ++i) static_cast<uint8_t*>(ram.ptr)[i] = (uint8_t) (i * 7 + 3);
    {
        std::unique_ptr<Event> gate, gap, done;
        CHECK(dev.signal_from_host(dev.queue(), gate).ok);   // the device's own queue is held by the host: it gathers what follows
        CHECK(dev.record(dev.queue(), gap).ok);               // the gap: its signal follows the gate
        CHECK(dev.wait(*copy_q, *gap).ok);                    // the copy waits for the gap...
        CHECK(dev.copy_async(*copy_q, bank, 0, ram, 0, kBytes).ok);
        CHECK(dev.record(*copy_q, done).ok);
        CHECK(done && !done->ready());                        // ...and the gate is closed
        CHECK(gate->fire().ok);
        const Outcome w = done->wait_for(kBoundNs);
        CHECK_MSG(w.ok, "%s: the copy behind the gap did not finish after the gate was fired: %s", what.c_str(), w.why.c_str());
        if (w.ok) {
            std::vector<uint8_t> back(kBytes);
            CHECK(dev.download(bank, 0, back.data(), kBytes, dev.queue()).ok);
            bool same = true;
            for (uint64_t i = 0; i < kBytes; ++i) same = same && back[i] == (uint8_t) (i * 7 + 3);
            CHECK_MSG(same, "%s: the copy wrote other bytes", what.c_str());
        }
    }
    dev.free_host(ram);
    dev.free(bank);
}
}  // namespace

int main() {
    copy_behind_the_gap(true);
    copy_behind_the_gap(false);
    return finish("vulkan_one_queue_test");
}
