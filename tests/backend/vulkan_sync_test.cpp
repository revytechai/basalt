// tests/backend/vulkan_sync_test.cpp - `sync` waits on fences with a timeout and never on the whole queue. A fence wait
// that times out becomes a named error and the device stays usable; a lost device becomes a named error, the device is
// marked unusable, and every later call fails with that reason. The driver's answer is a stub on the device's own copy of
// the entry point, so no real fault is needed.
#include "vulkan_test.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/platform/clock.hpp"

#include <thread>

using namespace vkt;

static VkResult wait_times_out(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) { return VK_TIMEOUT; }
static VkResult wait_device_lost(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) { return VK_ERROR_DEVICE_LOST; }

static std::vector<uint64_t> g_slices;   // the timeouts a wait was called with
static int g_slices_left = -1;           // that many time out, then the real wait answers; -1: every one times out
static PFN_vkWaitForFences g_real_fences = nullptr;
static VkResult wait_slices(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t ns) {
    g_slices.push_back(ns);
    if (g_slices_left < 0 || g_slices_left-- > 0) return VK_TIMEOUT;
    return g_real_fences(d, n, f, all, ns);
}
static VkResult semaphore_slices(VkDevice, const VkSemaphoreWaitInfo*, uint64_t ns) { g_slices.push_back(ns); return VK_TIMEOUT; }
static VkResult semaphore_answers(VkDevice, const VkSemaphoreWaitInfo*, uint64_t) { return VK_SUCCESS; }

static Outcome queue_one_scale(VulkanDevice& dev, Span x) { return dev.ops().scale(dev, dev.queue(), x, 2.0f); }

// The one bound of the hand-off, the expert stream and the layer ring: the device's own, never under 10 s. Nobody waits here: the driver's answer is made up.
static void check_wait_bound(VulkanDevice& dev, Event& gate) {
    const Device& d = dev;
    struct Bound { uint64_t own_s, waits_s; };
    for (const Bound b : {Bound{2, 10}, Bound{default_sync_timeout_ns(DeviceKind::Integrated) / 1'000'000'000, 10}, Bound{default_sync_timeout_ns(DeviceKind::Cpu) / 1'000'000'000, 600}}) {
        dev.set_sync_timeout_ns(b.own_s * 1'000'000'000);
        g_slices.clear();
        dev.api().WaitSemaphores = semaphore_slices;
        const Outcome w = gate.wait_for(d.host_wait_bound_ns());
        std::printf("a device with a bound of %llu s of its own: the host gives an event up after %zu s: %s\n", (unsigned long long) b.own_s, g_slices.size(), w.why.c_str());
        CHECK_MSG(!w.ok && g_slices.size() == b.waits_s, "a device with a bound of %llu s is waited for %zu s, not %llu", (unsigned long long) b.own_s, g_slices.size(), (unsigned long long) b.waits_s);
        // after it gave up: the least bound, so that closing down does not take the long one for every queue; a wait that succeeds brings the device's own back
        CHECK(d.host_wait_bound_ns() == kHostWaitLeastNs);
        dev.api().WaitSemaphores = semaphore_answers;
        CHECK(gate.wait_for(1'000'000'000).ok && d.host_wait_bound_ns() == b.waits_s * 1'000'000'000);
    }
}

// what the cases share: the device, its own fence wait, the vector the scale reads, and what the scale left in it
struct SyncCase {
    VulkanDevice& dev;
    PFN_vkWaitForFences real;
    Span x;
    std::vector<float> back;
};

// the advice a timeout names, by the kind of device
static const char* the_advice(const VulkanDevice& dev) {
    return dev.desc().kind == DeviceKind::Cpu ? "use a graphics card or a shorter prompt" : "update the graphics driver";
}

// 0. the bound a device opens with: the watchdog's 10 s on a GPU, long enough for a large model's prompt pass on a CPU implementation
static void the_bound_a_device_opens_with(const Env& e) {
    std::unique_ptr<VulkanDevice> fresh;
    CHECK(e.backend->open_vulkan(0, fresh).ok);
    const bool cpu = fresh->desc().kind == DeviceKind::Cpu;
    CHECK(fresh->sync_timeout_ns() == (cpu ? 600'000'000'000ull : 10'000'000'000ull));
}

// 1. a timeout: named, with the time, and the device is not lost
static void a_timeout_is_named(SyncCase& c) {
    VulkanDevice& dev = c.dev;
    CHECK(queue_one_scale(dev, c.x).ok);
    dev.api().WaitForFences = wait_times_out;
    dev.set_sync_timeout_ns(250'000'000);
    Outcome o = dev.sync();
    std::printf("timeout: %s\n", o.why.c_str());
    CHECK(!o.ok && has(o.why, "VK_TIMEOUT") && has(o.why, "250 ms"));
    const char* advice = the_advice(dev);
    CHECK(has(o.why, "Start the program again") && has(o.why, advice));   // the error says what to do
    CHECK(!dev.lost());
    dev.api().WaitForFences = c.real;   // the work did finish: a second sync succeeds, and the result is right
    CHECK(dev.sync().ok);
    c.back = download_floats(dev, c.x);
    CHECK(c.back[0] == 2.0f && c.back[63] == 2.0f);
}

// 1b. a long wait shows the serve loop's watchdog that the request still moves: it is cut into slices of a second at most, each a beat of
// core::progress, and the slices add up to the bound exactly, so a wait that never ends still ends in the same error
static void a_long_wait_is_cut_into_slices(SyncCase& c) {
    VulkanDevice& dev = c.dev;
    const char* advice = the_advice(dev);
    const auto beats = [] { return basalt::core::progress().beats.load(); };
    CHECK(queue_one_scale(dev, c.x).ok);
    dev.api().WaitForFences = wait_slices;
    dev.set_sync_timeout_ns(2'500'000'000);
    g_slices.clear();
    uint64_t before = beats();
    Outcome o = dev.sync();
    CHECK(!o.ok && has(o.why, "2500 ms"));
    CHECK(g_slices == (std::vector<uint64_t>{1'000'000'000, 1'000'000'000, 500'000'000}) && beats() - before == 3);
    // a hung device cannot hide behind the beats: the wait ends in the error above, on a card well before the watchdog's own limit, and nothing
    // beats after it, so a request stuck anywhere else still reaches the watchdog
    for (const DeviceKind card : {DeviceKind::Discrete, DeviceKind::Integrated, DeviceKind::Virtual, DeviceKind::Unknown})
        CHECK(default_sync_timeout_ns(card) < (uint64_t) basalt::model::flag_default::stall_seconds * 1'000'000'000ull / 2);
    before = beats();
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    CHECK(beats() == before);
    g_slices_left = 2;  // two slices time out, then the work is done
    g_real_fences = c.real;
    before = beats();
    CHECK(dev.sync().ok && beats() - before == 3);
    dev.api().WaitForFences = c.real;
    // a host event the same way, through the wait the experts' hand-off uses
    if (dev.has_timeline_semaphores()) {
        std::unique_ptr<Event> gate;
        CHECK(dev.signal_from_host(dev.queue(), gate).ok);
        PFN_vkWaitSemaphores real_wait = dev.api().WaitSemaphores;
        dev.api().WaitSemaphores = semaphore_slices;
        for (int bounded = 0; bounded < 2; ++bounded) {
            g_slices.clear();
            before = beats();
            const Outcome w = bounded ? gate->wait_for(1'200'000'000) : gate->wait();
            CHECK(!w.ok && has(w.why, "VK_TIMEOUT") && beats() - before == g_slices.size());
            CHECK(has(w.why, "Start the program again") && has(w.why, advice));
            CHECK(g_slices == (bounded ? std::vector<uint64_t>{1'000'000'000, 200'000'000} : std::vector<uint64_t>{1'000'000'000, 1'000'000'000, 500'000'000}));
        }
        check_wait_bound(dev, *gate);
        dev.set_sync_timeout_ns(2'500'000'000);
        dev.api().WaitSemaphores = real_wait;
        CHECK(gate->fire().ok && dev.sync().ok);
    }
}

static int g_destroyed = 0;   // the pools destroyed, counted before the driver's own call
static PFN_vkDestroyCommandPool g_real_commands = nullptr;
static PFN_vkDestroyQueryPool g_real_queries = nullptr;
static void count_commands(VkDevice d, VkCommandPool p, const VkAllocationCallbacks* a) { ++g_destroyed; g_real_commands(d, p, a); }
static void count_queries(VkDevice d, VkQueryPool p, const VkAllocationCallbacks* a) { ++g_destroyed; g_real_queries(d, p, a); }

// 1c. what is let go while the work may still use it is kept until a wait succeeds: a buffer of a gathered batch, a replayed recording, the profiler's queries
static void what_is_let_go_early_is_kept(SyncCase& c) {
    VulkanDevice& dev = c.dev;
    dev.set_sync_timeout_ns(2'500'000'000);
    CHECK(dev.sync().ok && dev.deferred_buffers() == 0);
    Span gone = upload_floats(dev, std::vector<float>(64, 1.0f));
    CHECK(dev.set_batching(true).ok && dev.deferred_buffers() == 0);
    CHECK(queue_one_scale(dev, gone).ok);
    dev.free(gone.buf);
    CHECK_MSG(dev.deferred_buffers() == 1, "a buffer of an open batch was given back at once (%llu held)", (unsigned long long) dev.deferred_buffers());
    CHECK(dev.set_batching(false).ok && dev.sync().ok && dev.deferred_buffers() == 0);

    g_real_commands = dev.api().DestroyCommandPool;
    g_real_queries = dev.api().DestroyQueryPool;
    dev.api().DestroyCommandPool = count_commands;
    dev.api().DestroyQueryPool = count_queries;
    std::unique_ptr<Recording> rec;
    CHECK(dev.record_begin(dev.queue()).ok && queue_one_scale(dev, c.x).ok && dev.record_end(dev.queue(), rec).ok && dev.replay(dev.queue(), *rec).ok);
    dev.api().WaitForFences = wait_times_out;
    rec.reset();
    CHECK_MSG(g_destroyed == 0, "a recording's command pool was destroyed after a timeout");
    dev.api().WaitForFences = c.real;
    CHECK(dev.sync().ok && g_destroyed == 1);

    if (dev.profile_begin(16).ok) {   // a device without timestamps has no queries
        VulkanDevice::ProfReport rep;
        CHECK(queue_one_scale(dev, c.x).ok);
        dev.api().WaitForFences = wait_times_out;
        CHECK(!dev.profile_end(rep).ok);
        CHECK_MSG(g_destroyed == 1, "the query pool was destroyed after a timeout");
        dev.api().WaitForFences = c.real;
        CHECK(dev.sync().ok && g_destroyed == 2);
    }
    dev.api().DestroyCommandPool = g_real_commands;
    dev.api().DestroyQueryPool = g_real_queries;
}

// 2. a lost device: named, marked, and every later call refuses with the reason
static void a_lost_device_is_named(SyncCase& c) {
    VulkanDevice& dev = c.dev;
    CHECK(queue_one_scale(dev, c.x).ok);
    dev.api().WaitForFences = wait_device_lost;
    Outcome o = dev.sync();
    std::printf("device lost: %s\n", o.why.c_str());
    CHECK(!o.ok && has(o.why, "VK_ERROR_DEVICE_LOST") && has(o.why, "vkWaitForFences"));
    CHECK(dev.lost() && has(dev.lost_reason(), "VK_ERROR_DEVICE_LOST"));
    dev.api().WaitForFences = c.real;   // even with a healthy driver the device stays unusable
    Buffer b;
    const Outcome a = dev.alloc(64, false, b);
    const Outcome u = dev.upload(c.x.buf, 0, c.back.data(), 16, dev.queue());
    const Outcome s = queue_one_scale(dev, c.x);
    const Outcome y = dev.sync();
    for (const Outcome* r : {&a, &u, &s, &y}) CHECK(!r->ok && has(r->why, "unusable") && has(r->why, "VK_ERROR_DEVICE_LOST"));
    std::printf("after loss: alloc '%s'\n", a.why.c_str());
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    bool ok = false;
    const Span x = upload_floats(dev, std::vector<float>(64, 1.0f), &ok);
    CHECK(ok);
    SyncCase c{dev, dev.api().WaitForFences, x, {}};

    the_bound_a_device_opens_with(e);
    a_timeout_is_named(c);
    a_long_wait_is_cut_into_slices(c);
    what_is_let_go_early_is_kept(c);
    a_lost_device_is_named(c);
    return finish("vulkan_sync_test");
}
