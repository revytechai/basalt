// tests/backend/device_contract_test.cpp - what a Device promises, asserted on the recording device (tests/backend/
// recording_backend.hpp): queue priority, fill_async, bounded waits, and the three contracts of backend.hpp (a buffer outlives the
// queued work that uses it, a failed op fails its events and everything chained to them, queues are destroyed before the device
// and events before their queue). The same cases are what a real device must pass; the recording device is the oracle for the
// contract's meaning, not a proof of any backend.
#include "fake_backend.hpp"
#include "recording_backend.hpp"
#include "basalt/platform/clock.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define HAS(s, sub) CHECK((s).find(sub) != std::string::npos)

namespace {

// an event the default wait_for must poll: settled after `polls` calls of ready(), never when polls < 0
struct PollEvent : Event {
    explicit PollEvent(int n) : left(n) {}
    bool ready() const override { return left >= 0 && --left < 0; }
    Outcome wait() override { return {}; }
    mutable int left;
};

std::vector<unsigned char> read_back(Device& d, const Buffer& b, uint64_t bytes) {
    std::vector<unsigned char> v(bytes);
    CHECK(d.download(b, 0, v.data(), bytes, d.queue()).ok);
    return v;
}

}  // namespace

// queue priority: three levels, the default is Normal
static void the_queue_priorities() {
    fake::RecDevice dev;
    std::unique_ptr<Queue> a, b, c;
    CHECK(dev.make_queue(a, QueuePriority::High).ok);
    CHECK(dev.make_queue(b, QueuePriority::Low).ok);
    CHECK(dev.make_queue(c).ok);
    CHECK(dev.prios.size() == 3 && dev.prios[0] == QueuePriority::High && dev.prios[1] == QueuePriority::Low &&
          dev.prios[2] == QueuePriority::Normal);
}

// fill_async on a device that implements it: the pattern lands in the range and nowhere else; a misaligned range is refused
static void the_fill_async_of_a_device_that_has_it() {
    fake::RecDevice dev;
    Buffer buf;
    CHECK(dev.alloc(64, false, buf).ok);
    std::unique_ptr<Queue> q;
    CHECK(dev.make_queue(q).ok);
    CHECK(dev.fill_async(*q, buf, 8, 32, 0xAABBCCDDu).ok);
    std::unique_ptr<Event> e;
    CHECK(dev.record(*q, e).ok);
    CHECK(e->wait().ok);
    const std::vector<unsigned char> v = read_back(dev, buf, 64);
    for (int i = 0; i < 64; ++i) {
        const bool in = i >= 8 && i < 40;
        static const unsigned char kPattern[4] = {0xDD, 0xCC, 0xBB, 0xAA};   // 0xAABBCCDD, little-endian
        const unsigned char want = !in ? 0 : kPattern[(i - 8) % 4];
        CHECK(v[(size_t) i] == want);
    }
    CHECK(!dev.fill_async(*q, buf, 3, 8, 1).ok);
    CHECK(!dev.fill_async(*q, buf, 0, 6, 1).ok);
    e.reset();
    q.reset();
    dev.free(buf);
}

// fill_async on a device that does not: the default writes the same pattern through upload
static void the_fill_async_of_a_device_that_has_not() {
    fake::FakeDevice dev({}, {});
    Buffer buf;
    CHECK(dev.alloc(16, false, buf).ok);
    CHECK(dev.fill_async(dev.queue(), buf, 4, 8, 0x01020304u).ok);
    const std::vector<unsigned char> v = read_back(dev, buf, 16);
    const unsigned char want[16] = {0, 0, 0, 0, 4, 3, 2, 1, 4, 3, 2, 1, 0, 0, 0, 0};
    for (int i = 0; i < 16; ++i) CHECK(v[(size_t) i] == want[i]);
    CHECK(!dev.fill_async(dev.queue(), buf, 2, 4, 1).ok);
    CHECK(!dev.fill_async(dev.queue(), buf, 12, 8, 1).ok);
    std::vector<std::string> calls;   // an offset near the end of the number range: the sum of the two would wrap to a small number
    fake::Faults watched;
    watched.calls = &calls;
    fake::FakeDevice other({}, watched);
    CHECK(other.alloc(16, false, buf).ok);
    CHECK(!other.fill_async(other.queue(), buf, UINT64_MAX - 3, 8, 1).ok && calls.empty());
}

// a bounded wait: the default polls ready(), a timeout names the nanoseconds
static void the_bounded_wait() {
    PollEvent soon(3), never(-1);
    CHECK(soon.wait_for(1000000000ull).ok);
    const Outcome o = never.wait_for(1000000);
    CHECK(!o.ok);
    HAS(o.why, "1000000 ns");
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(!never.wait_for(1).ok);   // one nanosecond: one look, then the timeout
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1));
}

// and on the recording device: an event behind a host event nobody fired times out, then completes once fired
static void the_wait_on_the_recording_device() {
    fake::RecDevice dev;
    std::unique_ptr<Queue> q;
    CHECK(dev.make_queue(q).ok);
    std::unique_ptr<Event> host, after;
    CHECK(dev.signal_from_host(*q, host).ok);
    CHECK(dev.record(*q, after).ok);
    const Outcome o = after->wait_for(1);
    CHECK(!o.ok);
    HAS(o.why, "within 1 ns");
    const Outcome w = after->wait();   // never a hang: the device says it would never complete
    CHECK(!w.ok);
    HAS(w.why, "never complete");
    CHECK(host->fire().ok);
    CHECK(after->wait_for(1000000000ull).ok);
}

// contract 1: a buffer outlives the queued work that uses it; the caller holds it until an event covering the work completes
static void contract_the_buffer_outlives_the_work() {
    fake::RecDevice dev;
    Buffer buf;
    HostBuffer src;
    CHECK(dev.alloc(32, false, buf).ok && dev.alloc_host(32, src).ok);
    std::unique_ptr<Queue> bad, q;
    CHECK(dev.make_queue(bad).ok && dev.make_queue(q).ok);
    CHECK(dev.copy_async(*bad, buf, 0, src, 0, 32).ok);
    std::unique_ptr<Event> e;
    CHECK(dev.record(*bad, e).ok);
    dev.free(buf);   // under queued work: the breach is counted and the work fails rather than touching freed memory
    CHECK(dev.book().freed_in_use == 1);
    HAS(dev.book().last_breach, "freed with queued work");
    const Outcome o = e->wait();
    CHECK(!o.ok);
    HAS(o.why, "freed under queued work");
    dev.free_host(src);   // (the failed work poisoned `bad`; the rest runs on `q`)
    // freed after the covering event completed: no breach
    Buffer b2;
    HostBuffer s2;
    CHECK(dev.alloc(32, false, b2).ok && dev.alloc_host(32, s2).ok);
    std::unique_ptr<Event> e2;
    CHECK(dev.copy_async(*q, b2, 0, s2, 0, 32).ok && dev.record(*q, e2).ok);
    CHECK(e2->wait().ok);
    dev.free(b2);
    dev.free_host(s2);
    CHECK(dev.book().freed_in_use == 1);
    // a host buffer freed under a queued copy out of the device is a breach too
    Buffer b3;
    HostBuffer d3;
    CHECK(dev.alloc(16, false, b3).ok && dev.alloc_host(16, d3).ok);
    CHECK(dev.copy_async(*q, d3, 0, b3, 0, 16).ok);
    dev.free_host(d3);
    CHECK(dev.book().freed_in_use == 2);
    CHECK(!dev.sync().ok);   // `bad` stays failed: sync says so
    dev.free(b3);
    e.reset();
    e2.reset();
}

// contract 2: a failed op fails its events, a wait on one returns the error, and events chained to it fail too
static void contract_a_failed_op_fails_its_events() {
    fake::RecDevice dev;
    Buffer a, b;
    HostBuffer src;
    CHECK(dev.alloc(16, false, a).ok && dev.alloc(16, false, b).ok && dev.alloc_host(16, src).ok);
    unsigned char* s = static_cast<unsigned char*>(src.ptr);
    for (int i = 0; i < 16; ++i) s[i] = (unsigned char) (i + 1);
    std::unique_ptr<Queue> q1, q2;
    CHECK(dev.make_queue(q1).ok && dev.make_queue(q2).ok);
    dev.book().fail_data_op = 1;   // the first data op that runs fails
    CHECK(dev.copy_async(*q1, a, 0, src, 0, 16).ok);
    std::unique_ptr<Event> e1, e1b, e2;
    CHECK(dev.record(*q1, e1).ok);
    CHECK(dev.copy_async(*q1, a, 0, src, 0, 8).ok);   // after the failure on the same queue: skipped
    CHECK(dev.record(*q1, e1b).ok);
    CHECK(dev.wait(*q2, *e1).ok);                      // another queue waits on the failed event
    CHECK(dev.copy_async(*q2, b, 0, src, 0, 16).ok);
    CHECK(dev.record(*q2, e2).ok);
    const Outcome o1 = e1->wait();
    CHECK(!o1.ok);
    HAS(o1.why, "injected device fault");
    CHECK(e1->ready());                                // settled, though failed: a poll never hangs
    CHECK(!e1->wait_for(1000000000ull).ok);
    const Outcome ob = e1b->wait();
    CHECK(!ob.ok);
    const Outcome o2 = e2->wait();
    CHECK(!o2.ok);
    HAS(o2.why, "chained to a failed event");
    const std::vector<unsigned char> vb = read_back(dev, b, 16);
    for (unsigned char c : vb) CHECK(c == 0);          // the chained copy never ran
    const Outcome sy = dev.sync();
    CHECK(!sy.ok);
    e1.reset(); e1b.reset(); e2.reset(); q1.reset(); q2.reset();
    dev.free(a); dev.free(b); dev.free_host(src);
}

// contract 3: events before their queue, queues before the device
static void contract_the_order_of_destroys() {
    {
        auto device = std::make_unique<fake::RecDevice>();
        const std::shared_ptr<fake::Book> keep = device->shared_book();   // the counters outlive the device
        std::unique_ptr<Queue> q;
        std::unique_ptr<Event> e;
        CHECK(device->make_queue(q).ok && device->record(*q, e).ok);
        e.reset();
        q.reset();
        device.reset();
        CHECK(keep->order_violations == 0);
    }
    {
        fake::RecDevice dev;
        std::unique_ptr<Queue> q;
        std::unique_ptr<Event> e;
        CHECK(dev.make_queue(q).ok && dev.record(*q, e).ok);
        q.reset();   // the queue first, its event still alive
        CHECK(dev.book().order_violations == 1);
        HAS(dev.book().last_breach, "destroyed with events alive");
        e.reset();
    }
    {
        auto device = std::make_unique<fake::RecDevice>();
        const std::shared_ptr<fake::Book> keep = device->shared_book();
        std::unique_ptr<Queue> q;
        CHECK(device->make_queue(q).ok);
        device.reset();   // the device first, a queue still alive
        CHECK(keep->order_violations == 1);
        HAS(keep->last_breach, "device destroyed with queues alive");
        q.reset();
    }
}

int main() {
    the_queue_priorities();
    the_fill_async_of_a_device_that_has_it();
    the_fill_async_of_a_device_that_has_not();
    the_bounded_wait();
    the_wait_on_the_recording_device();
    contract_the_buffer_outlives_the_work();
    contract_a_failed_op_fails_its_events();
    contract_the_order_of_destroys();
    if (g_fail) return 1;
    std::printf("device_contract_test: ok\n");
    return 0;
}
