// tests/backend/vulkan_batch_test.cpp - command batching on the device's queue (Device::set_batching, flush): the dispatches, copies and fills queued while it is on are gathered into one
// command buffer with a barrier between commands, and submitted together. What this holds fixed:
//   - the results are the immediate path's, bit for bit, on a chain of commands that each depend on the one before (scale, add, mul, silu, copy);
//   - the submits: the chain that is a submit a command immediately is a few submits batched (counted with VulkanDevice::submit_count);
//   - an event recorded in the middle of a batch completes for a host wait (the wait submits the batch), and the earlier work of a queue that then waits for the host is not held back by
//     that wait (an event recorded before signal_from_host completes while the host has not fired it), while the later work is;
//   - a run longer than the batch limit is split by count (kMaxBatchCommands) and still right, with more dispatches than the descriptor pool held;
//   - turning batching off submits what was gathered.
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"

#include <cmath>
#include <thread>

using namespace vkt;

namespace {

constexpr int kN = 4096;

struct Bufs {
    Span a, b, c;
};

Bufs make_bufs(Device& dev) {
    Bufs x;
    x.a = upload_floats(dev, random_floats(kN, -1.0f, 1.0f, 11));
    x.b = upload_floats(dev, random_floats(kN, -1.0f, 1.0f, 12));
    x.c = upload_floats(dev, random_floats(kN, -1.0f, 1.0f, 13));
    return x;
}

void free_bufs(Device& dev, Bufs& x) {
    for (Span* s : {&x.a, &x.b, &x.c}) dev.free(s->buf);
}

// 6 rounds of 6 commands, each reading what an earlier one wrote
bool chain(VulkanDevice& dev, const Bufs& x) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    for (int r = 0; r < 6; ++r) {
        if (!t.scale(dev, q, x.a, 0.75f).ok || !t.add(dev, q, x.a, x.b).ok || !t.mul(dev, q, x.c, x.a).ok || !t.add(dev, q, x.c, x.b).ok) return false;
        if (!dev.copy_async(q, x.b.buf, 0, x.c.buf, 0, (uint64_t) kN * 4).ok || !t.silu(dev, q, x.a).ok) return false;
    }
    return true;
}

std::vector<float> read(Device& dev, const Span& s) { return download_floats(dev, s); }

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

}  // namespace

// the chain, immediate and batched: the same bits, far fewer submits; false when the batching could not be turned on
static bool the_chain_immediate_and_batched(VulkanDevice& dev) {
    Bufs imm = make_bufs(dev);
    const uint64_t s0 = dev.submit_count();
    CHECK(chain(dev, imm));
    CHECK(dev.sync().ok);
    const uint64_t immediate_submits = dev.submit_count() - s0;
    const std::vector<float> want_a = read(dev, imm.a), want_b = read(dev, imm.b), want_c = read(dev, imm.c);

    Outcome o = dev.set_batching(true);
    CHECK_MSG(o.ok, "set_batching(true): %s", o.why.c_str());
    if (!o.ok) return false;
    Bufs bat = make_bufs(dev);
    const uint64_t s1 = dev.submit_count();
    CHECK(chain(dev, bat));
    CHECK(dev.submit_count() == s1);   // nothing is submitted until something needs it: the 36 commands are gathered
    CHECK(dev.sync().ok);
    const uint64_t batched_submits = dev.submit_count() - s1;
    CHECK(same_bits(read(dev, bat.a), want_a) && same_bits(read(dev, bat.b), want_b) && same_bits(read(dev, bat.c), want_c));
    std::printf("a chain of 36 commands: %llu submits immediate, %llu batched; the results are the same bits\n", (unsigned long long) immediate_submits, (unsigned long long) batched_submits);
    CHECK(immediate_submits >= 36 && batched_submits == 1);
    free_bufs(dev, imm);
    free_bufs(dev, bat);
    return true;
}

// a download in the middle of a batch flushes it (and the staging copy is part of the same flush)
static void a_download_in_the_middle_of_a_batch(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    Bufs x = make_bufs(dev);
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    std::vector<float> got(kN);
    CHECK(dev.download(x.a.buf, 0, got.data(), got.size() * 4, q).ok);
    const std::vector<float> start = random_floats(kN, -1.0f, 1.0f, 11);
    bool ok = true;
    for (int i = 0; i < kN; ++i) ok = ok && got[(size_t) i] == start[(size_t) i] * 2.0f;
    CHECK(ok);
    free_bufs(dev, x);
}

// an event recorded mid-batch completes for a host wait; the work after it, in the same batch, is still done
static void an_event_recorded_mid_batch(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    Bufs x = make_bufs(dev);
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    std::unique_ptr<Event> mid;
    CHECK(dev.record(q, mid).ok);
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    const Outcome w = mid->wait_for(5ull * 1000 * 1000 * 1000);
    CHECK_MSG(w.ok, "the event recorded in a batch must complete for a host wait: %s", w.why.c_str());
    CHECK(dev.sync().ok);
    const std::vector<float> got = read(dev, x.a), start = random_floats(kN, -1.0f, 1.0f, 11);
    bool ok = true;
    for (int i = 0; i < kN; ++i) ok = ok && got[(size_t) i] == start[(size_t) i] * 4.0f;
    CHECK(ok);
    mid.reset();
    free_bufs(dev, x);
}

// the queue waiting for the host (signal_from_host): the work before it runs without the wait, the work after it does not run until the host fires
static void the_queue_waiting_for_the_host(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    Bufs x = make_bufs(dev);
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    std::unique_ptr<Event> before;
    CHECK(dev.record(q, before).ok);
    std::unique_ptr<Event> from_host;
    CHECK(dev.signal_from_host(q, from_host).ok);
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    std::unique_ptr<Event> after;
    CHECK(dev.record(q, after).ok);
    // the host has not fired: the earlier work completes, the later does not
    CHECK_MSG(before->wait_for(5ull * 1000 * 1000 * 1000).ok, "the work before the queue's wait for the host must not be held by it");
    const Outcome held = after->wait_for(150ull * 1000 * 1000);
    CHECK_MSG(!held.ok, "the work after the queue's wait for the host ran before the host fired");
    CHECK(from_host->fire().ok);
    CHECK_MSG(after->wait_for(5ull * 1000 * 1000 * 1000).ok, "the work after the wait must run once the host fires");
    CHECK(dev.sync().ok);
    const std::vector<float> got = read(dev, x.a), start = random_floats(kN, -1.0f, 1.0f, 11);
    bool ok = true;
    for (int i = 0; i < kN; ++i) ok = ok && got[(size_t) i] == start[(size_t) i] * 4.0f;
    CHECK(ok);
    before.reset();
    after.reset();
    from_host.reset();
    free_bufs(dev, x);
}

// an upload with the commands in batches is gathered behind them: no submit and no wait of its own, and the bytes are there for the commands after it
static void an_upload_gathered_behind_the_commands(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    Bufs x = make_bufs(dev);
    CHECK(dev.sync().ok);
    const uint64_t u0 = dev.submit_count();
    const std::vector<float> fresh((size_t) kN, 3.0f);
    CHECK(dev.upload(x.a.buf, 0, fresh.data(), fresh.size() * 4, q).ok);
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    CHECK_MSG(dev.submit_count() == u0, "an upload in a batch submitted (%llu -> %llu)", (unsigned long long) u0, (unsigned long long) dev.submit_count());
    std::vector<float> back((size_t) kN);
    CHECK(dev.download(x.a.buf, 0, back.data(), back.size() * 4, q).ok);
    CHECK_MSG(dev.submit_count() == u0 + 1, "the upload, the op and the read are one submit (%llu -> %llu)", (unsigned long long) u0, (unsigned long long) dev.submit_count());
    bool same = true;
    for (float v : back) same = same && v == 6.0f;
    CHECK(same);
    free_bufs(dev, x);
}

// flush(): the batch is submitted now, and an empty flush does nothing
static void the_flush(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    Bufs x = make_bufs(dev);
    CHECK(dev.sync().ok);   // an upload with the commands in batches is gathered, not waited for: settle it before counting
    const uint64_t f0 = dev.submit_count();
    CHECK(dev.flush(q).ok && dev.submit_count() == f0);
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    CHECK(dev.submit_count() == f0);
    CHECK(dev.flush(q).ok);
    CHECK(dev.submit_count() == f0 + 1);
    CHECK(dev.flush(q).ok && dev.submit_count() == f0 + 1);
    CHECK(dev.sync().ok);
    free_bufs(dev, x);
}

// a run longer than the batch limit is split by count, more dispatches than the descriptor pool held: 5000 adds of 1 to a vector of 0, exact in f32
static void a_run_split_by_the_batch_limit(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    Span acc = upload_floats(dev, std::vector<float>(kN, 0.0f)), one = upload_floats(dev, std::vector<float>(kN, 1.0f));
    const uint64_t l0 = dev.submit_count();
    bool ok = true;
    for (int i = 0; i < 5000 && ok; ++i) ok = t.add(dev, q, acc, one).ok;
    CHECK(ok);
    CHECK(dev.sync().ok);
    const uint64_t splits = dev.submit_count() - l0;
    std::printf("5000 commands: %llu submits (the batch limit is %u commands)\n", (unsigned long long) splits, (unsigned) VulkanDevice::kMaxBatchCommands);
    CHECK(splits >= 2 && splits <= 4);
    const std::vector<float> got = read(dev, acc);
    bool all = true;
    for (float v : got) all = all && v == 5000.0f;
    CHECK(all);
    dev.free(acc.buf);
    dev.free(one.buf);
}

// turning batching off submits what was gathered, and the ops are immediate again
static void batching_off(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    Bufs x = make_bufs(dev);
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    const uint64_t b0 = dev.submit_count();
    CHECK(dev.set_batching(false).ok);
    CHECK(dev.submit_count() == b0 + 1);
    CHECK(!dev.batching());
    CHECK(t.scale(dev, q, x.a, 2.0f).ok);
    CHECK(dev.submit_count() == b0 + 2);
    CHECK(dev.sync().ok);
    const std::vector<float> got = read(dev, x.a), start = random_floats(kN, -1.0f, 1.0f, 11);
    bool ok = true;
    for (int i = 0; i < kN; ++i) ok = ok && got[(size_t) i] == start[(size_t) i] * 4.0f;
    CHECK(ok);
    free_bufs(dev, x);
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    const OpTable& t = dev.ops();
    if (!t.scale || !t.add || !t.mul || !t.silu) { std::printf("SKIP: the ops of the chain are not in this device's table\n"); return kSkipExit; }
    if (!the_chain_immediate_and_batched(dev)) return finish("vulkan_batch_test");
    a_download_in_the_middle_of_a_batch(dev);
    an_event_recorded_mid_batch(dev);
    the_queue_waiting_for_the_host(dev);
    an_upload_gathered_behind_the_commands(dev);
    the_flush(dev);
    a_run_split_by_the_batch_limit(dev);
    batching_off(dev);
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return finish("vulkan_batch_test");
}
