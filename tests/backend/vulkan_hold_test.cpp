// tests/backend/vulkan_hold_test.cpp - the GPU HELD: a queue that waits for the host (signal_from_host) with the host's writes behind it. The pipelined step records the next step's uploads (the
// token, the position, the n-gram rows) while the device still holds earlier work; what protects each is queue order and a staging slot that is not reused until the queue has drained. This holds
// the device and checks both:
//   - ROUNDS of "upload new values into ONE buffer, then a command that reads the buffer" are all gathered behind the held gate, the host's source memory is then overwritten, and after the gate
//     opens each round's command saw ITS values (no upload ran early, no staging memory was recycled under a queued copy);
//   - the same with the uploads and the reads split across flushes (a submit in the middle, what the layer flush of a decode step does);
//   - nothing behind the gate ran while it was held.
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"

#include <cstring>

using namespace vkt;

namespace {

constexpr int kRounds = 64, kM = 256;

bool round_trip(VulkanDevice& dev, bool flush_between) {
    const OpTable& t = dev.ops();
    Queue& q = dev.queue();
    Span in = upload_floats(dev, std::vector<float>((size_t) kM, 0.0f));
    Span out = upload_floats(dev, std::vector<float>((size_t) kRounds * kM, -7.0f));
    std::unique_ptr<Event> gate;
    CHECK(dev.signal_from_host(q, gate).ok);
    std::vector<float> src((size_t) kM);
    for (int r = 0; r < kRounds; ++r) {
        for (int i = 0; i < kM; ++i) src[(size_t) i] = (float) (r * 1000 + i);
        CHECK(dev.upload(in.buf, 0, src.data(), (uint64_t) kM * 4, q).ok);
        std::fill(src.begin(), src.end(), -1.0f);   // the host's own memory is free to change once the upload call returned
        CHECK(dev.copy_async(q, out.buf, (uint64_t) r * kM * 4, in.buf, 0, (uint64_t) kM * 4).ok);   // (destination, offset, source, offset, bytes)
        if (t.scale) CHECK(t.scale(dev, q, in, 1.0f).ok);   // a second reader and writer of the same buffer
        if (flush_between && r % 7 == 3) CHECK(dev.flush(q).ok);
    }
    std::unique_ptr<Event> after;
    CHECK(dev.record(q, after).ok);
    const Outcome held = after->wait_for(200ull * 1000 * 1000);
    CHECK_MSG(!held.ok, "the work behind the held gate ran before the host fired it");
    CHECK(gate->fire().ok);
    CHECK_MSG(after->wait_for(20ull * 1000 * 1000 * 1000).ok, "the work behind the gate did not run once the host fired");
    CHECK(dev.sync().ok);
    const std::vector<float> got = download_floats(dev, out);
    int wrong = 0, first = -1;
    for (int r = 0; r < kRounds; ++r)
        for (int i = 0; i < kM; ++i)
            if (got[(size_t) r * kM + i] != (float) (r * 1000 + i)) { if (first < 0) first = r; ++wrong; }
    CHECK_MSG(wrong == 0, "%d values read another round's data or stale memory (first round %d)", wrong, first);
    dev.free(in.buf);
    dev.free(out.buf);
    return wrong == 0;
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    CHECK(dev.set_batching(true).ok);
    const bool a = round_trip(dev, false);
    const bool b = round_trip(dev, true);
    std::printf("held gate: %d rounds of upload + read of one buffer, one submit: %s; flushed in between: %s\n", kRounds, a ? "each read saw its own values" : "WRONG", b ? "each read saw its own values" : "WRONG");
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return finish("vulkan_hold_test");
}
