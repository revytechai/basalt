// tests/backend/vulkan_profile_test.cpp - the device's profiler (VulkanDevice::profile_begin / profile_end, what `model_run --profile` reads): a short known sequence of ops and copies on the
// compute queue, with the profiler on. The samples are one a dispatch and a copy, in order, labelled by their shader (the op) or "copy"; the counters agree with what was made (each
// command one queue submission; the download one readback that waited); every sample's GPU time is an integer of nanoseconds that is not past the span of the whole run, and the idle gaps are
// not negative. Outside begin and end nothing is timed, and a second begin or an end without a begin is refused.
#include "vulkan_test.hpp"

#include <algorithm>
#include <map>

using namespace vkt;

// not profiling: nothing is kept, and an end without a begin is refused with its reason
static void nothing_is_timed_outside_the_profiler(VulkanDevice& dev) {
    CHECK(!dev.profiling());
    {
        VulkanDevice::ProfReport none;
        const Outcome o = dev.profile_end(none);
        CHECK(!o.ok && has(o.why, "profile_begin"));
    }
    CHECK(dev.sync().ok);
}

// the profiled sequence: 3 scale, 2 add, 1 silu, 1 copy, then a download (one readback)
// 0 to go on, kSkipExit to skip the test, 1 when the run ended in a failure
static int the_profiled_sequence(VulkanDevice& dev, Queue& q, Span a, Span b, Span c, VulkanDevice::ProfReport& rep, uint64_t& submits_made) {
    const OpTable& t = dev.ops();
    CHECK(!dev.profile_begin(0).ok);   // no room asked for
    Outcome o = dev.profile_begin(64);
    if (!o.ok && has(o.why, "timestamp")) { std::printf("SKIP: %s\n", o.why.c_str()); return kSkipExit; }
    CHECK_MSG(o.ok, "profile_begin: %s", o.why.c_str());
    if (!o.ok) return 1;
    CHECK(dev.profiling());
    CHECK(!dev.profile_begin().ok);   // already profiling
    const uint64_t submits0 = dev.submit_count();
    for (int i = 0; i < 3; ++i) CHECK(t.scale(dev, q, a, 0.5f).ok);
    for (int i = 0; i < 2; ++i) CHECK(t.add(dev, q, a, b).ok);
    CHECK(t.silu(dev, q, c).ok);
    CHECK(dev.copy_async(q, b.buf, 0, a.buf, 0, 4096 * 4).ok);
    std::vector<float> out(4096);
    CHECK(dev.download(c.buf, 0, out.data(), out.size() * 4, q).ok);
    submits_made = dev.submit_count() - submits0;
    o = dev.profile_end(rep);
    CHECK_MSG(o.ok, "profile_end: %s", o.why.c_str());
    CHECK(!dev.profiling());
    if (!o.ok) return 1;
    return 0;
}

// the samples: the six dispatches (labelled by their shader's name) and two copies (copy_async's, and the download's own staging copy), in the order they were recorded
static void the_samples_of_the_run(const VulkanDevice::ProfReport& rep, uint64_t submits_made) {
    std::map<std::string, int> count;
    for (const auto& s : rep.samples) ++count[s.label];
    std::printf("profiled: %zu samples, %llu submits, %llu dispatches, %llu copies, %llu fence waits, %llu readbacks; gpu span %.4f ms, gaps %.4f ms\n", rep.samples.size(),
                (unsigned long long) rep.submits, (unsigned long long) rep.dispatches, (unsigned long long) rep.copies, (unsigned long long) rep.fence_waits,
                (unsigned long long) rep.readbacks, rep.gpu_span_ms, rep.gpu_gap_ms);
    for (const auto& [label, n] : count) std::printf("  %-20s %d\n", label.c_str(), n);
    CHECK(rep.dispatches == 6);                       // 3 + 2 + 1 (a dispatch each: scale, add, silu are one op one dispatch)
    CHECK(rep.copies == 1);                           // copy_async (the download's staging copy goes through the lower-level path, not copy_async)
    CHECK(count["copy"] == 2);                        // the copy_async, and the download's staging copy: both are timed
    // the label of every dispatch is the shader's own: the counts are the sequence's (3 scale, 2 add, 1 silu), not only their number (a profiler that called every dispatch "scale" passes a count alone)
    const auto n_of = [&count](const char* label) {
        const auto it = count.find(label);
        return it == count.end() ? 0 : it->second;
    };
    CHECK_MSG(n_of("scale") == 3, "the run made %d scale dispatch(es), not 3", n_of("scale"));
    CHECK_MSG(n_of("add") == 2, "the run made %d add dispatch(es), not 2", n_of("add"));
    CHECK_MSG(n_of("silu") == 1, "the run made %d silu dispatch(es), not 1", n_of("silu"));
    for (const auto& [label, n] : count) {
        CHECK_MSG(label == "scale" || label == "add" || label == "silu" || label == "copy", "an unexpected label: %s", label.c_str());
        CHECK(!label.empty() && n > 0);
    }
    int named = 0;
    for (const auto& [label, n] : count)
        if (label != "copy") named += n;
    CHECK(named == 6);                                // each dispatch has a label that is its shader's, no label is empty
    CHECK_MSG(rep.samples.size() == 8, "the run made %zu samples, not 8 (the six dispatches and the two copies)", rep.samples.size());
    CHECK(rep.submits == submits_made);               // each command is one queue submission
    CHECK(rep.readbacks == 1 && rep.fence_waits >= 1);   // the download drained the queue
    CHECK(rep.dropped == 0);
    // the times: every sample is within the span of the run, the gaps are not negative, and the span is not zero
    CHECK(rep.gpu_span_ms > 0);
    double sum_ms = 0;
    for (const auto& s : rep.samples) sum_ms += (double) s.gpu_ns / 1e6;
    CHECK(sum_ms <= rep.gpu_span_ms * 1.000001);
    CHECK(rep.gpu_gap_ms >= 0 && rep.gpu_gap_ms <= rep.gpu_span_ms * 1.000001);
    CHECK(sum_ms + rep.gpu_gap_ms <= rep.gpu_span_ms * 1.01);   // busy + idle covers the span (the clock of one queue)
    CHECK(rep.host_dispatch_ms > 0 && rep.host_submit_ms > 0);   // the host's time inside dispatch() and inside vkQueueSubmit (the copies' submits too)
    CHECK(rep.host_readback_ms > 0);
}

// after the end: nothing is timed, and a new begin starts from zero
static void after_the_end(VulkanDevice& dev, Queue& q, Span a) {
    const OpTable& t = dev.ops();
    const uint64_t d0 = dev.dispatch_commands();
    CHECK(t.scale(dev, q, a, 1.0f).ok);
    CHECK(dev.sync().ok);
    CHECK(dev.dispatch_commands() == d0 + 1);
    VulkanDevice::ProfReport again;
    CHECK(!dev.profile_end(again).ok);
    CHECK(dev.profile_begin(2).ok);   // room for two commands: the third, fourth and fifth are counted, not timed
    for (int i = 0; i < 5; ++i) CHECK(t.scale(dev, q, a, 1.0f).ok);
    CHECK(dev.profile_end(again).ok);
    CHECK(again.samples.size() == 2 && again.dispatches == 5 && again.dropped == 3 && again.samples[0].label.find("scale") != std::string::npos);
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const OpTable& t = dev.ops();
    if (!t.scale || !t.add || !t.silu) { std::printf("SKIP: the ops of the sequence are not in this device's table\n"); return kSkipExit; }
    Queue& q = dev.queue();
    const std::vector<float> host = random_floats(4096, -1.0f, 1.0f, 3);
    Span a = upload_floats(dev, host), b = upload_floats(dev, host), c = upload_floats(dev, host);

    VulkanDevice::ProfReport rep;
    nothing_is_timed_outside_the_profiler(dev);

    uint64_t submits_made = 0;
    const int rc = the_profiled_sequence(dev, q, a, b, c, rep, submits_made);
    if (rc != 0) return rc;

    the_samples_of_the_run(rep, submits_made);
    after_the_end(dev, q, a);
    for (Span* s : {&a, &b, &c}) dev.free(s->buf);
    return finish("vulkan_profile_test");
}
