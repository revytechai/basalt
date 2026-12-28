// src/backend/vulkan/vk_profile.cpp - what `model_run --profile` asks of the device: GPU time around each dispatch and copy of the compute queue (timestamp queries), and the host's counts
// and time in submitting and waiting.
//
// Every dispatch and copy on the device's own compute queue is its own queue submission here (begin a command buffer behind a full barrier, one command, submit): while profiling, two
// timestamps are written around the command, both at the bottom of the pipe (the first comes after the barrier, so it starts when the earlier work has finished, the second when the command has).
// The GPU's time in a command is their difference; the time between one command's end and the next one's start is the GPU waiting for the host to give it something.
#include "vk_device.hpp"
#include "vk_shaders.hpp"

#include <algorithm>

namespace basalt::backend::vulkan_detail {

namespace {
constexpr uint32_t kProfEventsMax = 1u << 16;   // the most commands one profile may ask room for
constexpr double kNsPerMsProf = 1e6;
}  // namespace

Outcome VulkanDevice::profile_begin(uint32_t max_events) {
    Outcome u = usable("profile_begin");
    if (!u.ok) return u;
    if (profiling_) return {false, "profile_begin: already profiling (profile_end first)"};
    if (max_events < 1 || max_events > kProfEventsMax) return {false, "profile_begin: max_events must be 1 to " + std::to_string(kProfEventsMax)};
    Outcome o = not_while_recording("profile_begin");
    if (!o.ok) return o;
    const uint32_t bits = pd_.families[pd_.queue_family].timestamp_bits;
    if (bits == 0 || !(pd_.limits.timestampPeriod > 0.0f)) return {false, "profile_begin: this device's compute queue family has no timestamps (timestampValidBits 0)"};
    if (!(o = drain()).ok) return o;
    VkQueryPoolCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2 * max_events;
    prof_capacity_ = max_events;
    VkResult r = api_.CreateQueryPool(device_, &qi, nullptr, &prof_pool_);
    if (r != VK_SUCCESS) return fail("vkCreateQueryPool", r);
    VkCommandBuffer cb = VK_NULL_HANDLE;
    CommandAccess unknown_access;
    unknown_access.unknown = true;
    o = begin_cb(queue_, cb, &unknown_access);
    if (o.ok) {
        api_.CmdResetQueryPool(cb, prof_pool_, 0, qi.queryCount);
        o = submit(queue_, cb, {}, {});
    }
    if (o.ok) o = drain();
    if (!o.ok) {
        let_go_of_queries();
        return o;
    }
    prof_events_ = 0;
    prof_dropped_ = 0;
    prof_labels_.clear();
    prof_submit0_ = submit_count_;
    prof_barriers0_ = barriers_recorded_;
    prof_unbarriered0_ = commands_unbarriered_;
    prof_dispatch0_ = dispatch_commands_;
    prof_copy0_ = copy_commands_;
    prof_sem0_ = semaphore_waits_;
    prof_fence_waits_ = prof_readbacks_ = prof_dispatch_ns_ = prof_submit_ns_ = prof_wait_ns_ = prof_readback_ns_ = 0;
    profiling_ = true;
    return {};
}

uint32_t VulkanDevice::prof_open(VkCommandBuffer cb, const VulkanQueue& q, const char* label) {
    if (!profiling_ || &q != &queue_) return UINT32_MAX;
    if (prof_events_ >= prof_capacity_) {
        ++prof_dropped_;
        return UINT32_MAX;
    }
    const uint32_t event = prof_events_++;
    prof_labels_.push_back(label);
    api_.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_pool_, 2 * event);
    return event;
}

void VulkanDevice::prof_close(VkCommandBuffer cb, uint32_t event) {
    if (event == UINT32_MAX) return;
    api_.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_pool_, 2 * event + 1);
}

void VulkanDevice::let_go_of_queries() {
    if (anything_pending()) kept_.push_back({.queries = prof_pool_});   // the drain timed out
    else api_.DestroyQueryPool(device_, prof_pool_, nullptr);
    prof_pool_ = VK_NULL_HANDLE;
}

Outcome VulkanDevice::profile_end(ProfReport& out) {
    if (!profiling_) return {false, "profile_end: profile_begin first"};
    Outcome o = drain();
    profiling_ = false;   // timing stops here, whatever follows
    out = ProfReport{};
    out.submits = submit_count_ - prof_submit0_;
    out.barriers = barriers_recorded_ - prof_barriers0_;
    out.unbarriered = commands_unbarriered_ - prof_unbarriered0_;
    out.dispatches = dispatch_commands_ - prof_dispatch0_;
    out.copies = copy_commands_ - prof_copy0_;
    out.fence_waits = prof_fence_waits_;
    out.sem_waits = semaphore_waits_ - prof_sem0_;
    out.readbacks = prof_readbacks_;
    out.dropped = prof_dropped_;
    out.host_dispatch_ms = (double) prof_dispatch_ns_ / kNsPerMsProf;
    out.host_submit_ms = (double) prof_submit_ns_ / kNsPerMsProf;
    out.host_wait_ms = (double) prof_wait_ns_ / kNsPerMsProf;
    out.host_readback_ms = (double) prof_readback_ns_ / kNsPerMsProf;
    const uint32_t n = prof_events_;
    std::vector<uint64_t> ts((size_t) 2 * n);
    if (o.ok && n > 0) {
        const VkResult r = api_.GetQueryPoolResults(device_, prof_pool_, 0, 2 * n, ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (r != VK_SUCCESS) o = fail("vkGetQueryPoolResults", r);
    }
    let_go_of_queries();
    if (!o.ok) return o;
    const uint32_t bits = pd_.families[pd_.queue_family].timestamp_bits;
    const uint64_t mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
    const double period = (double) pd_.limits.timestampPeriod;   // nanoseconds a tick
    const auto ticks = [&](uint64_t from, uint64_t to) { return (to - from) & mask; };   // modulo the counter's width
    double gap_ns = 0;
    for (uint32_t i = 0; i < n; ++i) {
        ProfSample s;
        s.label = prof_labels_[i];
        s.gpu_ns = (uint64_t) ((double) ticks(ts[2 * i], ts[2 * i + 1]) * period);
        out.samples.push_back(std::move(s));
        if (i > 0) {
            const uint64_t g = ticks(ts[2 * i - 1], ts[2 * i]);
            if (g <= mask / 2) gap_ns += (double) g * period;   // a start before the earlier end (a wrap the other way) is no gap
        }
    }
    if (n > 0) out.gpu_span_ms = (double) ticks(ts[0], ts[2 * (n - 1) + 1]) * period / kNsPerMsProf;
    out.gpu_gap_ms = gap_ns / kNsPerMsProf;
    return {};
}

}  // namespace basalt::backend::vulkan_detail
