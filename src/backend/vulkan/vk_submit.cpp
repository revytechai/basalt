// src/backend/vulkan/vk_submit.cpp - the Vulkan device's submissions and waits: failure and the lost device, the drain and sync, the command buffer of a call, the barriers between commands,
// the submit, and the timeline semaphores (events) with their parking and reaping. Moved out of vk_device.cpp with no change to a function.
#include "vk_device.hpp"

#include "vk_common.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::backend::vulkan_detail {

namespace {

constexpr uint32_t kCommandBuffersPerRound = 1;
// what a barrier on a queue that can only transfer may name
constexpr VkAccessFlags kTransferAccess = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
constexpr VkAccessFlags kComputeAccess = kTransferAccess | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
constexpr uint64_t kWaitSliceNs = 1'000'000'000ull;

// A bounded wait in slices of a second at most, each a beat of core::progress. The serve loop's watchdog (--stall-seconds) ends an engine whose request
// shows no beat; a prompt pass or a replay can keep the device busy for longer, and this wait has a bound and a named error of its own.
template <class Wait>
VkResult wait_in_slices(uint64_t ns, Wait&& wait) {
    for (;;) {
        const uint64_t slice = std::min(ns, kWaitSliceNs);
        const VkResult r = wait(slice);
        core::progress_beat();
        ns -= slice;
        if (r != VK_TIMEOUT || ns == 0) return r;
    }
}

// what to do about a device that did not answer within the bound
const char* timeout_advice(DeviceKind kind) {
    return kind == DeviceKind::Cpu
               ? ". This device is the CPU: it is too slow for this work, or it hangs. Start the program again, and use a graphics card or a shorter prompt"
               : ". The graphics card hangs, or something else keeps it busy. Start the program again; if this comes back, update the graphics driver";
}

}  // namespace

// ---- failure, waiting ------------------------------------------------------------------------------------------

Outcome VulkanDevice::usable(const char* what) const {
    if (lost()) return {false, std::string(what) + ": the device is unusable, it was lost earlier (" + lost_reason_ + ")"};
    return {};
}

Outcome VulkanDevice::fail(const char* call, VkResult r) {
    if (r == VK_ERROR_DEVICE_LOST && !lost()) {
        lost_reason_ = call_text(call, r);
        // said here, once: whoever called may pass the reason on, shorten it or drop it, and the server's log is where a restart is looked up
        log::error(kLogTag, "device %s: %s: the device is lost, nothing runs on it any more. The program must start again", desc_.name.c_str(), lost_reason_.c_str());
    }
    return {false, call_text(call, r) + (r == VK_ERROR_DEVICE_LOST ? ": the device is lost and unusable from here" : "")};
}

bool VulkanDevice::anything_pending() const {
    if (!retired_queues_.empty()) return true;
    if (queue_.fences_used != 0 || queue_.batch_open()) return true;   // a gathered batch is work too: it is submitted later
    for (const VulkanQueue* q : queues_)
        if (q->fences_used != 0) return true;
    return false;
}

Outcome VulkanDevice::drain() {
    Outcome u = usable("sync");
    if (!u.ok) return u;
    if (Outcome f = flush_all(); !f.ok) return f;   // the host is about to wait: what is gathered must be on its way
    std::vector<VulkanQueue*> all = {&queue_};
    all.insert(all.end(), queues_.begin(), queues_.end());
    for (VulkanQueue* q : all) {
        if (q->fences_used == 0) continue;
        if (profiling_) ++prof_fence_waits_;
        ProfTimer host_time(profiling_, prof_wait_ns_);
        const VkResult r = wait_in_slices(sync_timeout_ns_, [&](uint64_t ns) { return api_.WaitForFences(device_, q->fences_used, q->fences.data(), VK_TRUE, ns); });
        if (r == VK_TIMEOUT)
            return {false, "sync: the fences did not signal within " + std::to_string(sync_timeout_ns_ / kNsPerMs) +
                               " ms (VK_TIMEOUT); the work may still be running" + timeout_advice(desc_.kind)};
        if (r != VK_SUCCESS) return fail("vkWaitForFences", r);
    }
    for (VulkanQueue* q : all) q->completed = q->submitted;   // every fence signalled: all of every queue's submits are done
    for (VulkanQueue* q : all) {
        if (q->fences_used == 0) continue;
        if (VkResult rr = api_.ResetFences(device_, q->fences_used, q->fences.data()); rr != VK_SUCCESS) return fail("vkResetFences", rr);
        if (VkResult rr = api_.ResetCommandPool(device_, q->pool, 0); rr != VK_SUCCESS) return fail("vkResetCommandPool", rr);
        q->fences_used = q->cbs_used = 0;
    }
    if (VkResult rr = api_.ResetDescriptorPool(device_, desc_pool_, 0); rr != VK_SUCCESS) return fail("vkResetDescriptorPool", rr);
    desc_sets_used_ = 0;
    for (VulkanRecording* r : recordings_) r->in_flight = false;   // everything submitted is done
    release_deferred();
    reap_retired();
    return {};
}

Outcome VulkanDevice::not_while_recording(const char* what) const {
    if (active_recording_ != nullptr) return {false, std::string(what) + ": not allowed while recording (record_end first): a recording holds dispatches only"};
    return {};
}

Outcome VulkanDevice::sync() {
    Outcome r = not_while_recording("sync");
    if (r.ok) r = usable("sync");
    if (r.ok) r = show_host(queue_);
    for (VulkanQueue* q : queues_)
        if (r.ok) r = show_host(*q);
    return r.ok ? drain() : r;
}

// A signalled fence says that the device is done, not that the host sees what it wrote: that takes a barrier to the host stage (Vulkan specification, Synchronization, the note on fences and host access).
// A queue whose last command already was one gets no second one.
Outcome VulkanDevice::show_host(VulkanQueue& q) {
    if (q.host_sees_all) return {};   // (work that an earlier drain waited for counts as unseen: that drain had no barrier)
    VkCommandBuffer cb = VK_NULL_HANDLE;
    Outcome o = begin_cb(q, cb, nullptr);
    if (!o.ok) return o;
    record_host_barrier(cb, q.compute);
    o = submit(q, cb, {}, {});
    q.host_sees_all = o.ok;   // a barrier that was not submitted is asked for again
    return o;
}

Outcome VulkanDevice::behind_host_refusal(const VulkanQueue& q) const {
    return {false, "submit: " + std::to_string(q.fences_used) + " submissions are queued behind " + std::to_string(host_waits_open_) +
                       " host event(s) the host has not fired (the most that may queue is " + std::to_string(behind_host_limit_) + "): fire the event, or let it go, before queueing more"};
}

namespace {

bool any_overlap(const std::vector<AccessRange>& xs, const std::vector<AccessRange>& ys) {
    for (const AccessRange& x : xs)
        for (const AccessRange& y : ys)
            if (x.overlaps(y)) return true;
    return false;
}

/// Whether a command conflicts with the commands since the last barrier: it reads what one wrote, or writes what one read or wrote.
bool conflicts_with_pending(const CommandAccess& acc, const VulkanQueue& q) {
    return any_overlap(acc.reads, q.since_writes) || any_overlap(acc.writes, q.since_reads) || any_overlap(acc.writes, q.since_writes);
}

/// What the command touches joins the sets the next one is checked against (an unknown access is a wildcard: the next command is ordered after it).
void note_pending(VulkanQueue& q, const CommandAccess& acc) {
    if (acc.unknown) {
        q.since_writes.push_back(AccessRange{});
        return;
    }
    q.since_reads.insert(q.since_reads.end(), acc.reads.begin(), acc.reads.end());
    q.since_writes.insert(q.since_writes.end(), acc.writes.begin(), acc.writes.end());
}

}  // namespace

void VulkanDevice::order_before(VulkanQueue& q, VkCommandBuffer cb, const CommandAccess* acc, bool first) {
    const bool track = hazard_barriers_ && gathering() && &q == &queue_;
    const bool known = track && acc != nullptr && !acc->unknown && !first;   // otherwise today's behaviour: a barrier before the command (always before the first of a batch, which follows earlier submits)
    bool barrier_here = !known || q.host_writes_behind;
    if (known && !q.host_writes_behind) {
        barrier_here = conflicts_with_pending(*acc, q);
        if (barrier_here && drop_nth_ != 0 && ++hazard_seen_ == drop_nth_) barrier_here = false;   // the test hook: this hazard gets no barrier
    }
    if (barrier_here) {
        record_barrier(cb, q.compute, q.host_writes_behind);
        q.host_writes_behind = false;
        ++barriers_recorded_;
        q.since_reads.clear();
        q.since_writes.clear();
    } else {
        ++commands_unbarriered_;
    }
    if (track && acc != nullptr) note_pending(q, *acc);
}

Outcome VulkanDevice::begin_cb(VulkanQueue& q, VkCommandBuffer& cb, const CommandAccess* acc) {
    q.host_sees_all = false;   // the command this begins may write
    const bool batch = gathering() && &q == &queue_;   // batching on, or a host event open (nothing behind it can start before the host fires it)
    if (host_waits_open_ > 0) host_peak_.commands = std::max(host_peak_.commands, ++behind_commands_);   // counted where the work is made
    if (batch && q.batch_cb != VK_NULL_HANDLE) {
        // the open batch: this command is appended, behind a barrier on the ones before it where it conflicts with them (always, unless hazard barriers are on: the barrier is a pipeline
        // barrier inside the command buffer, not a wait of the queue); a batch past kMaxBatchCommands is submitted and this command starts the next
        if (q.batch_commands < kMaxBatchCommands) {
            cb = q.batch_cb;
            order_before(q, cb, acc, false);
            return {};
        }
        Outcome f = flush_batch(q);
        if (!f.ok) return f;
    }
    if (q.fences_used >= kMaxPendingSubmits) {
        // (with a host event open the queue is held behind it: a drain would wait on that, and the host fires it only after this call; the submissions queued behind it are capped)
        if (host_waits_open_ == 0) {
            Outcome o = drain();   // before the command buffer below is begun: a drain resets the pools
            if (!o.ok) return o;
        } else if (q.fences_used >= behind_host_limit_) {
            return behind_host_refusal(q);
        }
    }
    if (q.cbs.size() <= q.cbs_used) {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = q.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = kCommandBuffersPerRound;
        VkCommandBuffer made = VK_NULL_HANDLE;
        VkResult r = api_.AllocateCommandBuffers(device_, &ai, &made);
        if (r != VK_SUCCESS) return fail("vkAllocateCommandBuffers", r);
        q.cbs.push_back(made);
    }
    cb = q.cbs[q.cbs_used];
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult r = api_.BeginCommandBuffer(cb, &bi);
    if (r != VK_SUCCESS) return fail("vkBeginCommandBuffer", r);
    if (batch) {   // the first command of a batch: later commands go into this command buffer until it is flushed
        q.since_reads.clear();
        q.since_writes.clear();
    }
    order_before(q, cb, acc, true);
    if (batch) {
        q.batch_cb = cb;
        q.batch_commands = 0;
    }
    return {};
}

void VulkanDevice::record_barrier(VkCommandBuffer cb, bool compute, bool host_wrote) {
    if (barriers_elided_) return;   // the microbench's test hook (set_barriers_elided)
    // everything submitted before is visible to this work: one memory dependency, all stages, the accesses the queue has
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    const VkAccessFlags access = compute ? kComputeAccess : kTransferAccess;
    mb.srcAccessMask = access & (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    mb.dstAccessMask = access;
    VkPipelineStageFlags before = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (host_wrote) {
        // The host writes behind a submit that is already made, then signals a timeline semaphore (vkSignalSemaphore), and the device reads what it wrote.
        // READ in the Vulkan specification, chapter Synchronization (2026-12-24):
        //   - "Host Write Ordering Guarantees": a queue submission's first synchronization scope is its own execution on the host "and anything that happened-before it". So it covers earlier host writes only.
        //   - the note on submits and host writes: an explicit memory barrier may be needed "In the few circumstances where a submit does not occur between the host write and the device read access".
        //   - fences: the first access scope of a signal is "all memory access performed by the device".
        // CONCLUDED, not read: that a semaphore signalled by the host does not carry the host's writes either (the text of that signal's access scope was not looked up). If it did, this barrier would be
        // needless and harmless.
        before |= VK_PIPELINE_STAGE_HOST_BIT;
        mb.srcAccessMask |= VK_ACCESS_HOST_WRITE_BIT;
        ++host_write_barriers_;
        last_host_write_barrier_ = HostBarrier{before, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, mb.srcAccessMask, mb.dstAccessMask};
    }
    api_.CmdPipelineBarrier(cb, before, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VulkanDevice::record_host_barrier(VkCommandBuffer cb, bool compute) {
    // a semaphore or fence signal alone is not the host's visibility: the writes the device made (a shader's, a copy's) into memory the host reads are made available to the host stage here,
    // before the signal that follows this command, as vkWaitSemaphores returns
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    const VkAccessFlags access = compute ? kComputeAccess : kTransferAccess;
    mb.srcAccessMask = access & (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    api_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    ++host_barriers_;
    last_host_barrier_ = HostBarrier{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, mb.srcAccessMask, mb.dstAccessMask};
}

Outcome VulkanDevice::submit_now(VulkanQueue& q, VkCommandBuffer cb, const std::vector<SyncPoint>& waits, const std::vector<SyncPoint>& signals, bool fresh) {
    if (cb != VK_NULL_HANDLE && fresh) {
        VkResult r = api_.EndCommandBuffer(cb);
        if (r != VK_SUCCESS) return fail("vkEndCommandBuffer", r);
    }
    if (q.fences_used >= kMaxPendingSubmits) {
        // A drain waits for every fence and RESETS the command pools. A command buffer from begin_cb (cb, fresh) is begun and ended and not yet submitted: a reset here would empty it and the
        // submit would carry nothing (a silent loss of its commands). So a submit that carries one never drains: begin_cb drained before it began the buffer, or a host event held the queue
        // (and the count grew past the limit while it was open). The next begin_cb drains. A submit with no such buffer (a wait or a signal, a recording's replay, whose buffer is its own) may.
        const bool carries_pool_cb = cb != VK_NULL_HANDLE && fresh;
        if (host_waits_open_ > 0) {
            if (q.fences_used >= behind_host_limit_) return behind_host_refusal(q);
        } else if (!carries_pool_cb) {
            Outcome o = drain();
            if (!o.ok) return o;
        }
    }
    if (q.fences.size() <= q.fences_used) {
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence f = VK_NULL_HANDLE;
        VkResult r = api_.CreateFence(device_, &fi, nullptr, &f);
        if (r != VK_SUCCESS) return fail("vkCreateFence", r);
        q.fences.push_back(f);
    }
    std::vector<VkSemaphore> wait_sems, signal_sems;
    std::vector<uint64_t> wait_values, signal_values;
    std::vector<VkPipelineStageFlags> wait_stages;
    for (const SyncPoint& w : waits) {
        wait_sems.push_back(w.semaphore);
        wait_values.push_back(w.value);
        wait_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    for (const SyncPoint& s : signals) {
        signal_sems.push_back(s.semaphore);
        signal_values.push_back(s.value);
    }
    VkTimelineSemaphoreSubmitInfo ti{};
    ti.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    ti.waitSemaphoreValueCount = (uint32_t) wait_values.size();
    ti.pWaitSemaphoreValues = wait_values.data();
    ti.signalSemaphoreValueCount = (uint32_t) signal_values.size();
    ti.pSignalSemaphoreValues = signal_values.data();
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = (waits.empty() && signals.empty()) ? nullptr : &ti;
    si.waitSemaphoreCount = (uint32_t) wait_sems.size();
    si.pWaitSemaphores = wait_sems.data();
    si.pWaitDstStageMask = wait_stages.data();
    si.commandBufferCount = cb != VK_NULL_HANDLE ? 1 : 0;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = (uint32_t) signal_sems.size();
    si.pSignalSemaphores = signal_sems.data();
    VkResult r;
    {
        ProfTimer host_time(profiling_, prof_submit_ns_);
        r = api_.QueueSubmit(q.handle, 1, &si, q.fences[q.fences_used]);
    }
    if (r != VK_SUCCESS) return fail("vkQueueSubmit", r);
    ++submit_count_;
    note_submit_behind_host();   // the submissions made while a host event is open are counted
    ++q.submitted;
    ++q.fences_used;
    if (cb != VK_NULL_HANDLE && fresh) ++q.cbs_used;
    return {};
}

Outcome VulkanDevice::submit_sync(VulkanQueue& q, const std::vector<SyncPoint>& waits, const std::vector<SyncPoint>& signals) {
    return submit(q, VK_NULL_HANDLE, waits, signals);
}

// ---- timeline semaphores ---------------------------------------------------------------------------------------

Outcome VulkanDevice::new_timeline_semaphore(VkSemaphore& out) {
    reap_retired();
    if (!has_timeline_semaphores()) return {false, "the device has no timeline semaphores (Vulkan 1.2); events are not available"};
    VkSemaphoreTypeCreateInfo ti{};
    ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    ti.initialValue = 0;
    VkSemaphoreCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    ci.pNext = &ti;
    const VkResult r = api_.CreateSemaphore(device_, &ci, nullptr, &out);
    if (r != VK_SUCCESS) return fail("vkCreateSemaphore", r);
    return {};
}

void VulkanDevice::destroy_semaphore(VkSemaphore s) {
    if (s != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) api_.DestroySemaphore(device_, s, nullptr);
}

void VulkanDevice::release_event(VkSemaphore s, uint64_t value, bool host_side) {
    if (device_ == VK_NULL_HANDLE) return;
    (void) flush_all();   // a batch may still hold the signal (or the wait) this semaphore is named by: it is submitted before the semaphore can be let go
    uint64_t now = 0;
    if (host_side && api_.GetSemaphoreCounterValue(device_, s, &now) == VK_SUCCESS && now < value) {
        VkSemaphoreSignalInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        si.semaphore = s;
        si.value = value;
        api_.SignalSemaphore(device_, &si);   // raw: a lost device or not, the waiting submit must be let go
        host_wait_closed();   // an event let go unfired closes its wait here
    }
    // A semaphore with a signal still pending, or named by a submit still pending, must not be destroyed: the driver aborts.
    // So it is destroyed when every queue is idle and its value is reached, and otherwise parked until a later call finds that so.
    const bool idle = wait_fences_bounded();
    if (idle && semaphore_settled(s, value)) {
        destroy_semaphore(s);
        return;
    }
    retired_.push_back({s, value});
    log::warn(kLogTag, "an event was dropped while its signal is still pending: its semaphore is kept until the work is done");
}

bool VulkanDevice::wait_fences_bounded() {
    (void) flush_all();   // a gathered batch is submitted before the fences are waited for
    bool all = true;
    std::vector<VulkanQueue*> every = {&queue_};
    every.insert(every.end(), queues_.begin(), queues_.end());
    for (VulkanQueue* q : every)
        if (q->fences_used != 0 && api_.WaitForFences(device_, q->fences_used, q->fences.data(), VK_TRUE, sync_timeout_ns_) == VK_TIMEOUT) all = false;
    return all;
}

bool VulkanDevice::queues_idle() {
    if (!retired_queues_.empty()) reap_queues();
    if (!retired_queues_.empty()) return false;
    std::vector<VulkanQueue*> every = {&queue_};
    every.insert(every.end(), queues_.begin(), queues_.end());
    for (VulkanQueue* q : every)
        if (q->fences_used != 0 && api_.WaitForFences(device_, q->fences_used, q->fences.data(), VK_TRUE, 0) == VK_TIMEOUT) return false;
    return true;
}

bool VulkanDevice::semaphore_settled(VkSemaphore s, uint64_t value) {
    if (settled_lag_ != 0) {
        --settled_lag_;
        return false;
    }
    uint64_t now = 0;
    return api_.GetSemaphoreCounterValue(device_, s, &now) == VK_SUCCESS && now >= value;
}

void VulkanDevice::reap_queues() {
    retired_queues_.erase(std::remove_if(retired_queues_.begin(), retired_queues_.end(),
                                         [this](RetiredQueue& r) {
                                             if (r.pending != 0 && api_.WaitForFences(device_, r.pending, r.fences.data(), VK_TRUE, 0) == VK_TIMEOUT) return false;
                                             for (VkFence f : r.fences) api_.DestroyFence(device_, f, nullptr);
                                             api_.DestroyCommandPool(device_, r.pool, nullptr);
                                             return true;
                                         }),
                          retired_queues_.end());
}

void VulkanDevice::reap_retired() {
    reap_queues();
    if (retired_.empty() || !queues_idle()) return;
    retired_.erase(std::remove_if(retired_.begin(), retired_.end(),
                                  [this](const Retired& r) {
                                      if (!semaphore_settled(r.semaphore, r.value)) return false;
                                      destroy_semaphore(r.semaphore);
                                      return true;
                                  }),
                   retired_.end());
}

bool VulkanDevice::semaphore_reached(VkSemaphore s, uint64_t value) {
    if (lost()) return false;
    (void) flush_all();   // a signal still in a batch can never be reached by polling: submit what is gathered
    uint64_t now = 0;
    const VkResult r = api_.GetSemaphoreCounterValue(device_, s, &now);
    if (r != VK_SUCCESS) {
        fail("vkGetSemaphoreCounterValue", r);   // marks a lost device
        return false;
    }
    return now >= value;
}

Outcome VulkanDevice::semaphore_wait_for(VkSemaphore s, uint64_t value, uint64_t ns) {
    Outcome u = usable("wait_for");
    if (!u.ok) return u;
    if (Outcome f = flush_all(); !f.ok) return f;   // the signal may be in a batch not yet submitted
    VkSemaphoreWaitInfo wi{};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &s;
    wi.pValues = &value;
    ++semaphore_waits_;
    ProfTimer host_time(profiling_, prof_wait_ns_);
    const VkResult r = wait_in_slices(ns, [&](uint64_t slice) { return api_.WaitSemaphores(device_, &wi, slice); });
    if (r == VK_SUCCESS) gave_up_ = false;
    else if (ns >= kHostWaitLeastNs) gave_up_ = true;
    if (r == VK_TIMEOUT) return {false, "wait_for: event not complete within " + std::to_string(ns) + " ns (VK_TIMEOUT)" + timeout_advice(desc_.kind)};
    if (r != VK_SUCCESS) return fail("vkWaitSemaphores", r);
    return {};
}

Outcome VulkanDevice::semaphore_wait(VkSemaphore s, uint64_t value, const char* what) {
    Outcome u = usable(what);
    if (!u.ok) return u;
    if (Outcome f = flush_all(); !f.ok) return f;
    ++semaphore_waits_;
    VkSemaphoreWaitInfo wi{};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &s;
    wi.pValues = &value;
    ProfTimer host_time(profiling_, prof_wait_ns_);
    const VkResult r = wait_in_slices(sync_timeout_ns_, [&](uint64_t ns) { return api_.WaitSemaphores(device_, &wi, ns); });
    if (r == VK_TIMEOUT)
        return {false, std::string(what) + ": not signalled within " + std::to_string(sync_timeout_ns_ / kNsPerMs) + " ms (VK_TIMEOUT)" + timeout_advice(desc_.kind)};
    if (r != VK_SUCCESS) return fail("vkWaitSemaphores", r);
    return {};
}

Outcome VulkanDevice::semaphore_signal(VkSemaphore s, uint64_t value) {
    Outcome u = usable("fire");
    if (!u.ok) return u;
    VkSemaphoreSignalInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    si.semaphore = s;
    si.value = value;
    const VkResult r = api_.SignalSemaphore(device_, &si);
    if (r != VK_SUCCESS) return fail("vkSignalSemaphore", r);
    return {};
}

}  // namespace basalt::backend::vulkan_detail
