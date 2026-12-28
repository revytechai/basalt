// src/backend/vulkan/vk_batch.cpp - command batching on the device's own queue (see Device::set_batching).
//
// Without batching every dispatch, copy and fill is its own queue submission: a command buffer begun behind a full barrier, one command, a vkQueueSubmit and a fence. A decode step of the
// Qwen4 model is some two thousand of them, and the host's time in submitting is most of the step. With batching on, the commands of the device's own queue are appended to one command buffer
// (the batch), each behind a pipeline barrier on the ones before it, and the batch is submitted as one: when something makes the host wait for the device (drain, an event's wait or poll, a
// download, an upload), when the host asks (flush), when the queue is to wait for an event (the wait goes in front of the NEXT batch, so the commands before it are not held back by it), when
// the batch reaches kMaxBatchCommands (the next command starts another), and when batching is turned off. An event recorded on the queue rides on the batch: its signal is part of the
// batch's submission, which follows every command in it. The commands, their barriers and their order are the immediate path's, so the results are its bits.
//
// Only the device's own queue batches: the copy and fetch queues of the expert stream stay as they were.
#include "vk_device.hpp"

namespace basalt::backend::vulkan_detail {

Outcome VulkanDevice::set_batching(bool on) {
    Outcome u = usable("set_batching");
    if (!u.ok) return u;
    Outcome o = not_while_recording("set_batching");
    if (!o.ok) return o;
    if (batching_ == on) return {};
    if (!(o = flush_all()).ok) return o;   // what was gathered is submitted before the mode changes
    batching_ = on;
    return {};
}

Outcome VulkanDevice::flush(Queue& queue) {
    VulkanQueue& q = as_queue(queue);
    return flush_batch(q);
}

Outcome VulkanDevice::flush_all() {
    if (!queue_.batch_open()) return {};   // the only queue that batches
    return flush_batch(queue_);
}

Outcome VulkanDevice::flush_batch(VulkanQueue& q) {
    if (!q.batch_open()) return {};
    // the batch is taken off the queue first: the submission below may drain, and a drain flushes what is open
    VkCommandBuffer cb = q.batch_cb;
    std::vector<SyncPoint> waits = std::move(q.batch_waits), signals = std::move(q.batch_signals);
    q.batch_cb = VK_NULL_HANDLE;
    q.batch_commands = 0;
    q.batch_waits.clear();
    q.batch_signals.clear();
    return submit_now(q, cb, waits, signals, true);
}

Outcome VulkanDevice::submit(VulkanQueue& q, VkCommandBuffer cb, const std::vector<SyncPoint>& waits, const std::vector<SyncPoint>& signals, bool fresh) {
    // Another Queue object over the SAME VkQueue (a device with one queue only: the copy queue is the compute queue itself): what the device's own queue has gathered goes to the
    // VkQueue first, as the calls came. Otherwise a copy that waits for an event whose signal is still in the gathered batch is submitted ahead of that signal, and the one VkQueue
    // waits for a signal that stands behind the wait in its own order. With two queues the copy queue waits on its own and nothing changes.
    if (&q != &queue_ && q.handle == queue_.handle) {
        Outcome f = flush_batch(queue_);
        if (!f.ok) return f;
    }
    if (!gathering() || &q != &queue_) return submit_now(q, cb, waits, signals, fresh);
    if (cb != VK_NULL_HANDLE && fresh && cb == q.batch_cb) {   // a command recorded into the open batch: it is gathered, not submitted
        ++q.batch_commands;
        q.batch_signals.insert(q.batch_signals.end(), signals.begin(), signals.end());
        return {};
    }
    if (cb == VK_NULL_HANDLE && fresh) {
        if (!waits.empty()) {
            // the queue is to wait for an event: what came before is submitted without the wait, and the wait starts the next batch, so only what follows it is held
            Outcome f = flush_batch(q);
            if (!f.ok) return f;
            q.batch_waits.insert(q.batch_waits.end(), waits.begin(), waits.end());
        }
        q.batch_signals.insert(q.batch_signals.end(), signals.begin(), signals.end());   // a signal follows everything gathered before it: it rides on the batch
        return {};
    }
    // anything else (a recording's replay) goes behind what is gathered, in order
    Outcome f = flush_batch(q);
    if (!f.ok) return f;
    return submit_now(q, cb, waits, signals, fresh);
}

}  // namespace basalt::backend::vulkan_detail
