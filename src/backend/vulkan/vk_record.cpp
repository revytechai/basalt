// src/backend/vulkan/vk_record.cpp - command-buffer recording, the analogue of a CUDA graph.
//
// Between record_begin and record_end a queue's dispatches are written into one command buffer, each behind the memory barrier a
// separate submission would have had, with descriptor sets of their own that bind the buffers (not their contents), and nothing is
// submitted. replay submits the command buffer once; the next replay runs the same dispatches on whatever the buffers hold by then.
#include "vk_device.hpp"

#include "vk_common.hpp"

#include <algorithm>

namespace basalt::backend::vulkan_detail {

namespace {
constexpr uint32_t kMaxRecordedDispatches = 1024;   // descriptor sets a recording can hold
}  // namespace

VulkanRecording::~VulkanRecording() {
    if (owner != nullptr) owner->retire_recording(*this);
}

void VulkanDevice::retire_recording(VulkanRecording& r) {
    if (device_ == VK_NULL_HANDLE) return;
    bool done = true;
    if (r.in_flight) {   // bounded: what is queued must finish before its command buffer and sets go
        std::vector<VulkanQueue*> all = {&queue_};
        all.insert(all.end(), queues_.begin(), queues_.end());
        for (VulkanQueue* q : all)
            if (q->fences_used != 0 && api_.WaitForFences(device_, q->fences_used, q->fences.data(), VK_TRUE, sync_timeout_ns_) == VK_TIMEOUT) done = false;
    }
    if (!done) {
        kept_.push_back({.pool = r.pool, .sets = r.sets});   // the replay may still run: kept until a drain succeeds (its scratch is held back by free)
    } else {
        if (r.sets != VK_NULL_HANDLE) api_.DestroyDescriptorPool(device_, r.sets, nullptr);
        if (r.pool != VK_NULL_HANDLE) api_.DestroyCommandPool(device_, r.pool, nullptr);
    }
    for (Buffer& b : r.scratch) free(b);
    recordings_.erase(std::remove(recordings_.begin(), recordings_.end(), &r), recordings_.end());
    if (active_recording_ == &r) active_recording_ = nullptr;
    for (VulkanQueue* q : queues_) if (q->recording == &r) q->recording = nullptr;
    if (queue_.recording == &r) queue_.recording = nullptr;
}

Outcome VulkanDevice::record_begin(Queue& queue) {
    Outcome u = usable("record_begin");
    if (!u.ok) return u;
    VulkanQueue& q = as_queue(queue);
    if (active_recording_ != nullptr) return {false, "record_begin: a recording is already open"};
    if (!q.compute) return {false, "record_begin: this queue can only transfer: it cannot record dispatches"};
    auto rec = std::make_unique<VulkanRecording>();
    rec->owner = this;
    rec->family = q.family;
    recordings_.push_back(rec.get());
    VkCommandPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pi.queueFamilyIndex = q.family;
    VkResult r = api_.CreateCommandPool(device_, &pi, nullptr, &rec->pool);
    if (r != VK_SUCCESS) return fail("vkCreateCommandPool", r);
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = rec->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if ((r = api_.AllocateCommandBuffers(device_, &ai, &rec->cb)) != VK_SUCCESS) return fail("vkAllocateCommandBuffers", r);
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxRecordedDispatches * kMaxBindings};
    VkDescriptorPoolCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    di.maxSets = kMaxRecordedDispatches;
    di.poolSizeCount = 1;
    di.pPoolSizes = &size;
    if ((r = api_.CreateDescriptorPool(device_, &di, nullptr, &rec->sets)) != VK_SUCCESS) return fail("vkCreateDescriptorPool", r);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;   // no one-time flag: the buffer is replayed
    if ((r = api_.BeginCommandBuffer(rec->cb, &bi)) != VK_SUCCESS) return fail("vkBeginCommandBuffer", r);
    q.recording = rec.get();
    active_recording_ = rec.release();   // owned again by record_end's caller; kept in recordings_ meanwhile
    return {};
}

Outcome VulkanDevice::record_end(Queue& queue, std::unique_ptr<Recording>& out) {
    VulkanQueue& q = as_queue(queue);
    if (active_recording_ == nullptr || q.recording != active_recording_) return {false, "record_end: no recording is open on this queue"};
    std::unique_ptr<VulkanRecording> rec(active_recording_);
    active_recording_ = nullptr;
    q.recording = nullptr;
    const VkResult r = api_.EndCommandBuffer(rec->cb);
    if (r != VK_SUCCESS) return fail("vkEndCommandBuffer", r);
    rec->open = false;
    out = std::move(rec);
    return {};
}

Outcome VulkanDevice::replay(Queue& queue, Recording& recording) {
    Outcome u = usable("replay");
    if (u.ok) u = not_while_recording("replay");
    if (!u.ok) return u;
    VulkanRecording* rec = dynamic_cast<VulkanRecording*>(&recording);
    VulkanQueue& q = as_queue(queue);
    if (rec == nullptr || rec->owner != this) return {false, "replay: the recording is not one of this device"};
    if (rec->open) return {false, "replay: the recording is still open"};
    if (rec->family != q.family) return {false, "replay: the recording was made on another queue family"};
    if (rec->in_flight) {   // a command buffer is not resubmitted while it runs
        Outcome o = drain();
        if (!o.ok) return o;
    }
    q.host_sees_all = false;   // the recorded dispatches may write
    Outcome o = submit(q, rec->cb, {}, {}, false);
    if (o.ok) rec->in_flight = true;
    return o;
}

Outcome VulkanDevice::record_dispatch(VulkanQueue& q, ShaderId, const void* pipeline_ptr, const RecordDispatch& d) {
    VulkanRecording& rec = *q.recording;
    const Pipeline* p = static_cast<const Pipeline*>(pipeline_ptr);
    if (rec.dispatches >= kMaxRecordedDispatches) return {false, "record: a recording holds at most " + std::to_string(kMaxRecordedDispatches) + " dispatches"};
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = rec.sets;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkResult r = api_.AllocateDescriptorSets(device_, &ai, &set);
    if (r != VK_SUCCESS) return fail("vkAllocateDescriptorSets", r);
    write_descriptors(set, d.bindings, d.n_bindings);
    record_barrier(rec.cb, true);   // each dispatch sees the one before it
    api_.CmdBindPipeline(rec.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    api_.CmdBindDescriptorSets(rec.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, nullptr);
    api_.CmdPushConstants(rec.cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, d.push_bytes, d.push);
    api_.CmdDispatch(rec.cb, d.groups_x, d.groups_y, 1);
    ++rec.dispatches;
    return {};
}

}  // namespace basalt::backend::vulkan_detail
