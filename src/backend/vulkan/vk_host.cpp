// src/backend/vulkan/vk_host.cpp - the device's second queues and host memory: make_queue, alloc_host, register_host, and the
// host buffer as an operand.
#include "vk_device.hpp"

#include "vk_common.hpp"

#include "basalt/log.hpp"

namespace basalt::backend::vulkan_detail {

// ---- queues, host memory, events -------------------------------------------------------------------------------

Outcome VulkanDevice::make_queue(std::unique_ptr<Queue>& out, QueuePriority priority) {
    Outcome u = usable("make_queue");
    if (!u.ok) return u;
    const QueuePlan& plan = pd_.queues;
    auto q = std::make_unique<VulkanQueue>();
    VkQueue handle = VK_NULL_HANDLE;
    uint32_t family = plan.compute_family;
    bool compute = true;
    switch (plan.second) {
    case SecondQueue::TransferFamily:
        family = plan.transfer_family;
        compute = false;
        api_.GetDeviceQueue(device_, family, 0, &handle);
        break;
    case SecondQueue::SecondQueueOfComputeFamily: api_.GetDeviceQueue(device_, family, 1, &handle); break;
    case SecondQueue::SameQueue: handle = queue_.handle; break;   // the work is ordered by the one queue
    }
    Outcome o = init_queue(*q, handle, family, compute);
    if (!o.ok) return o;
    q->requested = priority;
    const char* asked = priority == QueuePriority::High ? "high" : priority == QueuePriority::Low ? "low" : "normal";
    log::info(kLogTag, "make_queue: priority %s asked; %s", asked, priority_note_.c_str());
    queues_.push_back(q.get());
    out = std::move(q);
    return {};
}

Outcome VulkanDevice::alloc_host(uint64_t bytes, HostBuffer& out) {
    Outcome u = usable("alloc_host");
    if (!u.ok) return u;
    Buffer b;
    Outcome o = alloc_in(*host_pool_, bytes, b);   // host visible and coherent, cached when a type is
    if (!o.ok) return {false, "alloc_host: " + o.why};
    if (b.host == nullptr) {
        free(b);
        return {false, "alloc_host: the memory type of host buffers is not mapped"};
    }
    host_ids_[b.host] = b.id;
    out.ptr = b.host;
    out.bytes = bytes;
    out.device_readable = true;   // host-visible device memory: the device reads it where it is
    return {};
}

Outcome VulkanDevice::register_host(void* ptr, uint64_t bytes, HostBuffer& out) {
    Outcome u = usable("register_host");
    if (!u.ok) return u;
    if (!has_host_import())
        return {false, std::string("register_host: the device does not have ") + kExtHostImport + "; the arena is staged instead"};
    const uint64_t align = pd_.host_import_alignment;
    if (ptr == nullptr || bytes == 0 || reinterpret_cast<uintptr_t>(ptr) % align != 0 || bytes % align != 0)
        return {false, "register_host: the address and the size must be multiples of minImportedHostPointerAlignment (" +
                           std::to_string(align) + " bytes)"};
    VkMemoryHostPointerPropertiesEXT hp{};
    hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    VkResult r = api_.GetMemoryHostPointerPropertiesEXT(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hp);
    if (r != VK_SUCCESS) return fail("vkGetMemoryHostPointerPropertiesEXT", r);
    VkExternalMemoryBufferCreateInfo ei{};
    ei.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ei.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.pNext = &ei;
    bi.size = bytes;
    bi.usage = kBlockUsage;
    fill_sharing(bi);
    BufferInfo info;
    info.bytes = bytes;
    if ((r = api_.CreateBuffer(device_, &bi, nullptr, &info.own_buffer)) != VK_SUCCESS) return fail("vkCreateBuffer", r);
    VkMemoryRequirements req{};
    api_.GetBufferMemoryRequirements(device_, info.own_buffer, &req);
    const uint32_t bits = req.memoryTypeBits & hp.memoryTypeBits;
    int type = -1;
    for (uint32_t i = 0; i < pd_.memory.memoryTypeCount && type < 0; ++i)
        if (bits & (1u << i)) type = (int) i;
    if (type < 0) {
        api_.DestroyBuffer(device_, info.own_buffer, nullptr);
        return {false, "register_host: no memory type takes this host pointer for a storage buffer"};
    }
    VkImportMemoryHostPointerInfoEXT imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = ptr;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &imp;
    ai.allocationSize = bytes;
    ai.memoryTypeIndex = (uint32_t) type;
    if ((r = api_.AllocateMemory(device_, &ai, nullptr, &info.own_memory)) != VK_SUCCESS) {
        api_.DestroyBuffer(device_, info.own_buffer, nullptr);
        return fail("vkAllocateMemory (import)", r);
    }
    if ((r = api_.BindBufferMemory(device_, info.own_buffer, info.own_memory, 0)) != VK_SUCCESS) {
        release_info(info);
        return fail("vkBindBufferMemory", r);
    }
    const uint64_t id = next_id_++;
    buffers_[id] = info;
    host_ids_[ptr] = id;
    out.ptr = ptr;
    out.bytes = bytes;
    out.device_readable = true;
    return {};
}

void VulkanDevice::free_host(HostBuffer& h) {
    auto it = host_ids_.find(h.ptr);
    if (it != host_ids_.end()) {
        Buffer b;
        b.id = it->second;
        host_ids_.erase(it);
        free(b);
    }
    h = {};
}

Outcome VulkanDevice::host_as_buffer(const HostBuffer& h, Buffer& out) {
    auto it = host_ids_.find(h.ptr);
    if (it == host_ids_.end()) return {false, "the host buffer was not made by alloc_host or register_host on this device"};
    auto b = buffers_.find(it->second);
    if (b == buffers_.end()) return {false, "the host buffer was freed"};
    out.id = it->second;
    out.bytes = b->second.bytes;
    out.host = h.ptr;
    return {};
}

}  // namespace basalt::backend::vulkan_detail
