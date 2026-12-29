// src/backend/vulkan/vk_device.cpp - the Vulkan device: memory pools, queues, bounded waits, host-device copies, dispatch.
#include "vk_device.hpp"

#include "vk_common.hpp"

#include "basalt/log.hpp"
#include "vk_shaders.hpp"

#include <algorithm>
#include <cstring>
#include <initializer_list>

namespace basalt::backend::vulkan_detail {

namespace {

constexpr float kQueuePriority = 1.0f;
constexpr float kQueuePriorities[2] = {kQueuePriority, kQueuePriority};
constexpr uint64_t kScratchMinBytes = 1ull << 20;   // the least the device's scratch buffer holds

}  // namespace

// ---- creation -------------------------------------------------------------------------------------------------

Outcome VulkanDevice::create(std::shared_ptr<Runtime> runtime, int index, const std::string& cache_dir, std::unique_ptr<VulkanDevice>& out, bool one_queue, bool pipeline_statistics,
                             const MatrixSupport* pretended) {
    std::unique_ptr<VulkanDevice> d(new VulkanDevice());
    d->one_queue_ = one_queue;
    d->pipeline_stats_ = pipeline_statistics;
    Outcome o = d->init(std::move(runtime), index, cache_dir, pretended);
    if (!o.ok) return o;
    out = std::move(d);
    return {};
}

// the listed device this one is made on, its limits checked
Outcome VulkanDevice::select_device(std::shared_ptr<Runtime> runtime, int index) {
    runtime_ = std::move(runtime);
    if (index < 0 || index >= (int) runtime_->devices.size())
        return {false, "device " + std::to_string(index) + " not found (" + std::to_string(runtime_->devices.size()) + " listed)"};
    index_ = index;
    pd_ = runtime_->devices[index];
    if (one_queue_) pd_.queues = single_queue_plan(pd_.queue_family);   // this device's own copy of the plan: the listing keeps what the card offers
    desc_ = pd_.desc;
    sync_timeout_ns_ = default_sync_timeout_ns(desc_.kind);
    api_ = runtime_->api;
    if (pd_.limits.maxComputeWorkGroupInvocations < kWorkgroupSize || pd_.limits.maxComputeWorkGroupSize[0] < kWorkgroupSize)
        return {false, "the shaders need workgroups of " + std::to_string(kWorkgroupSize) + " invocations; the device allows " +
                           std::to_string(pd_.limits.maxComputeWorkGroupInvocations)};
    return {};
}

// queues: the compute family with one or two queues, and a transfer-only family when the plan names one. `use_global`: the second queue is asked for at VK_KHR_global_priority HIGH
// (`global` is its create info, which the queue's own points to)
void VulkanDevice::plan_queue_infos(const QueuePlan& plan, std::vector<VkDeviceQueueCreateInfo>& qi, VkDeviceQueueGlobalPriorityCreateInfoKHR& global, bool& use_global) {
    VkDeviceQueueCreateInfo one{};
    one.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    one.queueFamilyIndex = plan.compute_family;
    one.queueCount = plan.compute_queues;
    one.pQueuePriorities = kQueuePriorities;
    qi.push_back(one);
    if (plan.second == SecondQueue::TransferFamily) {
        VkDeviceQueueCreateInfo t = one;
        t.queueFamilyIndex = plan.transfer_family;
        t.queueCount = 1;
        qi.push_back(t);
        sharing_families_[0] = plan.compute_family;   // buffers are used on both families: concurrent sharing
        sharing_families_[1] = plan.transfer_family;
        sharing_count_ = 2;
    }
    // the second queue's priority: VK_KHR_global_priority HIGH where the device has it and the process may ask, else the queue
    // priority floats alone (every queue 1.0). One spare queue means one level for it: make_queue records what it was asked.
    if (plan.second == SecondQueue::SameQueue) {
        priority_note_ = "one queue only (the compute queue): copies share it, so no separate priority";
    } else if (!pd_.global_priority) {
        priority_note_ = std::string("no ") + kExtGlobalPriority + ": queue priority floats only (every queue 1.0); the priority asked of make_queue is recorded, one level per device";
    } else {
        use_global = true;
        (plan.second == SecondQueue::TransferFamily ? qi[1] : qi[0]).pNext = &global;
    }
}

std::vector<const char*> VulkanDevice::device_extensions(bool use_global) const {
    std::vector<const char*> extensions;
    if (use_global) extensions.push_back(kExtGlobalPriority);
    if (pd_.host_import) extensions.push_back(kExtHostImport);
    if (pd_.memory_budget) extensions.push_back(kExtMemoryBudget);
    if (pd_.integer_dot_ext) extensions.push_back(kExtIntegerDot);
    if (pd_.matrix.usable()) extensions.push_back(kExtCooperativeMatrix);
    return extensions;
}

// vkCreateDevice with the queues, the extensions and the features the plan names, and without the global priority when it is refused
Outcome VulkanDevice::create_logical_device() {
    const QueuePlan& plan = pd_.queues;
    std::vector<VkDeviceQueueCreateInfo> qi;
    VkDeviceQueueGlobalPriorityCreateInfoKHR global{};
    global.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
    global.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
    bool use_global = false;
    plan_queue_infos(plan, qi, global, use_global);
    std::vector<const char*> extensions = device_extensions(use_global);
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR statistics{};
    if (pipeline_stats_) pipeline_stats_ = prepare_pipeline_statistics(statistics);
    if (pipeline_stats_) extensions.push_back(kExtPipelineExecutable);
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.timelineSemaphore = pd_.timeline_semaphores ? VK_TRUE : VK_FALSE;
    f12.bufferDeviceAddress = pd_.buffer_address ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceShaderIntegerDotProductFeatures dotf{};
    dotf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    dotf.shaderIntegerDotProduct = VK_TRUE;
    VkDeviceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    // the features the device is created with: timeline semaphores (events), the integer dot product (the Q8_0 matvec), and all that a kind of matrix kernel needs (fp16, int8) or none of it
    const void* chain = nullptr;
    if (pd_.integer_dot) chain = &dotf;
    const bool matrix = pd_.matrix.usable();
    VkPhysicalDeviceMaintenance4Features m4f{};
    m4f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
    m4f.maintenance4 = VK_TRUE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{};
    cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    cmf.cooperativeMatrix = VK_TRUE;
    cmf.pNext = &m4f;
    if (matrix) {
        m4f.pNext = const_cast<void*>(chain);
        chain = &cmf;
        f12.vulkanMemoryModel = VK_TRUE;
        f12.shaderFloat16 = pd_.matrix.fp16_kernels() ? VK_TRUE : VK_FALSE;
        f12.shaderInt8 = f12.storageBuffer8BitAccess = pd_.matrix.int8_head() ? VK_TRUE : VK_FALSE;
    }
    matrix_on_ = {matrix, f12.shaderFloat16 == VK_TRUE, f12.shaderInt8 == VK_TRUE, f12.storageBuffer8BitAccess == VK_TRUE};
    if (pd_.timeline_semaphores || pd_.buffer_address || matrix) { f12.pNext = const_cast<void*>(chain); chain = &f12; }
    if (pipeline_stats_) { statistics.pNext = const_cast<void*>(chain); chain = &statistics; }
    ci.pNext = chain;
    ci.queueCreateInfoCount = (uint32_t) qi.size();
    ci.pQueueCreateInfos = qi.data();
    ci.enabledExtensionCount = (uint32_t) extensions.size();
    ci.ppEnabledExtensionNames = extensions.data();
    VkResult r = api_.CreateDevice(pd_.handle, &ci, nullptr, &device_);
    if (use_global && r != VK_SUCCESS) {   // not permitted for this process (or refused): the same device without it
        (plan.second == SecondQueue::TransferFamily ? qi[1] : qi[0]).pNext = nullptr;
        extensions.erase(extensions.begin());
        ci.enabledExtensionCount = (uint32_t) extensions.size();
        ci.ppEnabledExtensionNames = extensions.data();
        priority_note_ = std::string(kExtGlobalPriority) + " HIGH was refused (" + call_text("vkCreateDevice", r) + "): queue priority floats only (every queue 1.0)";
        use_global = false;
        r = api_.CreateDevice(pd_.handle, &ci, nullptr, &device_);
    }
    if (r != VK_SUCCESS) return {false, call_text("vkCreateDevice", r)};
    if (use_global) priority_note_ = std::string("the second queue is at ") + kExtGlobalPriority + " HIGH; the priority asked of make_queue is recorded, one level per device";
    timeline_ = pd_.timeline_semaphores;
    address_ = pd_.buffer_address;
    int8_dot_hw_ = pd_.integer_dot;
    use_int8_dot_ = has_int8_dot_usable();
    budget_ext_ = pd_.memory_budget;
    use_budget_ = budget_ext_ && !pd_.desc.caps.budget_ignored;
    return {};
}

Outcome VulkanDevice::load_device_functions() {
#define X(name)                                                                                                     \
    api_.name = reinterpret_cast<PFN_vk##name>(api_.GetDeviceProcAddr(device_, "vk" #name));                       \
    if (api_.name == nullptr) return {false, std::string("vkGetDeviceProcAddr: the device has no vk") + #name};
    BASALT_VK_DEVICE_FUNCTIONS(X)
#undef X
#define X(name) api_.name = reinterpret_cast<PFN_vk##name>(api_.GetDeviceProcAddr(device_, "vk" #name));
    BASALT_VK_DEVICE_OPTIONAL_FUNCTIONS(X)
#undef X
    address_ = address_ && api_.GetBufferDeviceAddress != nullptr;
    if (pipeline_stats_) load_pipeline_statistics();
    return {};
}

// the compute queue, the descriptor pool, and the pools of device and host memory
Outcome VulkanDevice::open_queue_and_pools() {
    const QueuePlan& plan = pd_.queues;
    queue_.owner = this;
    VkQueue compute_queue = VK_NULL_HANDLE;
    api_.GetDeviceQueue(device_, plan.compute_family, 0, &compute_queue);
    Outcome o = init_queue(queue_, compute_queue, plan.compute_family, true);
    if (!o.ok) return o;
    log::info(kLogTag, "device %s: the copy queue is %s", desc_.name.c_str(), second_queue_name(plan.second));

    // a set a dispatch, until the next drain: kMaxPendingSubmits submits between drains when each is a dispatch, and a batch holds as many dispatches as it holds commands
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxDescriptorSets * kMaxBindings};
    VkDescriptorPoolCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    di.maxSets = kMaxDescriptorSets;
    di.poolSizeCount = 1;
    di.pPoolSizes = &size;
    VkResult r = api_.CreateDescriptorPool(device_, &di, nullptr, &desc_pool_);
    if (r != VK_SUCCESS) return {false, call_text("vkCreateDescriptorPool", r)};

    // the pools: device buffers, and the host-visible memory staging uses (the same pool when one memory type serves both)
    if (!(o = make_pool(PoolKind::Device, device_pool_)).ok) return o;
    if (!(o = make_pool(PoolKind::Host, host_pool_)).ok) return o;
    return {};
}

Outcome VulkanDevice::init(std::shared_ptr<Runtime> runtime, int index, const std::string& cache_dir, const MatrixSupport* pretended) {
    Outcome o = select_device(std::move(runtime), index);
    if (!o.ok) return o;
    if (pretended != nullptr) pd_.matrix.keep_only(*pretended);   // the device is made with no feature that the test takes away
    if (!(o = create_logical_device()).ok) return o;
    if (!(o = load_device_functions()).ok) return o;
    load_pipeline_cache(cache_dir);
    if (!(o = open_queue_and_pools()).ok) return o;
    apply_binding_limit();
    reduce_mode_ = pd_.subgroup_arithmetic ? ReduceMode::Subgroup : ReduceMode::Shared;
    free_bytes();   // sets the caps' free memory and where it comes from
    if (pretended != nullptr) pd_.matrix = *pretended;   // what the planner reads: also a shape or a feature that the device does not have
    return {};
}

Outcome VulkanDevice::init_queue(VulkanQueue& q, VkQueue handle, uint32_t family, bool compute) {
    q.owner = this;
    q.handle = handle;
    q.family = family;
    q.compute = compute;
    VkCommandPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pi.queueFamilyIndex = family;
    const VkResult r = api_.CreateCommandPool(device_, &pi, nullptr, &q.pool);
    if (r != VK_SUCCESS) return {false, call_text("vkCreateCommandPool", r)};
    return {};
}

void VulkanDevice::retire_queue(VulkanQueue& q) {
    if (q.pool == VK_NULL_HANDLE) return;
    // bounded, and also after a lost device (a real one answers at once): destroying what a running queue still holds is a crash.
    // When the wait times out a submit is still pending, and its command pool and fences are kept (leaked) and said so, not destroyed
    if (q.fences_used != 0 && api_.WaitForFences(device_, q.fences_used, q.fences.data(), VK_TRUE, sync_timeout_ns_) == VK_TIMEOUT) {
        log::error(kLogTag, "a queue was let go with %u submit(s) still pending after %llu ms: its command pool and fences are kept, not destroyed",
                   q.fences_used, (unsigned long long) (sync_timeout_ns_ / kNsPerMs));
        retired_queues_.push_back({q.pool, std::move(q.fences), q.fences_used});
        q.pool = VK_NULL_HANDLE;
        q.fences.clear();
        q.cbs.clear();
        q.cbs_used = q.fences_used = 0;
        return;
    }
    for (VkFence f : q.fences) api_.DestroyFence(device_, f, nullptr);
    q.fences.clear();
    api_.DestroyCommandPool(device_, q.pool, nullptr);
    q.pool = VK_NULL_HANDLE;
    q.cbs.clear();
    q.cbs_used = q.fences_used = 0;
}

VulkanQueue::~VulkanQueue() {
    if (owner == nullptr) return;
    owner->forget_queue(this);
    owner->retire_queue(*this);
    auto& all = owner->queues_;
    all.erase(std::remove(all.begin(), all.end(), this), all.end());
}

VulkanDevice::~VulkanDevice() {
    if (device_ == VK_NULL_HANDLE) return;
    // a bounded drain first: work that is still pending after it can never be ended from here (nothing will complete what it waits
    // for), and freeing what it uses, or the device under it, aborts the driver. That is logged and leaked, never destroyed.
    const bool idle = wait_fences_bounded();
    reap_retired();
    if (!idle || !retired_queues_.empty() || !retired_.empty()) {
        log::error(kLogTag, "device %s let go with work still pending (%zu parked event semaphore(s), %zu queue(s) kept): the device, its memory "
                   "and its queues are leaked, not destroyed", desc_.name.c_str(), retired_.size(), retired_queues_.size());
        queue_.owner = nullptr;
        for (auto& p : pools_) (void) p.release();
        new std::shared_ptr<Runtime>(runtime_);   // the instance outlives the device it could not destroy
        return;
    }
    retire_queue(queue_);
    queue_.owner = nullptr;   // the member is destroyed with the device, after the device is gone
    destroy_kept();
    for (const BufferInfo& b : deferred_) release_info(b);
    deferred_.clear();
    std::vector<BufferInfo> rest;
    for (auto& kv : buffers_) rest.push_back(kv.second);
    for (const BufferInfo& b : rest) release_info(b);
    buffers_.clear();
    destroy_pipelines();
    save_pipeline_cache();
    if (cache_ != VK_NULL_HANDLE) api_.DestroyPipelineCache(device_, cache_, nullptr);
    pools_.clear();   // each pool's suballocator drops its blocks
    if (desc_pool_ != VK_NULL_HANDLE) api_.DestroyDescriptorPool(device_, desc_pool_, nullptr);
    api_.DestroyDevice(device_, nullptr);
}

// ---- memory ---------------------------------------------------------------------------------------------------

void VulkanDevice::fill_sharing(VkBufferCreateInfo& bi) {
    if (sharing_count_ == 2) {
        bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi.queueFamilyIndexCount = sharing_count_;
        bi.pQueueFamilyIndices = sharing_families_;
    } else {
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }
}

Outcome VulkanDevice::make_pool(PoolKind kind, Pool*& out) {
    // the memory types a block buffer can be bound to: read from a probe buffer of the block's usage
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = kMinBufferAlignment;
    bi.usage = block_usage();
    fill_sharing(bi);
    VkBuffer probe = VK_NULL_HANDLE;
    VkResult r = api_.CreateBuffer(device_, &bi, nullptr, &probe);
    if (r != VK_SUCCESS) return {false, call_text("vkCreateBuffer", r)};
    VkMemoryRequirements req{};
    api_.GetBufferMemoryRequirements(device_, probe, &req);
    api_.DestroyBuffer(device_, probe, nullptr);

    const VkPhysicalDeviceMemoryProperties& mem = pd_.memory;
    constexpr VkMemoryPropertyFlags kLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags kVisible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // device buffers: device local, not host visible when such a type exists. Staging and host buffers: host visible and
    // coherent, not device local when such a type exists, and cached when one is (the host reads results from it). Each
    // falls back to any type that has the required flags.
    const VkMemoryPropertyFlags need = kind == PoolKind::Device ? kLocal : kVisible;
    const VkMemoryPropertyFlags avoid = kind == PoolKind::Device ? (VkMemoryPropertyFlags) VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : kLocal;
    constexpr int kScoreClean = 2, kScoreCached = 1;
    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mem.memoryTypes[i].propertyFlags;
        if (!(req.memoryTypeBits & (1u << i)) || (f & need) != need) continue;
        const int score = ((f & avoid) == 0 ? kScoreClean : 0) +
                          (kind == PoolKind::Host && (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? kScoreCached : 0);
        if (score > best_score) { best = (int) i; best_score = score; }
    }
    if (best < 0) return {false, std::string("no memory type for ") + (kind == PoolKind::Device ? "device buffers" : "host-visible buffers")};
    for (const std::unique_ptr<Pool>& p : pools_)
        if (p->memory_type == (uint32_t) best) { out = p.get(); return {}; }

    auto pool = std::make_unique<Pool>();
    Pool* raw = pool.get();
    raw->memory_type = (uint32_t) best;
    raw->host_visible = (mem.memoryTypes[best].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const uint64_t heap = mem.memoryHeaps[mem.memoryTypes[best].heapIndex].size;
    const uint64_t max_block = std::min({pd_.max_allocation_bytes, pd_.max_buffer_bytes, heap});
    const uint64_t alignment = std::max<uint64_t>({kMinBufferAlignment, pd_.limits.minStorageBufferOffsetAlignment, req.alignment});
    raw->sub = std::make_unique<Suballocator>(
        alignment, max_block, [this, raw](uint32_t index, uint64_t bytes) { return make_block(*raw, index, bytes); },
        [this, raw](uint32_t index) {
            Block& b = raw->blocks[index];
            if (b.buffer != VK_NULL_HANDLE) api_.DestroyBuffer(device_, b.buffer, nullptr);
            if (b.memory != VK_NULL_HANDLE) {
                if (b.mapped != nullptr) api_.UnmapMemory(device_, b.memory);
                api_.FreeMemory(device_, b.memory, nullptr);
            }
        });
    pools_.push_back(std::move(pool));
    out = raw;
    return {};
}

Outcome VulkanDevice::make_block(Pool& p, uint32_t index, uint64_t bytes) {
    Block blk;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = bytes;
    ai.memoryTypeIndex = p.memory_type;
    VkMemoryAllocateFlagsInfo flags{};   // a block whose buffers are asked for their device address is allocated for it
    if (address_) {
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        ai.pNext = &flags;
    }
    VkResult r = api_.AllocateMemory(device_, &ai, nullptr, &blk.memory);   // the pools' only vkAllocateMemory
    if (r != VK_SUCCESS) return fail("vkAllocateMemory", r);
    ++memory_blocks_;
    allocated_bytes_ += bytes;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = block_usage();
    fill_sharing(bi);
    if ((r = api_.CreateBuffer(device_, &bi, nullptr, &blk.buffer)) != VK_SUCCESS) {
        api_.FreeMemory(device_, blk.memory, nullptr);
        return fail("vkCreateBuffer", r);
    }
    if ((r = api_.BindBufferMemory(device_, blk.buffer, blk.memory, 0)) != VK_SUCCESS) {
        api_.DestroyBuffer(device_, blk.buffer, nullptr);
        api_.FreeMemory(device_, blk.memory, nullptr);
        return fail("vkBindBufferMemory", r);
    }
    if (p.host_visible) {
        void* ptr = nullptr;
        if ((r = api_.MapMemory(device_, blk.memory, 0, VK_WHOLE_SIZE, 0, &ptr)) != VK_SUCCESS) {
            api_.DestroyBuffer(device_, blk.buffer, nullptr);
            api_.FreeMemory(device_, blk.memory, nullptr);
            return fail("vkMapMemory", r);
        }
        blk.mapped = static_cast<uint8_t*>(ptr);
    }
    if (p.blocks.size() <= index) p.blocks.resize(index + 1);
    p.blocks[index] = blk;
    return {};
}

VkBufferUsageFlags VulkanDevice::block_usage() const {
    return kBlockUsage | (address_ ? (VkBufferUsageFlags) VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
}

Outcome VulkanDevice::buffer_address(const Buffer& b, uint64_t& address) {
    if (!address_) return {false, "buffer_address: this device has no buffer device address"};
    const auto it = buffers_.find(b.id);
    if (it == buffers_.end() || it->second.pool == nullptr) return {false, "buffer_address: not a buffer of this device's pools"};
    const BufferInfo& info = it->second;
    VkBufferDeviceAddressInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    ai.buffer = info.pool->blocks[info.at.block].buffer;
    address = api_.GetBufferDeviceAddress(device_, &ai) + info.at.offset;
    return {};
}

Outcome VulkanDevice::alloc_in(Pool& pool, uint64_t bytes, Buffer& out) {
    Allocation at;
    Outcome o = pool.sub->allocate(bytes, at);
    if (!o.ok) return {false, "alloc: " + o.why};
    BufferInfo info;
    info.pool = &pool;
    info.at = at;
    info.bytes = bytes;
    const uint64_t id = next_id_++;
    buffers_[id] = info;
    out.id = id;
    out.bytes = bytes;
    const Block& blk = pool.blocks[at.block];
    out.host = blk.mapped != nullptr ? blk.mapped + at.offset : nullptr;
    return {};
}

Outcome VulkanDevice::alloc(uint64_t bytes, bool host_visible, Buffer& out) {
    Outcome u = usable("alloc");
    if (!u.ok) return u;
    // a buffer is one VkBuffer in one memory block, so it is no larger than either limit; one binding of it may be smaller
    // than the buffer (maxStorageBufferRange), which the ops that take large tensors handle by binding several ranges
    const uint64_t limit = std::min<uint64_t>(pd_.max_buffer_bytes, pd_.max_allocation_bytes);
    if (bytes > limit)
        return {false, "alloc: " + std::to_string(bytes) + " bytes is above the largest buffer this device allows (" + std::to_string(limit) +
                           " bytes: maxBufferSize " + std::to_string(pd_.max_buffer_bytes) + ", maxMemoryAllocationSize " +
                           std::to_string(pd_.max_allocation_bytes) + ")"};
    return alloc_in(host_visible ? *host_pool_ : *device_pool_, bytes, out);
}

void VulkanDevice::release_info(const BufferInfo& b) {
    if (b.pool != nullptr) {
        b.pool->sub->release(b.at);
        return;
    }
    if (b.own_buffer != VK_NULL_HANDLE) api_.DestroyBuffer(device_, b.own_buffer, nullptr);
    if (b.own_memory != VK_NULL_HANDLE) api_.FreeMemory(device_, b.own_memory, nullptr);
}

void VulkanDevice::free(Buffer& b) {
    if (lifetime_check_) {
        auto u = uses_.find(b.id);
        if (u != uses_.end()) {
            for (const Use& use : u->second)
                if (use.serial > use.queue->completed) {
                    ++lifetime_breaches_;
                    last_breach_ = "buffer " + std::to_string(b.id) + " freed with queued work still using it (a submit of queue serial " +
                                   std::to_string(use.serial) + ", completed " + std::to_string(use.queue->completed) +
                                   "): hold it until an event recorded after the work has completed";
                    log::warn(kLogTag, "%s", last_breach_.c_str());
                    break;
                }
            uses_.erase(u);
        }
    }
    free_unchecked(b);
}

void VulkanDevice::note_use(VulkanQueue& q, std::initializer_list<uint64_t> ids) {
    if (!lifetime_check_) return;
    for (uint64_t id : ids) {
        std::vector<Use>& v = uses_[id];
        v.erase(std::remove_if(v.begin(), v.end(), [](const Use& u) { return u.serial <= u.queue->completed; }), v.end());
        v.push_back({&q, q.submitted + 1});
    }
}

void VulkanDevice::forget_queue(VulkanQueue* q) {
    for (auto& kv : uses_) kv.second.erase(std::remove_if(kv.second.begin(), kv.second.end(), [q](const Use& u) { return u.queue == q; }), kv.second.end());
}

void VulkanDevice::free_unchecked(Buffer& b, bool hold) {
    auto it = buffers_.find(b.id);
    if (it == buffers_.end()) return;
    if (hold || anything_pending()) deferred_.push_back(it->second);   // work in flight (or gathered in a batch) may still read it
    else release_info(it->second);
    buffers_.erase(it);
    b = {};
}

void VulkanDevice::release_deferred() {
    if (!retired_queues_.empty()) return;   // work of a queue that was let go may still use them: kept
    destroy_kept();
    for (const BufferInfo& b : deferred_) release_info(b);
    deferred_.clear();
}

void VulkanDevice::destroy_kept() {
    for (const Kept& k : kept_) {
        if (k.sets != VK_NULL_HANDLE) api_.DestroyDescriptorPool(device_, k.sets, nullptr);
        if (k.pool != VK_NULL_HANDLE) api_.DestroyCommandPool(device_, k.pool, nullptr);
        if (k.queries != VK_NULL_HANDLE) api_.DestroyQueryPool(device_, k.queries, nullptr);
    }
    kept_.clear();
}

Outcome VulkanDevice::binding_of(const Buffer& b, Binding& out) const {
    auto it = buffers_.find(b.id);
    if (it == buffers_.end()) return {false, "buffer " + std::to_string(b.id) + " is not a live buffer of this device"};
    const BufferInfo& info = it->second;
    out.id = b.id;
    if (info.pool == nullptr) {   // an imported host range: its own buffer, whole
        out.buffer = info.own_buffer;
        out.offset = 0;
        out.range = align_up(info.bytes, sizeof(uint32_t));
        return {};
    }
    out.buffer = info.pool->blocks[info.at.block].buffer;
    out.offset = info.at.offset;
    // the range is rounded up to whole words: shaders that read halves pack them in words
    out.range = std::min(align_up(info.bytes, sizeof(uint32_t)), info.at.bytes);
    return {};
}

uint64_t VulkanDevice::free_bytes() {
    Capabilities& c = desc_.caps;
    if (use_budget_) {
        c.free_bytes = device_local_budget(api_, pd_.handle).free;
        c.free_source = FreeBytesSource::Budget;
    } else {
        c.free_bytes = c.total_bytes > allocated_bytes_ ? c.total_bytes - allocated_bytes_ : 0;
        c.free_source = FreeBytesSource::OwnAllocations;
    }
    return c.free_bytes;
}

Outcome VulkanDevice::scratch_buffer(uint64_t bytes, Buffer& out) {
    if (active_recording_ != nullptr) {   // the recording's own, so a replay finds what its dispatches bound
        std::vector<Buffer>& own = active_recording_->scratch;
        if (own.empty() || own.back().bytes < bytes) {
            Buffer b;
            Outcome o = alloc(std::max<uint64_t>(bytes, kScratchMinBytes), false, b);
            if (!o.ok) return {false, "scratch: " + o.why};
            own.push_back(b);
        }
        out = own.back();
        return {};
    }
    if (scratch_.id == 0 || scratch_.bytes < bytes) {
        // The old scratch is freed while the work that used it may still be queued (a command gathered in a batch reads it), so its
        // memory is HELD until the next drain: handed back to the allocator right away, another buffer would take those bytes and
        // the queued command would read that one's.
        if (scratch_.id != 0) free_unchecked(scratch_, /*hold=*/true);
        Outcome o = alloc(std::max<uint64_t>(bytes, kScratchMinBytes), false, scratch_);
        if (!o.ok) return {false, "scratch: " + o.why};
    }
    out = scratch_;
    return {};
}

void VulkanDevice::set_budget_for_test(bool use) { use_budget_ = use && budget_ext_; }

// ---- failure, waiting, submission, events: vk_submit.cpp --------------------------------------------------------

// ---- copies ---------------------------------------------------------------------------------------------------

Outcome VulkanDevice::copy_cmd(VulkanQueue& q, const Binding& src, uint64_t src_off, const Binding& dst, uint64_t dst_off, uint64_t bytes,
                               bool host_reads_after) {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    CommandAccess access;   // a copy reads its source range and writes its destination range
    if (hazard_barriers_) {
        access.reads.push_back(AccessRange{src.buffer, src.offset + src_off, src.offset + src_off + bytes});
        access.writes.push_back(AccessRange{dst.buffer, dst.offset + dst_off, dst.offset + dst_off + bytes});
    }
    Outcome o = begin_cb(q, cb, hazard_barriers_ ? &access : nullptr);
    if (!o.ok) return o;
    note_use(q, {src.id, dst.id});
    VkBufferCopy region{src.offset + src_off, dst.offset + dst_off, bytes};
    const uint32_t event = prof_open(cb, q, "copy");   // timestamps around the copy while profiling
    api_.CmdCopyBuffer(cb, src.buffer, dst.buffer, 1, &region);
    prof_close(cb, event);
    if (host_reads_after) {
        // the copy, and what the shaders and copies before it wrote into memory the host reads: after the one wait that follows, the host may read all of it
        record_host_barrier(cb, q.compute);
    }
    o = submit(q, cb, {}, {});
    q.host_sees_all = o.ok && host_reads_after;
    return o;
}

Outcome VulkanDevice::upload(const Buffer& dst, uint64_t offset, const void* src, uint64_t bytes, Queue& queue) {
    Outcome u = usable("upload");
    if (u.ok) u = not_while_recording("upload");
    if (!u.ok) return u;
    VulkanQueue& q = as_queue(queue);
    if (offset > dst.bytes || bytes > dst.bytes - offset) return {false, "upload: the range is outside the buffer"};
    Binding to;
    Outcome o = binding_of(dst, to);
    if (!o.ok) return {false, "upload: " + o.why};
    const uint8_t* from = static_cast<const uint8_t*>(src);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t n = std::min(kStagingChunkBytes, bytes - done);
        Buffer stage;
        if (!(o = alloc_in(*host_pool_, n, stage)).ok) return o;
        std::memcpy(stage.host, from + done, n);
        Binding from_stage;
        binding_of(stage, from_stage);
        o = copy_cmd(q, from_stage, 0, to, offset + done, n, false);
        // with the commands gathered into batches (the device's own queue), the copy rides on the batch behind what is already gathered, in order, and the host does not wait: the staging
        // is held until the next drain
        const bool gathered = gathering() && &q == &queue_;
        free_unchecked(stage, gathered);   // released after the drain that follows
        if (!o.ok) return o;
        if (gathered) { done += n; continue; }
        if (!(o = drain()).ok) return o;
        done += n;
    }
    return {};
}

Outcome VulkanDevice::download(const Buffer& src, uint64_t offset, void* dst, uint64_t bytes, Queue& queue) {
    if (profiling_) ++prof_readbacks_;
    ProfTimer host_time(profiling_, prof_readback_ns_);   // a readback waits for the queue first: its time includes that wait
    Outcome u = usable("download");
    if (u.ok) u = not_while_recording("download");
    if (!u.ok) return u;
    VulkanQueue& q = as_queue(queue);
    if (offset > src.bytes || bytes > src.bytes - offset) return {false, "download: the range is outside the buffer"};
    Binding from;
    Outcome o = binding_of(src, from);
    if (!o.ok) return {false, "download: " + o.why};
    uint8_t* to = static_cast<uint8_t*>(dst);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t n = std::min(kStagingChunkBytes, bytes - done);
        Buffer stage;
        if (!(o = alloc_in(*host_pool_, n, stage)).ok) return o;
        Binding to_stage;
        binding_of(stage, to_stage);
        o = copy_cmd(q, from, offset + done, to_stage, 0, n, true);
        if (o.ok) o = drain();
        if (o.ok) std::memcpy(to + done, stage.host, n);
        free_unchecked(stage);
        if (!o.ok) return o;
        done += n;
    }
    return {};
}

Outcome VulkanDevice::fill_async(Queue& queue, const Buffer& dst, uint64_t off, uint64_t bytes, uint32_t value) {
    Outcome u = usable("fill_async");
    if (!u.ok) return u;
    if (off % 4 != 0 || bytes % 4 != 0) return {false, "fill_async: offset and size must be multiples of 4"};
    if (off > dst.bytes || bytes > dst.bytes - off) return {false, "fill_async: the range is outside the buffer"};
    Binding to;
    Outcome o = binding_of(dst, to);
    if (!o.ok) return {false, "fill_async: " + o.why};
    VulkanQueue& q = as_queue(queue);
    VkCommandBuffer cb = VK_NULL_HANDLE;
    CommandAccess access;   // a fill writes its range
    if (hazard_barriers_) access.writes.push_back(AccessRange{to.buffer, to.offset + off, to.offset + off + bytes});
    if (!(o = begin_cb(q, cb, hazard_barriers_ ? &access : nullptr)).ok) return o;
    note_use(q, {to.id});
    api_.CmdFillBuffer(cb, to.buffer, to.offset + off, bytes, value);
    ++fill_commands_;
    return submit(q, cb, {}, {});
}

Outcome VulkanDevice::copy_async(Queue& queue, const Buffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) {
    Outcome u = usable("copy_async");
    if (u.ok) u = not_while_recording("copy_async");
    if (!u.ok) return u;
    if (off > dst.bytes || bytes > dst.bytes - off || src_off > src.bytes || bytes > src.bytes - src_off)
        return {false, "copy_async: the range is outside a buffer"};
    Binding a, b;
    Outcome o = binding_of(src, a);
    if (o.ok) o = binding_of(dst, b);
    if (!o.ok) return {false, "copy_async: " + o.why};
    if (bytes == 0) return {};   // Vulkan takes no copy of nothing
    ++copy_commands_;
    return copy_cmd(as_queue(queue), a, src_off, b, off, bytes, false);
}

Outcome VulkanDevice::copy_async(Queue& queue, const Buffer& dst, uint64_t off, const HostBuffer& src, uint64_t src_off, uint64_t bytes) {
    Buffer host;
    Outcome o = host_as_buffer(src, host);
    if (!o.ok) return {false, "copy_async: " + o.why};
    return copy_async(queue, dst, off, host, src_off, bytes);
}

Outcome VulkanDevice::copy_async(Queue& queue, const HostBuffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) {
    Buffer host;
    Outcome o = host_as_buffer(dst, host);
    if (!o.ok) return {false, "copy_async: " + o.why};
    Outcome u = usable("copy_async");
    if (!u.ok) return u;
    if (off > host.bytes || bytes > host.bytes - off || src_off > src.bytes || bytes > src.bytes - src_off)
        return {false, "copy_async: the range is outside a buffer"};
    Binding a, b;
    o = binding_of(src, a);
    if (o.ok) o = binding_of(host, b);
    if (!o.ok) return {false, "copy_async: " + o.why};
    return copy_cmd(as_queue(queue), a, src_off, b, off, bytes, true);
}

}  // namespace basalt::backend::vulkan_detail
