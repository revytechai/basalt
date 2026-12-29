// src/backend/vulkan/vk_dispatch.cpp - pipelines, specialization and the dispatch of one shader.
#include "vk_device.hpp"

#include "vk_common.hpp"
#include "vk_shaders.hpp"
#include "vk_spirv.hpp"

#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace basalt::backend::vulkan_detail {

namespace {

/// What the instructions of a SPIR-V module say about its storage-buffer variables: their bindings, their block types, and which are declared `readonly` (NonWritable on the variable, or on
/// every member of its block).
struct SpirvScan {
    static constexpr uint32_t kOpTypeStruct = 30, kOpTypePointer = 32, kOpVariable = 59, kOpDecorate = 71, kOpMemberDecorate = 72;
    static constexpr uint32_t kDecNonWritable = 24, kDecBinding = 33, kStorageUniform = 2, kStorageBuffer = 12;
    struct Var { uint32_t id, type, storage; };
    std::vector<Var> vars;
    std::unordered_map<uint32_t, uint32_t> binding_of, pointee_of, members, members_nonwritable;
    std::unordered_set<uint32_t> var_nonwritable;

    void decorate(const uint32_t* ins, uint32_t wc) {
        if (ins[2] == kDecBinding && wc >= 4) binding_of[ins[1]] = ins[3];
        else if (ins[2] == kDecNonWritable) var_nonwritable.insert(ins[1]);
    }
    void record(uint32_t op, const uint32_t* ins, uint32_t wc) {
        if (op == kOpTypeStruct && wc >= 2) members[ins[1]] = wc - 2;
        else if (op == kOpTypePointer && wc >= 4) pointee_of[ins[1]] = ins[3];
        else if (op == kOpVariable && wc >= 4) vars.push_back({ins[2], ins[1], ins[3]});
        else if (op == kOpDecorate && wc >= 3) decorate(ins, wc);
        else if (op == kOpMemberDecorate && wc >= 4 && ins[3] == kDecNonWritable) ++members_nonwritable[ins[1]];
    }
    /// False where the module cannot be read to its end.
    bool scan(const uint32_t* w, size_t n) {
        for (size_t i = 5; i < n;) {
            const uint32_t wc = w[i] >> 16;
            if (wc == 0 || i + wc > n) return false;
            record(w[i] & 0xFFFFu, w + i, wc);
            i += wc;
        }
        return true;
    }
    bool block_readonly(uint32_t var_type) {
        const auto ptr = pointee_of.find(var_type);
        const uint32_t block = ptr == pointee_of.end() ? 0 : ptr->second;
        const auto nm = members.find(block);
        return nm != members.end() && nm->second > 0 && members_nonwritable[block] == nm->second;
    }
    uint32_t readonly_bindings(uint32_t bindings) {
        uint32_t readonly = 0;
        for (const Var& v : vars) {
            if (v.storage != kStorageBuffer && v.storage != kStorageUniform) continue;
            const auto b = binding_of.find(v.id);
            if (b == binding_of.end() || b->second >= bindings) continue;
            if (var_nonwritable.count(v.id) != 0 || block_readonly(v.type)) readonly |= 1u << b->second;
        }
        return readonly;
    }
};

/// Which storage-buffer bindings of a SPIR-V module the shader may WRITE: bit i set = binding i is not declared `readonly`. A binding the module does not describe, or a module this cannot read,
/// is writable: the answer errs toward a barrier.
uint32_t spirv_write_mask(const uint32_t* w, size_t n, uint32_t bindings) {
    const uint32_t all = bindings >= 32 ? 0xFFFFFFFFu : ((1u << bindings) - 1u);
    if (n < 5 || w[0] != 0x07230203u) return all;
    SpirvScan sc;
    if (!sc.scan(w, n)) return all;
    return all & ~sc.readonly_bindings(bindings);
}

/// What a dispatch reads and writes: every binding is read, the ones the shader may write (its write mask) are written too.
CommandAccess dispatch_access(uint32_t write_mask, const Binding* bindings, uint32_t n_bindings) {
    CommandAccess access;
    for (uint32_t i = 0; i < n_bindings; ++i) {
        const AccessRange r{bindings[i].buffer, bindings[i].offset, bindings[i].offset + bindings[i].range};
        access.reads.push_back(r);
        if ((write_mask >> i) & 1u) access.writes.push_back(r);
    }
    return access;
}

}  // namespace

bool VulkanDevice::shader_write_mask(ShaderId id, uint32_t& mask) {
    Pipeline* p = nullptr;
    if (!pipeline_for(id, p).ok) return false;
    mask = p->write_mask;
    return true;
}

void VulkanDevice::set_reduce_mode(ReduceMode m) { reduce_mode_ = m; }

uint32_t VulkanDevice::reduce_pipelines(int how) const {
    uint32_t n = 0;
    for (const auto& kv : pipelines_)
        if (kv.first.second == how && shader_blob((ShaderId) kv.first.first, false).reduces) ++n;
    return n;
}

void VulkanDevice::destroy_pipelines() {
    for (auto& kv : pipelines_) {
        Pipeline& p = kv.second;
        if (p.pipeline != VK_NULL_HANDLE) api_.DestroyPipeline(device_, p.pipeline, nullptr);
        if (p.layout != VK_NULL_HANDLE) api_.DestroyPipelineLayout(device_, p.layout, nullptr);
        if (p.set_layout != VK_NULL_HANDLE) api_.DestroyDescriptorSetLayout(device_, p.set_layout, nullptr);
        if (p.module != VK_NULL_HANDLE) api_.DestroyShaderModule(device_, p.module, nullptr);
    }
    pipelines_.clear();
}

static bool matrix_shader(ShaderId id) { return id == ShaderId::MoeExpertsMmaGateUp || id == ShaderId::MoeExpertsMmaDown; }

/// The dense matrix shaders take the workgroup's width (the device's subgroup width times the four subgroups); their shape is a build-time constant (there is a module a shape).
static bool dense_matrix_shader(ShaderId id) {
    return id == ShaderId::DenseMatrixI8x8 || id == ShaderId::DenseMatrixI8x16 || id == ShaderId::DenseMatrixFp8x8 || id == ShaderId::DenseMatrixFp8x16 || id == ShaderId::DenseMatrixBf16x8 ||
           id == ShaderId::DenseMatrixBf16x16;
}

/// The int8 head's shaders (head_i8_matrix.comp) take the workgroup's width too, and their shape is a build-time constant (a module a shape): the three modules and the two faulty ones a shape (the
/// faults the test plants).
static bool int8_matrix_shader(ShaderId id) {
    return id == ShaderId::HeadI8Matrix8x8x8 || id == ShaderId::HeadI8Matrix16x16x32 || id == ShaderId::HeadI8Matrix16x8x32 || id == ShaderId::HeadI8MatrixUnsigned8x8x8 ||
           id == ShaderId::HeadI8MatrixUnsigned16x16x32 || id == ShaderId::HeadI8MatrixUnsigned16x8x32 || id == ShaderId::HeadI8MatrixOrder8x8x8 || id == ShaderId::HeadI8MatrixOrder16x16x32 ||
           id == ShaderId::HeadI8MatrixOrder16x8x32;
}

/// Constant 0 of a reducing shader says how it reduces; the fp16 expert shaders take the plan's matrix shape. A device has one such shape, so only `ordered` is part of a
/// pipeline's key.
std::vector<uint32_t> VulkanDevice::specialization_of(ShaderId id, uint32_t via_shared) const {
    if (int8_matrix_shader(id)) return {kernel_plan_.int8_matrix_shape.lanes};
    if (dense_matrix_shader(id)) return {kernel_plan_.dense_matrix_shape.lanes};
    if (matrix_shader(id)) {
        const MatrixShape& s = kernel_plan_.matrix;
        return {s.m, s.n, s.k, s.lanes, s.subgroup, s.ordered};
    }
    return shader_blob(id, false).reduces ? std::vector<uint32_t>{via_shared} : std::vector<uint32_t>{};
}

/// What the device cannot give a shader is refused by name here, never a failed pipeline or a dispatch the driver cannot take: buffers, workgroup memory, push constants (the last two are read from the
/// module's words), and the matrix shape of the fp16 expert kernel, which only a plan that selected it has.
Outcome VulkanDevice::shader_fits(ShaderId id, const ShaderBlob& blob) const {
    const std::string who = std::string("dispatch: shader ") + blob.name;
    if (matrix_shader(id) && !coded_experts()) return {false, who + " needs the fp16 expert kernel selected (KernelChoices::expert_kernel)"};
    const KernelPlan& p = kernel_plan_;
    if (dense_matrix_shader(id) && id != p.dense_matrix_i8 && id != p.dense_matrix_fp8 && id != p.dense_matrix_bf16)
        return {false, who + " needs the dense matrix kernel selected (KernelChoices::dense_matrix)"};
    if (int8_matrix_shader(id) && !int8_module_of_plan(id)) return {false, who + " needs the int8 matrix head selected, in this shape (KernelChoices::int8_matrix)"};
    if (blob.bindings > storage_buffer_limit())
        return {false, who + " binds " + std::to_string(blob.bindings) + " storage buffers, this device allows " + std::to_string(storage_buffer_limit()) +
                           " to one shader (maxPerStageDescriptorStorageBuffers " + std::to_string(pd_.limits.maxPerStageDescriptorStorageBuffers) + ", maxDescriptorSetStorageBuffers " +
                           std::to_string(pd_.limits.maxDescriptorSetStorageBuffers) + ")"};
    const SpirvUse use = spirv_use(blob.words, blob.word_count);
    if (use.shared_bytes > shared_memory_limit())
        return {false, who + " declares " + std::to_string(use.shared_bytes) + " bytes of workgroup shared memory, this device allows " + std::to_string(shared_memory_limit()) +
                           " to one workgroup (maxComputeSharedMemorySize)"};
    const uint32_t push_need = std::max(blob.push_bytes, use.push_bytes);
    if (push_need > push_constant_limit())
        return {false, who + " takes " + std::to_string(push_need) + " bytes of push constants, this device allows " + std::to_string(push_constant_limit()) + " (maxPushConstantsSize)"};
    return {};
}

/// The module of the shader.
Outcome VulkanDevice::create_shader_module(const ShaderBlob& blob, Pipeline& p) {
    VkShaderModuleCreateInfo mi{};
    mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mi.codeSize = blob.word_count * sizeof(uint32_t);
    mi.pCode = blob.words;
    VkResult r = api_.CreateShaderModule(device_, &mi, nullptr, &p.module);
    if (r != VK_SUCCESS) return fail("vkCreateShaderModule", r);
    return {};
}

/// The set layout of the pipeline: one storage buffer a binding.
Outcome VulkanDevice::create_descriptor_layout(const ShaderBlob& blob, Pipeline& p) {
    std::vector<VkDescriptorSetLayoutBinding> lb(blob.bindings);
    for (uint32_t i = 0; i < blob.bindings; ++i) lb[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{};
    li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    li.bindingCount = blob.bindings;
    li.pBindings = lb.data();
    VkResult r = api_.CreateDescriptorSetLayout(device_, &li, nullptr, &p.set_layout);
    if (r != VK_SUCCESS) return fail("vkCreateDescriptorSetLayout", r);
    return {};
}

/// The pipeline layout: the set layout and the push constants the shader takes.
Outcome VulkanDevice::create_pipeline_layout(const ShaderBlob& blob, Pipeline& p) {
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, blob.push_bytes};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p.set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pr;
    VkResult r = api_.CreatePipelineLayout(device_, &pli, nullptr, &p.layout);
    if (r != VK_SUCCESS) return fail("vkCreatePipelineLayout", r);
    return {};
}

/// The pipeline itself: the specialization constants, the stage and the driver.
Outcome VulkanDevice::create_compute_pipeline(ShaderId id, const ShaderBlob& blob, const std::vector<uint32_t>& constants, Pipeline& p) {
    std::vector<VkSpecializationMapEntry> entries;
    for (uint32_t i = 0; i < constants.size(); ++i) entries.push_back({i, i * (uint32_t) sizeof(uint32_t), sizeof(uint32_t)});
    const VkSpecializationInfo spec{(uint32_t) entries.size(), entries.data(), constants.size() * sizeof(uint32_t), constants.data()};
    VkComputePipelineCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pi.stage.module = p.module;
    pi.stage.pName = "main";
    pi.stage.pSpecializationInfo = constants.empty() ? nullptr : &spec;
    pi.layout = p.layout;
    if (pipeline_stats_) pi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    // what the driver says of this pipeline: whether it came from the cache (core 1.3)
    VkPipelineCreationFeedback feedback{}, stage_feedback{};
    VkPipelineCreationFeedbackCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
    fci.pPipelineCreationFeedback = &feedback;
    fci.pipelineStageCreationFeedbackCount = 1;
    fci.pPipelineStageCreationFeedbacks = &stage_feedback;
    if (has_pipeline_feedback()) pi.pNext = &fci;
    VkResult r = api_.CreateComputePipelines(device_, cache_, 1, &pi, nullptr, &p.pipeline);
    if (r != VK_SUCCESS) return fail("vkCreateComputePipelines", r);
    ++pipelines_created_;
    if ((feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) && (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT))
        ++cache_hits_;
    if (pipeline_stats_) report_pipeline(shader_blob(id, false).name, blob.name, pi.stage.pSpecializationInfo, p.pipeline);
    return {};
}

Outcome VulkanDevice::pipeline_for(ShaderId id, Pipeline*& out) {
    // which module and which value of the reduction constant: shared memory only when forced or when the device has no
    // subgroup arithmetic (then the module without those operations is the one that exists for it)
    const bool plain = !shader_blob(id, false).reduces;
    const bool shared_module = !plain && (!pd_.subgroup_arithmetic || reduce_mode_ == ReduceMode::SharedModule);
    const uint32_t via_shared = !plain && reduce_mode_ == ReduceMode::Shared ? 1u : 0u;
    const std::pair<int, int> key{(int) id, shared_module ? 2 : (int) (matrix_shader(id) ? kernel_plan_.matrix.ordered : via_shared)};
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) { out = &it->second; return {}; }

    const ShaderBlob& blob = shader_blob(id, shared_module);
    if (Outcome o = shader_fits(id, blob); !o.ok) return o;
    Pipeline p;
    p.bindings = blob.bindings;
    p.write_mask = spirv_write_mask(blob.words, blob.word_count, blob.bindings);
    if (Outcome o = create_shader_module(blob, p); !o.ok) return o;
    if (Outcome o = create_descriptor_layout(blob, p); !o.ok) return o;
    if (Outcome o = create_pipeline_layout(blob, p); !o.ok) return o;
    const std::vector<uint32_t> constants = specialization_of(id, via_shared);
    if (Outcome o = create_compute_pipeline(id, blob, constants, p); !o.ok) return o;
    out = &(pipelines_[key] = p);
    return {};
}

/// The microbench's test hook (set_shader_substitute): another shader in place of `shader`, on a grid cut by the substitute's divisor.
void VulkanDevice::apply_substitute(ShaderId& shader, uint32_t& groups_x, uint32_t& groups_y) const {
    const ShaderSubstitute& sub = substitutes_[(size_t) shader];
    if (sub.to == ShaderId::Count) return;
    shader = sub.to;
    if (sub.grid_divisor <= 1) return;
    if (sub.divide_x || groups_y <= 1) groups_x = (groups_x + sub.grid_divisor - 1) / sub.grid_divisor;
    else groups_y = (groups_y + sub.grid_divisor - 1) / sub.grid_divisor;
}

// the storage buffers of `bindings` (n of them) written into the descriptor set, one binding each
void VulkanDevice::write_descriptors(VkDescriptorSet set, const Binding* bindings, uint32_t n_bindings) {
    VkDescriptorBufferInfo infos[kMaxBindings];
    VkWriteDescriptorSet writes[kMaxBindings];
    for (uint32_t i = 0; i < n_bindings; ++i) {
        infos[i] = {bindings[i].buffer, bindings[i].offset, bindings[i].range};
        writes[i] = {};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    api_.UpdateDescriptorSets(device_, n_bindings, writes, 0, nullptr);
}

Outcome VulkanDevice::dispatch(VulkanQueue& q, ShaderId shader, const Binding* bindings, uint32_t n_bindings, const void* push,
                               uint32_t push_bytes, uint32_t groups_x, uint32_t groups_y) {
    ProfTimer host_time(profiling_, prof_dispatch_ns_);
    Outcome u = usable("dispatch");
    if (!u.ok) return u;
    if (!q.compute) return {false, "dispatch: this queue can only transfer, it cannot run a shader"};
    apply_substitute(shader, groups_x, groups_y);
    Pipeline* p = nullptr;
    Outcome o = pipeline_for(shader, p);
    if (!o.ok) return o;
    if (n_bindings != p->bindings || n_bindings > kMaxBindings) return {false, "dispatch: the wrong number of buffers for the shader"};
    ++dispatch_commands_;
    ++shader_count_[(size_t) shader];
    dispatch_workgroups_ += (uint64_t) groups_x * groups_y;
    shader_groups_[(size_t) shader] += (uint64_t) groups_x * groups_y;
    if (q.recording != nullptr) return record_dispatch(q, shader, p, RecordDispatch{bindings, n_bindings, push, push_bytes, groups_x, groups_y});
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (desc_sets_used_ >= kMaxDescriptorSets && host_waits_open_ > 0) return {false, "dispatch: the descriptor pool's " + std::to_string(kMaxDescriptorSets) + " sets are taken behind a host event, and a drain would wait on it (fire it first)"};
    if (desc_sets_used_ >= kMaxDescriptorSets && !(o = drain()).ok) return o;   // the pool's sets are all taken (batched dispatches share a drain): drain, and they are free again
    const CommandAccess access = hazard_barriers_ ? dispatch_access(p->write_mask, bindings, n_bindings) : CommandAccess{};   // what the dispatch reads and writes (only gathered when hazard barriers are on)
    if (!(o = begin_cb(q, cb, hazard_barriers_ ? &access : nullptr)).ok) return o;
    for (uint32_t i = 0; i < n_bindings; ++i) note_use(q, {bindings[i].id});
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkResult r = api_.AllocateDescriptorSets(device_, &ai, &set);
    if (r != VK_SUCCESS) return fail("vkAllocateDescriptorSets", r);
    ++desc_sets_used_;
    write_descriptors(set, bindings, n_bindings);
    const uint32_t event = prof_open(cb, q, shader_blob(shader, false).name);   // the timestamps around the dispatch (none unless profiling)
    api_.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    api_.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, nullptr);
    api_.CmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    api_.CmdDispatch(cb, groups_x, groups_y, 1);
    prof_close(cb, event);
    return submit(q, cb, {}, {});
}

}  // namespace basalt::backend::vulkan_detail
