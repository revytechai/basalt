// src/backend/vulkan/vk_binding_limit.cpp - the storage-buffer limit of a shader's descriptor set and the ops that need more than it. A shader's binding count is in its
// blob; an op that dispatches shaders with more than the device allows is dropped from the op table when the device opens (so it is listed as missing, and a model that
// needs it is declined by name), and a dispatch that would exceed the limit is refused in pipeline_for with the shader, the count and the limit. The Vulkan minimum
// is 4, so an op that binds 4 or fewer is never dropped.
#include "vk_device.hpp"

#include "basalt/log.hpp"
#include "vk_common.hpp"
#include "vk_shaders.hpp"
#include "vk_spirv.hpp"

#include <algorithm>
#include <initializer_list>

namespace basalt::backend::vulkan_detail {

namespace {

// the ops that bind more than 4 buffers in one shader, and the shaders each may dispatch
struct OpShaders {
    const char* name;
    void (*drop)(OpTable&);
    std::initializer_list<ShaderId> shaders;
};

#define DROP(field) [](OpTable& t) { t.field = nullptr; }
const OpShaders kOps[] = {
    {"sample", DROP(sample), {ShaderId::Sample}},   // one of the four-buffer shaders that is listed for its workgroup memory and its push block
    {"attention", DROP(attention), {ShaderId::Attention}},
    {"add_rms_norm", DROP(add_rms_norm), {ShaderId::AddRmsNorm}},
    {"head_i8_w8a8", DROP(head_i8_w8a8), {ShaderId::HeadI8}},
    {"moe_gate_up_banked", DROP(moe_gate_up_banked), {ShaderId::MoeGateUpBankedNvfp4, ShaderId::MoeGateUpBankedMxfp8, ShaderId::MoeGateUpAddressNvfp4, ShaderId::MoeGateUpAddressMxfp8}},
    {"moe_down_banked", DROP(moe_down_banked), {ShaderId::MoeDownBankedNvfp4, ShaderId::MoeDownBankedMxfp8, ShaderId::MoeDownAddressNvfp4, ShaderId::MoeDownAddressMxfp8}},
    {"stq_experts", DROP(stq_experts), {ShaderId::StqPrepBatch, ShaderId::StqRowsBatch, ShaderId::StqFinishBatch}},   // eight, seven and eight buffers
    {"moe_experts", DROP(moe_experts), {ShaderId::MoeCode, ShaderId::MoeExpertsMmaGateUp, ShaderId::MoeExpertsMmaDown, ShaderId::MoeExpertsOneGateUp, ShaderId::MoeExpertsOneDown}},   // seven buffers, 17 KiB of workgroup memory
    {"ple_block", DROP(ple_block), {ShaderId::PleGate, ShaderId::PleConv, ShaderId::PleGateRows, ShaderId::PleConvRows}},
    {"gdn_alpha_beta", DROP(gdn_alpha_beta), {ShaderId::GdnAlphaBeta}},
    {"gdn_step_norm", DROP(gdn_step_norm), {ShaderId::GdnStepNorm}},
    {"qsa_attend_splitk", DROP(qsa_attend_splitk), {ShaderId::QsaAttendF16, ShaderId::QsaAttendQ8}},
    {"kv_append", DROP(kv_append), {ShaderId::QsaKvAppendF16, ShaderId::QsaKvAppendQ8}},
    {"idx_key_append_pool", DROP(idx_key_append_pool), {ShaderId::QsaIdxAppend}},
    {"qsa_block_scores", DROP(qsa_block_scores), {ShaderId::QsaBlockScores}},
};
#undef DROP

// The dense products on cooperative matrices (dense_matrix.comp): the modules, one a shape and a format. The int8 and the FP8 builds bind five storage buffers (the weights, the row
// scales, the coded activations, the tokens' scales and the results); the BF16 build binds four, its row's scale being made in the workgroup.
const ShaderId kDenseMatrixShaders[] = {ShaderId::DenseMatrixI8x8, ShaderId::DenseMatrixI8x16, ShaderId::DenseMatrixFp8x8, ShaderId::DenseMatrixFp8x16, ShaderId::DenseMatrixBf16x8,
                                         ShaderId::DenseMatrixBf16x16};

}  // namespace

/// Whether the device's storage buffer limit takes the dense products of that module: the int8 and the FP8 builds bind five buffers, the BF16 build four. A device that cannot bind
/// them runs the plain products of that format.
bool VulkanDevice::dense_matrix_fits(ShaderId id) const {
    if (std::find(std::begin(kDenseMatrixShaders), std::end(kDenseMatrixShaders), id) == std::end(kDenseMatrixShaders)) return false;
    return shader_blob(id, false).bindings <= storage_buffer_limit();
}

uint32_t VulkanDevice::storage_buffer_limit() const {
    if (storage_limit_override_ != 0) return storage_limit_override_;
    return std::min(pd_.limits.maxPerStageDescriptorStorageBuffers, pd_.limits.maxDescriptorSetStorageBuffers);
}

uint32_t VulkanDevice::shared_memory_limit() const { return shared_limit_override_ != 0 ? shared_limit_override_ : pd_.limits.maxComputeSharedMemorySize; }
uint32_t VulkanDevice::push_constant_limit() const { return push_limit_override_ != 0 ? push_limit_override_ : pd_.limits.maxPushConstantsSize; }

VulkanDevice::WorkgroupLimits VulkanDevice::workgroup_limits() const {
    WorkgroupLimits w;
    w.invocations = invocation_limit_override_ != 0 ? invocation_limit_override_ : pd_.limits.maxComputeWorkGroupInvocations;
    w.size_x = invocation_limit_override_ != 0 ? invocation_limit_override_ : pd_.limits.maxComputeWorkGroupSize[0];
    w.shared_bytes = shared_memory_limit();
    w.shuffle32 = shuffle_limit_ == ShuffleLimit::Device ? pd_.subgroup_shuffle_32 : shuffle_limit_ == ShuffleLimit::On;
    return w;
}

void VulkanDevice::limit_shared_memory(uint32_t bytes) {
    shared_limit_override_ = bytes;
    apply_binding_limit();
}

void VulkanDevice::limit_push_constants(uint32_t bytes) {
    push_limit_override_ = bytes;
    apply_binding_limit();
}

void VulkanDevice::limit_storage_buffers(uint32_t n) {
    storage_limit_override_ = n;
    apply_binding_limit();
}

const std::vector<std::string>& VulkanDevice::binding_refusals() const { return binding_refusals_; }

void VulkanDevice::apply_binding_limit() {
    ops_ = vulkan_op_table();
    binding_refusals_.clear();
    const uint32_t limit = storage_buffer_limit();
    const uint64_t shared_limit = shared_memory_limit();
    const uint32_t push_limit = push_constant_limit();
    for (const OpShaders& o : kOps) {
        uint32_t need = 0, push = 0;
        uint64_t shared = 0;
        for (ShaderId id : o.shaders) {
            const ShaderBlob& blob = shader_blob(id, false);
            const SpirvUse use = spirv_use(blob.words, blob.word_count);
            need = std::max(need, blob.bindings);
            shared = std::max(shared, use.shared_bytes);
            push = std::max({push, blob.push_bytes, use.push_bytes});
        }
        std::string why;
        if (need > limit) why = "its shader binds " + std::to_string(need) + " storage buffers, this device allows " + std::to_string(limit) + " to one shader";
        else if (shared > shared_limit) why = "its shader declares " + std::to_string(shared) + " bytes of workgroup shared memory, this device allows " + std::to_string(shared_limit) + " to one workgroup (maxComputeSharedMemorySize)";
        else if (push > push_limit) why = "its shader takes " + std::to_string(push) + " bytes of push constants, this device allows " + std::to_string(push_limit) + " (maxPushConstantsSize)";
        if (why.empty()) continue;
        o.drop(ops_);
        binding_refusals_.push_back(std::string(o.name) + " is not available: " + why);
    }
    for (const std::string& r : binding_refusals_) log::info(kLogTag, "device %s: %s", desc_.name.c_str(), r.c_str());
}

}  // namespace basalt::backend::vulkan_detail
