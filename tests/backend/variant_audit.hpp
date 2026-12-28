// tests/backend/variant_audit.hpp - what the audit of workgroup limits and the test of the opt-in kernel variants share: the limits a test sets on a device (the specification's minimum, GB10's),
// the request that asks for every variant, the set of shaders select_kernels can put in a plan, and the check of a plan against the audit's bounds.
#pragma once

#include "vulkan_test.hpp"

#include "vk_shaders.hpp"
#include "vk_spirv.hpp"

#include <set>

namespace vkt {

inline constexpr uint32_t kSpecShared = 16384, kSpecInvocations = 256, kGb10Shared = 49152, kGb10Invocations = 1024;
inline constexpr uint32_t kAuditInvocations = 256, kAuditShared = 24832;   // the audit's bounds for the shaders a device always runs (vulkan_workgroup_limits_test)

inline void set_limits(VulkanDevice& dev, uint32_t shared, uint32_t invocations, VulkanDevice::ShuffleLimit shuffle) {
    dev.limit_shared_memory(shared);
    dev.limit_workgroup_invocations(invocations);
    dev.limit_subgroup_shuffle(shuffle);
}
inline void set_spec_minimum(VulkanDevice& dev) { set_limits(dev, kSpecShared, kSpecInvocations, VulkanDevice::ShuffleLimit::Off); }
inline void set_gb10(VulkanDevice& dev) { set_limits(dev, kGb10Shared, kGb10Invocations, VulkanDevice::ShuffleLimit::On); }
inline void set_device_limits(VulkanDevice& dev) { set_limits(dev, 0, 0, VulkanDevice::ShuffleLimit::Device); }

inline KernelChoices everything_asked(int expert_rows = 8, bool shuffle = true) {
    KernelChoices c;
    c.expert_rows = expert_rows;
    c.dense_rows = true;
    c.dense_tokens = true;
    c.shuffle_tree = shuffle;
    c.attend_lanes = true;
    return c;
}

/// The shaders select_kernels can put in a plan (found by asking at limits where everything fits, with and without the shuffle trees and with 4 and 8 rows), as ShaderId values.
inline std::set<int> reachable_variants(VulkanDevice& dev) {
    std::set<int> ids;
    set_gb10(dev);
    for (const int rows : {4, 8})
        for (const bool shuffle : {false, true}) {
            (void) dev.select_kernels(everything_asked(rows, shuffle));
            for (const ShaderId id : dev.selected_variant_shaders()) ids.insert((int) id);
        }
    set_device_limits(dev);
    KernelChoices experts;   // the fp16 expert kernel, where the device really has it (nothing more is reachable where it has not)
    experts.expert_kernel = ExpertKernel::Auto;
    (void) dev.select_kernels(experts);
    for (const ShaderId id : dev.selected_variant_shaders()) ids.insert((int) id);
    (void) dev.select_kernels(KernelChoices{});
    return ids;
}

/// The shaders of the current plan that are above the audit's bounds (a workgroup, shared memory, a subgroup operation): empty where the plan is inside them.
inline std::vector<std::string> plan_over_the_audit(const VulkanDevice& dev) {
    std::vector<std::string> over;
    for (const ShaderId id : dev.selected_variant_shaders()) {
        const ShaderBlob& b = shader_blob(id, false);
        const SpirvUse u = spirv_use(b.words, b.word_count);
        const uint64_t inv = (uint64_t) std::max(u.local_size[0], 1u) * std::max(u.local_size[1], 1u) * std::max(u.local_size[2], 1u);
        if (inv > kAuditInvocations || u.shared_bytes > kAuditShared || u.subgroup_ops) over.push_back(b.name);
    }
    return over;
}

}  // namespace vkt
