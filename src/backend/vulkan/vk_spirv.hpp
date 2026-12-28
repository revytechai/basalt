// src/backend/vulkan/vk_spirv.hpp - what a SPIR-V module asks of the device, read from the words: the workgroup memory it declares, its push-constant block and the subgroup
// operations it runs. The device compares the first two with its limits (maxComputeSharedMemorySize, maxPushConstantsSize) before it makes a pipeline, so a module that does not fit
// is refused by shader name instead of failing inside the driver; the tests read the third to show that only the reducing shaders depend on the subgroup.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::backend::vulkan_detail {

struct SpirvUse {
    bool valid = false;               ///< the words are a SPIR-V module this reader understood
    uint64_t shared_bytes = 0;        ///< every Workgroup variable, summed (arrays by their element count, no padding: the least the driver needs)
    uint32_t push_bytes = 0;          ///< the PushConstant variable's type, summed (members in order, no padding)
    uint32_t local_size[3] = {0, 0, 0};   ///< the entry point's LocalSize (0 when it is not a literal: a specialization or a size id)
    bool subgroup_ops = false;        ///< an OpGroupNonUniform* instruction, or a subgroup built-in (SubgroupSize, NumSubgroups, SubgroupId, SubgroupLocalInvocationId)
};

SpirvUse spirv_use(const uint32_t* words, size_t count);

}  // namespace basalt::backend::vulkan_detail
