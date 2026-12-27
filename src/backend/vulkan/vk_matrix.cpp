// src/backend/vulkan/vk_matrix.cpp - the choice of a cooperative-matrix shape for the fp16 expert kernel.
#include "vk_matrix.hpp"

#include <tuple>

namespace basalt::backend::vulkan_detail {

namespace {

bool eight_or_sixteen(uint32_t v) { return v == 8 || v == 16; }

/// fp16 times fp16 added up in f32, in one subgroup, not saturating, in a size the shader is written for.
bool shape_fits(const VkCooperativeMatrixPropertiesKHR& p, uint32_t subgroup) {
    const bool types = p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
    const bool sizes = eight_or_sixteen(p.MSize) && eight_or_sixteen(p.NSize) && eight_or_sixteen(p.KSize) && p.MSize * p.NSize % subgroup == 0;
    return types && sizes && p.saturatingAccumulation == VK_FALSE && p.scope == VK_SCOPE_SUBGROUP_KHR;
}

std::string missing_feature(const MatrixSupport& s) {
    if (!s.extension) return std::string("the device has no ") + kExtCooperativeMatrix + " (with Vulkan 1.3)";
    if (!s.feature) return "the device has no cooperative matrices in compute shaders";
    if (!s.float16) return "the device has no shaderFloat16";
    if (!s.memory_model) return "the device has no vulkanMemoryModel";
    if (!s.maintenance4) return "the device has no maintenance4";
    return {};
}

}  // namespace

std::string choose_matrix_shape(const MatrixSupport& s, MatrixShape& out) {
    out = {};
    std::string why = missing_feature(s);
    if (!why.empty()) return why;
    if (s.subgroup_min == 0 || s.subgroup_min != s.subgroup_max)
        return "the device's subgroups vary in width (" + std::to_string(s.subgroup_min) + " to " + std::to_string(s.subgroup_max) + ")";
    const auto rank = [](const MatrixShape& v) { return std::make_tuple(4096 - v.m * v.n * v.k, 16 - v.n, 16 - v.m); };
    for (const VkCooperativeMatrixPropertiesKHR& p : s.shapes) {
        if (!shape_fits(p, s.subgroup_max)) continue;
        const MatrixShape v{p.MSize, p.NSize, p.KSize, kMatrixSubgroups * s.subgroup_max, s.subgroup_max};
        if (out.m == 0 || rank(v) < rank(out)) out = v;
    }
    return out.m != 0 ? std::string() : "the device lists no fp16 matrix shape of 8 or 16 with an f32 result, in one subgroup of " + std::to_string(s.subgroup_max) + " lanes";
}

}  // namespace basalt::backend::vulkan_detail
