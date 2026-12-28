// src/backend/vulkan/vk_matrix.cpp - the choice of a cooperative-matrix shape: the fp16 expert kernel's (moe_experts_mma.comp) and the int8 head's (head_i8_matrix.comp).
#include "vk_matrix.hpp"

#include <algorithm>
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

/// An int8 shape: A and B are int8, the result int32, one subgroup, not saturating. The K values divide the step of 128 the shader stages the codes in.
bool int8_shape_fits(const VkCooperativeMatrixPropertiesKHR& p, uint32_t subgroup) {
    const bool types = p.AType == VK_COMPONENT_TYPE_SINT8_KHR && p.BType == VK_COMPONENT_TYPE_SINT8_KHR && p.CType == VK_COMPONENT_TYPE_SINT32_KHR && p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR;
    const bool sizes = p.MSize * p.NSize % subgroup == 0 && p.KSize != 0 && kInt8ShapeK % p.KSize == 0;
    return types && sizes && p.saturatingAccumulation == VK_FALSE && p.scope == VK_SCOPE_SUBGROUP_KHR;
}

/// The shapes that fit, the one with the most products first, then many columns, then many rows. "" or that the subgroups vary.
template <typename Fits>
std::string shapes_by_size(const MatrixSupport& s, Fits fits, std::vector<MatrixShape>& out) {
    if (s.subgroup_min == 0 || s.subgroup_min != s.subgroup_max)
        return "the device's subgroups vary in width (" + std::to_string(s.subgroup_min) + " to " + std::to_string(s.subgroup_max) + ")";
    for (const VkCooperativeMatrixPropertiesKHR& p : s.shapes)
        if (fits(p, s.subgroup_max)) out.push_back({p.MSize, p.NSize, p.KSize, kMatrixSubgroups * s.subgroup_max, s.subgroup_max});
    const auto size = [](const MatrixShape& v) { return std::make_tuple((uint64_t) v.m * v.n * v.k, v.n, v.m); };
    std::stable_sort(out.begin(), out.end(), [&](const MatrixShape& a, const MatrixShape& b) { return size(a) > size(b); });
    return {};
}

}  // namespace

std::string choose_matrix_shape(const MatrixSupport& s, MatrixShape& out) {
    out = {};
    std::string why = missing_feature(s);
    if (!why.empty()) return why;
    std::vector<MatrixShape> shapes;
    if (!(why = shapes_by_size(s, shape_fits, shapes)).empty()) return why;
    if (!shapes.empty()) out = shapes.front();
    return out.m != 0 ? std::string() : "the device lists no fp16 matrix shape of 8 or 16 with an f32 result, in one subgroup of " + std::to_string(s.subgroup_max) + " lanes";
}

std::string choose_int8_matrix_shape(const MatrixSupport& s, const std::function<std::string(const MatrixShape&)>& refusal, MatrixShape& out) {
    out = {};
    std::string why;
    if (!s.extension) return std::string("the device has no ") + kExtCooperativeMatrix + " (with Vulkan 1.3)";
    if (!s.feature) return "the device has no cooperative matrices in compute shaders";
    if (!s.int8) return "the device has no shaderInt8";
    if (!s.storage8) return "the device has no storageBuffer8BitAccess (the codes are read a byte at a time)";
    if (!s.memory_model) return "the device has no vulkanMemoryModel";
    if (!s.maintenance4) return "the device has no maintenance4";
    std::vector<MatrixShape> shapes;
    if (!(why = shapes_by_size(s, int8_shape_fits, shapes)).empty()) return why;
    for (const MatrixShape& v : shapes) {   // a large shape that this build or a limit of the device refuses leaves the next one
        const std::string no = refusal(v);
        if (no.empty()) {
            out = v;
            return {};
        }
        why += (why.empty() ? "" : "; ") + std::to_string(v.m) + " x " + std::to_string(v.n) + " x " + std::to_string(v.k) + ": " + no;
    }
    return !why.empty() ? why : "the device lists no int8 matrix shape with an int32 result, in one subgroup of " + std::to_string(s.subgroup_max) + " lanes";
}

}  // namespace basalt::backend::vulkan_detail
