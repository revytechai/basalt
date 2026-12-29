// src/backend/vulkan/vk_matrix.hpp - what a device says about cooperative matrices, and whether the fp16 expert kernel (moe_experts_mma.comp) can run on it.
#pragma once

#include "vk_functions.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::backend::vulkan_detail {

inline constexpr const char* kExtCooperativeMatrix = "VK_KHR_cooperative_matrix";

/// What the kernel needs, as the device reports it (vk_runtime.cpp fills it). A test gives its own when it opens the device (VulkanBackend::set_matrix_support_for_test).
struct MatrixSupport {
    bool extension = false;        ///< VK_KHR_cooperative_matrix, on a Vulkan 1.3 device
    bool feature = false;          ///< cooperativeMatrix, with its properties saying that compute shaders may use it
    bool float16 = false;          ///< shaderFloat16
    bool int8 = false;             ///< shaderInt8: the int8 matrices and the 8-bit codes they read
    bool storage8 = false;         ///< storageBuffer8BitAccess: the codes of the weights and of the activations are read a byte at a time
    bool memory_model = false;     ///< vulkanMemoryModel: the shader compiler declares that capability for every cooperative-matrix module
    bool maintenance4 = false;     ///< the workgroup size comes from a specialization constant (LocalSizeId)
    uint32_t subgroup_min = 0, subgroup_max = 0;
    std::vector<VkCooperativeMatrixPropertiesKHR> shapes;
    /// What every cooperative-matrix module needs, then what the fp16 kernels and the int8 head add. The device is created with the features of the kinds it can run (create_logical_device): a module may
    /// only declare a capability whose feature is on.
    bool common() const { return extension && feature && memory_model && maintenance4; }
    bool fp16_kernels() const { return common() && float16; }
    bool int8_head() const { return common() && int8 && storage8; }
    bool usable() const { return fp16_kernels() || int8_head(); }
    /// Leaves out every feature `other` does not have.
    void keep_only(const MatrixSupport& other) {
        for (bool MatrixSupport::* f : {&MatrixSupport::extension, &MatrixSupport::feature, &MatrixSupport::float16, &MatrixSupport::int8, &MatrixSupport::storage8, &MatrixSupport::memory_model,
                                        &MatrixSupport::maintenance4})
            this->*f = this->*f && other.*f;
    }
};

/// What a device was created with, of what the matrix kernels ask for: the values of the create info, for the tests.
struct MatrixFeaturesOn {
    bool extension = false, float16 = false, int8 = false, storage8 = false;
};

/// The specialization constants of the expert kernel: the matrix shape M x K times K x N, the workgroup (kMatrixSubgroups subgroups), the subgroup, and KernelChoices::expert_ordered. m 0: none.
struct MatrixShape {
    uint32_t m = 0, n = 0, k = 0, lanes = 0, subgroup = 0, ordered = 0;
};
inline constexpr uint32_t kMatrixSubgroups = 4, kMatrixPairTiles = 2, kMatrixRowTiles = 4;   ///< of one workgroup; tiles of N pairs and of M weight rows a subgroup (moe_experts_mma.comp)
inline constexpr uint32_t kMatrixTokenTiles = 2;   ///< the token tiles a subgroup (dense_matrix.comp): N tokens each
inline constexpr uint32_t kMatrixShape8 = 8, kMatrixShape16 = 16;   ///< the shapes the dense matrix form has a module for (dense_matrix.comp): 8 x 8 x 8 and 16 x 16 x 16
inline constexpr uint32_t kInt8ShapeK = 128;   ///< the K values a step of the int8 head (head_i8_matrix.comp): the shape's K divides it

/// "" and the shape the expert kernel takes, or what the device lacks. Of the shapes that fit, the one with the most products comes first: a load of a matrix
/// costs several products, and a small group makes one tile of pairs only. Then many columns, many rows.
std::string choose_matrix_shape(const MatrixSupport& s, MatrixShape& out);

/// "" and the shape the int8 head takes (head_i8_matrix.comp), or why there is none: an int8 matrix shape with an int32 result, in one subgroup, not saturating. The largest comes first (the weights of
/// a row are read once for a whole tile of tokens); `refusal` gives "" for a shape that can run, or what stands against it, and then the next one is asked.
std::string choose_int8_matrix_shape(const MatrixSupport& s, const std::function<std::string(const MatrixShape&)>& refusal, MatrixShape& out);

}  // namespace basalt::backend::vulkan_detail
