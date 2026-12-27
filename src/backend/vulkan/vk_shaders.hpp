// src/backend/vulkan/vk_shaders.hpp - the compiled shaders, embedded as SPIR-V words by cmake/embed_spv.cmake.
#pragma once

#include "vk_device.hpp"

namespace basalt::backend::vulkan_detail {

struct ShaderBlob {
    const char* name = "";
    const uint32_t* words = nullptr;
    size_t word_count = 0;
    uint32_t bindings = 0;     ///< storage buffers, bound 0..bindings-1
    uint32_t push_bytes = 0;   ///< the push-constant block
    bool reduces = false;      ///< has a workgroup reduction, so a module without subgroup operations exists too
};

/// The module of a shader; `shared_only` asks for the one built without subgroup operations (reducing shaders only).
const ShaderBlob& shader_blob(ShaderId id, bool shared_only);

/// Whether a shader is an opt-in variant: one no default path runs (a line of the shader table that says BASALT_OPT_IN).
bool shader_opt_in(ShaderId id);

}  // namespace basalt::backend::vulkan_detail
