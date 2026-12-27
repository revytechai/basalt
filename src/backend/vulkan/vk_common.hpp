// src/backend/vulkan/vk_common.hpp - small values and helpers the device's files share.
#pragma once

#include "vk_runtime.hpp"

#include <cstdint>
#include <string>

namespace basalt::backend::vulkan_detail {

#ifndef BASALT_PRODUCT_NAME
#error "BASALT_PRODUCT_NAME is set by cmake/vulkan_backend.cmake from the project name"
#endif
/// The one place the product name enters this backend: the instance's names, and the directory of the pipeline cache.
inline constexpr const char* kProductName = BASALT_PRODUCT_NAME;
inline constexpr const char* kLogTag = "vulkan";
inline constexpr uint32_t kNsPerMs = 1'000'000;
inline constexpr const char* kExtHostImport = "VK_EXT_external_memory_host";
inline constexpr const char* kExtMemoryBudget = "VK_EXT_memory_budget";
inline constexpr const char* kExtGlobalPriority = "VK_KHR_global_priority";
inline constexpr const char* kExtIntegerDot = "VK_KHR_shader_integer_dot_product";
inline constexpr const char* kExtPipelineExecutable = "VK_KHR_pipeline_executable_properties";
/// What every block buffer can be used for: shader storage, and either end of a copy.
inline constexpr VkBufferUsageFlags kBlockUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }
inline std::string call_text(const char* call, VkResult r) { return std::string(call) + ": " + result_name(r); }

/// The file a device's pipeline cache lives in, keyed by everything that makes a cache valid for one device and driver: vendor id,
/// device id, driver version and pipelineCacheUUID. No device is assumed to be the first or the only one.
std::string pipeline_cache_file_name(uint32_t vendor_id, uint32_t device_id, uint32_t driver_version, const uint8_t* cache_uuid);

/// The platform's cache directory for this product (XDG_CACHE_HOME or ~/.cache, ~/Library/Caches, %LOCALAPPDATA%), the product name
/// last; empty when the platform names none. Nothing is created.
std::string platform_cache_directory();

}  // namespace basalt::backend::vulkan_detail
