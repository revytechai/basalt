// src/backend/vulkan/vk_runtime.hpp - the loaded Vulkan library and its instance, shared by the backend and its devices.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/memory_budget.hpp"
#include "basalt/platform/dynlib.hpp"

#include "vk_functions.hpp"
#include "vk_matrix.hpp"
#include "vk_queues.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::backend::vulkan_detail {

/// Whether this build made the integer-dot Q8_0 matvec shader (the glslc it was built with knows GL_EXT_integer_dot_product), and
/// if not the words that say why, as --list-backends puts them in the caps (vk_shaders.cpp).
bool int_dot_shader_built();
const char* int_dot_shader_note();

/// The version the instance asks for when the loader offers it; the least the backend works with is 1.1 (subgroup
/// properties, properties2 and features2 are core there).
inline constexpr uint32_t kApiVersionWanted = VK_API_VERSION_1_3;
inline constexpr uint32_t kApiVersionLeast = VK_API_VERSION_1_1;

/// One physical device that has a compute queue family, with what the listing needs.
struct PhysicalDevice {
    VkPhysicalDevice handle = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    uint32_t api_version = 0;           ///< what the device reports, capped by what the instance asked for
    VkPhysicalDeviceLimits limits{};
    uint32_t device_id = 0, driver_version = 0;   ///< VkPhysicalDeviceProperties::deviceID and driverVersion (a cache is keyed by them)
    uint8_t cache_uuid[VK_UUID_SIZE] = {};   ///< pipelineCacheUUID: a cache file is only valid for the driver that wrote it
    VkPhysicalDeviceMemoryProperties memory{};
    std::vector<FamilyInfo> families;   ///< every queue family, by index
    QueuePlan queues;                   ///< the compute queue and the second one
    bool buffer_address = false;        ///< core 1.2 bufferDeviceAddress: a buffer's device address, for the one-dispatch banked experts
    bool timeline_semaphores = false;   ///< core 1.2 timeline semaphores, for events and for ordering between queues
    bool host_import = false;           ///< VK_EXT_external_memory_host
    uint64_t host_import_alignment = 0; ///< minImportedHostPointerAlignment, when host_import
    bool memory_budget = false;         ///< VK_EXT_memory_budget
    bool global_priority = false;       ///< VK_KHR_global_priority: a queue can be made at a higher system priority
    bool integer_dot = false;           ///< shaderIntegerDotProduct, with core 1.3 or VK_KHR_shader_integer_dot_product
    bool integer_dot_ext = false;       ///< the extension has to be enabled at creation (a device below 1.3)
    bool subgroup_arithmetic = false;   ///< subgroup add and max in compute shaders
    bool subgroup_shuffle_32 = false;   ///< relative shuffles in compute shaders AND a subgroup that is always exactly 32 lanes wide (the shuffle-tree kernels need both)
    MatrixSupport matrix;               ///< cooperative matrices and what their shaders need besides
    uint64_t max_buffer_bytes = 0;      ///< VkPhysicalDeviceMaintenance4Properties::maxBufferSize, else the allocation limit
    uint64_t max_allocation_bytes = 0;  ///< maxMemoryAllocationSize
    DeviceDesc desc;
};

/// Whether the physical device lists the extension `name`.
bool has_extension(const VkApi& api, VkPhysicalDevice pd, const char* name);

/// What VK_EXT_memory_budget says of the device-local heaps.
MemoryBudget device_local_budget(const VkApi& api, VkPhysicalDevice pd);

class Runtime {
public:
    /// Loads the library, makes the instance and lists the devices. The reason names the failed step with the API's own
    /// text: "vkCreateInstance: VK_ERROR_INCOMPATIBLE_DRIVER (no driver found)".
    static Outcome create(std::shared_ptr<Runtime>& out);
    /// Whether the process keeps one instance of its own until it ends, so that the loader never unloads the driver while the process lives (see create): true once any instance was made.
    static bool driver_kept();
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    VkApi api;
    VkInstance instance = VK_NULL_HANDLE;
    uint32_t api_version = 0;           ///< the version the instance asked for
    std::vector<PhysicalDevice> devices;

private:
    Runtime() = default;
    Outcome list_devices();
    platform::DynLib lib_;
};

}  // namespace basalt::backend::vulkan_detail
