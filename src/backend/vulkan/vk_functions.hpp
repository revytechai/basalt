// src/backend/vulkan/vk_functions.hpp - the Vulkan entry points this backend calls, loaded by name at run time.
//
// No Vulkan library is linked: the loader library is opened with the platform's dynamic library class and each entry point
// is fetched from it, so a machine without one still runs the engine and the probe says why. The lists below are the
// only place an entry point is named; the struct and the loader are generated from them.
#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

// entry points taken from the loader itself, before an instance exists
#define BASALT_VK_GLOBAL_FUNCTIONS(X) \
    X(CreateInstance)                 \
    X(EnumerateInstanceVersion)

// entry points taken with the instance
#define BASALT_VK_INSTANCE_FUNCTIONS(X)   \
    X(DestroyInstance)                    \
    X(EnumeratePhysicalDevices)           \
    X(GetPhysicalDeviceProperties2)       \
    X(GetPhysicalDeviceFeatures2)         \
    X(GetPhysicalDeviceMemoryProperties)  \
    X(GetPhysicalDeviceQueueFamilyProperties) \
    X(EnumerateDeviceExtensionProperties) \
    X(CreateDevice)                       \
    X(GetDeviceProcAddr)                  \
    X(GetPhysicalDeviceMemoryProperties2)

// entry points of a device extension that are taken with the instance; null where no driver has the extension
#define BASALT_VK_INSTANCE_OPTIONAL_FUNCTIONS(X) \
    X(GetPhysicalDeviceCooperativeMatrixPropertiesKHR)

// entry points taken with the device
#define BASALT_VK_DEVICE_FUNCTIONS(X)  \
    X(DestroyDevice)                   \
    X(GetDeviceQueue)                  \
    X(CreateCommandPool)               \
    X(DestroyCommandPool)              \
    X(ResetCommandPool)                \
    X(AllocateCommandBuffers)          \
    X(BeginCommandBuffer)              \
    X(EndCommandBuffer)                \
    X(CmdBindPipeline)                 \
    X(CmdBindDescriptorSets)           \
    X(CmdPushConstants)                \
    X(CmdDispatch)                     \
    X(CmdCopyBuffer)                   \
    X(CmdFillBuffer)                   \
    X(CmdPipelineBarrier)              \
    X(CreateBuffer)                    \
    X(DestroyBuffer)                   \
    X(GetBufferMemoryRequirements)     \
    X(AllocateMemory)                  \
    X(FreeMemory)                      \
    X(BindBufferMemory)                \
    X(MapMemory)                       \
    X(UnmapMemory)                     \
    X(CreateFence)                     \
    X(DestroyFence)                    \
    X(ResetFences)                     \
    X(WaitForFences)                   \
    X(QueueSubmit)                     \
    X(CreateShaderModule)              \
    X(DestroyShaderModule)             \
    X(CreateDescriptorSetLayout)       \
    X(DestroyDescriptorSetLayout)      \
    X(CreatePipelineLayout)            \
    X(DestroyPipelineLayout)           \
    X(CreateComputePipelines)          \
    X(DestroyPipeline)                 \
    X(CreateDescriptorPool)            \
    X(DestroyDescriptorPool)           \
    X(ResetDescriptorPool)             \
    X(AllocateDescriptorSets)          \
    X(UpdateDescriptorSets)            \
    X(CreateSemaphore)                 \
    X(DestroySemaphore)                \
    X(CreatePipelineCache)             \
    X(DestroyPipelineCache)            \
    X(GetPipelineCacheData)            \
    X(CreateQueryPool)                 \
    X(DestroyQueryPool)                \
    X(CmdResetQueryPool)               \
    X(CmdWriteTimestamp)               \
    X(GetQueryPoolResults)

// entry points a device may lack (a 1.1 device has no timeline semaphores, most have no host-pointer import); null is fine
#define BASALT_VK_DEVICE_OPTIONAL_FUNCTIONS(X) \
    X(WaitSemaphores)                  \
    X(SignalSemaphore)                 \
    X(GetSemaphoreCounterValue)        \
    X(GetMemoryHostPointerPropertiesEXT)   \
    X(GetBufferDeviceAddress)

// entry points of VK_KHR_pipeline_executable_properties, fetched only when the pipeline statistics are asked for (vk_pipeline_stats.cpp)
#define BASALT_VK_PIPELINE_STATS_FUNCTIONS(X) \
    X(GetPipelineExecutablePropertiesKHR)     \
    X(GetPipelineExecutableStatisticsKHR)

namespace basalt::backend::vulkan_detail {

/// Every entry point as a function pointer named like the call without its prefix: api.WaitForFences(...). A test
/// swaps one (a fence that times out, a lost device) on a device's own copy.
struct VkApi {
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr = nullptr;
#define X(name) PFN_vk##name name = nullptr;
    BASALT_VK_GLOBAL_FUNCTIONS(X)
    BASALT_VK_INSTANCE_FUNCTIONS(X)
    BASALT_VK_INSTANCE_OPTIONAL_FUNCTIONS(X)
    BASALT_VK_DEVICE_FUNCTIONS(X)
    BASALT_VK_DEVICE_OPTIONAL_FUNCTIONS(X)
    BASALT_VK_PIPELINE_STATS_FUNCTIONS(X)
#undef X
};

/// "VK_ERROR_DEVICE_LOST" for a result code; "VkResult <n>" for a code this table does not name.
const char* result_name(VkResult r);

}  // namespace basalt::backend::vulkan_detail
