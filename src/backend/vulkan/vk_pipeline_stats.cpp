// src/backend/vulkan/vk_pipeline_stats.cpp - what the driver says of each pipeline it compiled (VK_KHR_pipeline_executable_properties): registers, local memory, stack, shared memory, binary size.
//
// A diagnostic (VulkanBackend::set_pipeline_statistics, `model_run --pipeline-stats`), off by default: then the extension is not looked for, no feature is enabled, no entry point is fetched and a
// pipeline is made as always. On, every pipeline is asked once, when it is made, and gives one line; no command is added to any queue. What it is for: a kernel that chooses a matrix or a large array
// by a loop index is compiled to per-thread local memory, which is many times slower than registers, and nothing but these numbers shows it. tools/pipeline_stats.py reads the lines.
#include "vk_device.hpp"

#include "vk_common.hpp"

#include "basalt/log.hpp"

#include <cstdio>
#include <cstring>

namespace basalt::backend::vulkan_detail {

namespace {

/// A driver's text as a quoted word of the line.
std::string quoted(const char* text) {
    std::string s = "\"";
    for (const char* c = text; *c != 0; ++c) s += *c == '"' ? '\'' : *c == '\n' ? ' ' : *c;
    return s + "\"";
}

std::string value_text(const VkPipelineExecutableStatisticKHR& s) {
    char num[64];
    switch (s.format) {
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: return s.value.b32 != VK_FALSE ? "true" : "false";
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: return std::to_string(s.value.i64);
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: return std::to_string(s.value.u64);
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: std::snprintf(num, sizeof num, "%.6g", s.value.f64); return num;
    default: return "unknown-format-" + std::to_string((int) s.format);
    }
}

/// `spec=ID:VALUE,...` of the 32-bit constants the pipeline was made with, `spec=none` without any.
std::string spec_text(const VkSpecializationInfo* spec) {
    if (spec == nullptr || spec->mapEntryCount == 0) return "spec=none";
    std::string s = "spec=";
    for (uint32_t i = 0; i < spec->mapEntryCount; ++i) {
        const VkSpecializationMapEntry& e = spec->pMapEntries[i];
        s += (i == 0 ? "" : ",") + std::to_string(e.constantID) + ":";
        uint32_t v = 0;
        if (e.size != sizeof v || e.offset + e.size > spec->dataSize) { s += "?"; continue; }
        std::memcpy(&v, static_cast<const char*>(spec->pData) + e.offset, sizeof v);
        s += std::to_string(v);
    }
    return s;
}

}  // namespace

void VulkanDevice::pipeline_stats_line(const std::string& text) {
    pipeline_stats_lines_.push_back("pipeline statistics: " + text);
    log::info(kLogTag, "%s", pipeline_stats_lines_.back().c_str());
}

bool VulkanDevice::prepare_pipeline_statistics(VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR& feature) {
    feature = {};
    feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    if (!has_extension(api_, pd_.handle, kExtPipelineExecutable)) {
        pipeline_stats_line(std::string("not available: the device has no ") + kExtPipelineExecutable);
        return false;
    }
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feature;
    api_.GetPhysicalDeviceFeatures2(pd_.handle, &f2);
    feature.pNext = nullptr;
    if (feature.pipelineExecutableInfo == VK_TRUE) return true;
    pipeline_stats_line(std::string("not available: the device has ") + kExtPipelineExecutable + " without its feature pipelineExecutableInfo");
    return false;
}

void VulkanDevice::load_pipeline_statistics() {
#define X(name) api_.name = reinterpret_cast<PFN_vk##name>(api_.GetDeviceProcAddr(device_, "vk" #name));
    BASALT_VK_PIPELINE_STATS_FUNCTIONS(X)
#undef X
    if (api_.GetPipelineExecutablePropertiesKHR != nullptr && api_.GetPipelineExecutableStatisticsKHR != nullptr) return;
    pipeline_stats_ = false;
    pipeline_stats_line(std::string("not available: the device has ") + kExtPipelineExecutable + " without its entry points");
}

void VulkanDevice::report_pipeline(const char* kernel, const char* module, const VkSpecializationInfo* spec, VkPipeline pipeline) {
    std::string line = std::string("kernel=") + kernel + (std::strcmp(kernel, module) != 0 ? std::string(" module=") + module : "") + " " + spec_text(spec);
    const auto failed = [&](const char* call, VkResult r) { pipeline_stats_line(line + " error=" + quoted(call_text(call, r).c_str())); };
    VkPipelineInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    info.pipeline = pipeline;
    uint32_t n = 0;
    VkResult r = api_.GetPipelineExecutablePropertiesKHR(device_, &info, &n, nullptr);
    if (r != VK_SUCCESS) return failed("vkGetPipelineExecutablePropertiesKHR", r);
    std::vector<VkPipelineExecutablePropertiesKHR> executables(n);
    for (auto& e : executables) { e = {}; e.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR; }
    if (n > 0 && (r = api_.GetPipelineExecutablePropertiesKHR(device_, &info, &n, executables.data())) != VK_SUCCESS) return failed("vkGetPipelineExecutablePropertiesKHR", r);
    if (n == 0) return pipeline_stats_line(line + " error=\"the driver names no executable\"");
    for (uint32_t i = 0; i < n; ++i) {   // a compute pipeline has one on the drivers known; each has its own numbers
        line += " executable=" + quoted(executables[i].name) + " subgroup=" + std::to_string(executables[i].subgroupSize);
        VkPipelineExecutableInfoKHR ei{};
        ei.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        ei.pipeline = pipeline;
        ei.executableIndex = i;
        uint32_t k = 0;
        if ((r = api_.GetPipelineExecutableStatisticsKHR(device_, &ei, &k, nullptr)) != VK_SUCCESS) return failed("vkGetPipelineExecutableStatisticsKHR", r);
        std::vector<VkPipelineExecutableStatisticKHR> stats(k);
        for (auto& s : stats) { s = {}; s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR; }
        if (k > 0 && (r = api_.GetPipelineExecutableStatisticsKHR(device_, &ei, &k, stats.data())) != VK_SUCCESS) return failed("vkGetPipelineExecutableStatisticsKHR", r);
        for (uint32_t j = 0; j < k; ++j) line += " " + quoted(stats[j].name) + "=" + value_text(stats[j]);
    }
    pipeline_stats_line(line);
}

}  // namespace basalt::backend::vulkan_detail
