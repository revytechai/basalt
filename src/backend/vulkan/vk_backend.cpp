// src/backend/vulkan/vk_backend.cpp - the Vulkan backend: lists the devices, opens one.
#include "vk_backend.hpp"

#include "basalt/backend/policy.hpp"

namespace basalt::backend {

namespace vulkan_detail {

Outcome VulkanBackend::runtime(std::shared_ptr<Runtime>& out) {
    if (!runtime_) {
        Outcome o = Runtime::create(runtime_);
        if (!o.ok) return o;
    }
    out = runtime_;
    return {};
}

const char* VulkanBackend::name() const { return kBackendVulkan; }

namespace {
/// What a real pack still needs on this backend now that the ops of a decoder step, recording, the whole sampler and the pipeline cache
/// exist (the first model on it is the P3d work).
constexpr const char* kRealPackNeeds =
    "a readable pack from the converter (a dense F16 and Q8_0 pack), a model adapter that declares it, and the ops of the model itself "
    "(Qwen4-35B-A3B: GDN, QSA, HC, PLE, STQ, MoE routing)";
}  // namespace

std::string VulkanBackend::real_pack_needs() const { return kRealPackNeeds; }

// the element formats its ops take: f32 everywhere, f16 and Q8_0 weights and caches, i32 for positions, ids and results (bf16 is not an op format here)
std::vector<std::string> VulkanBackend::supported_formats() const { return {"f32", "f16", "q8_0", "i32"}; }

Outcome VulkanBackend::enumerate(std::vector<DeviceDesc>& out) {
    std::shared_ptr<Runtime> rt;
    Outcome o = runtime(rt);
    if (!o.ok) return o;
    out.clear();
    for (const PhysicalDevice& pd : rt->devices) out.push_back(pd.desc);
    return {};
}

Outcome VulkanBackend::open_vulkan(int index, std::unique_ptr<VulkanDevice>& out) {
    std::shared_ptr<Runtime> rt;
    Outcome o = runtime(rt);
    if (!o.ok) return o;
    return VulkanDevice::create(rt, index, cache_dir_, out, one_queue_, pipeline_statistics_, matrix_pretended_ ? &*matrix_pretended_ : nullptr);
}

Outcome VulkanBackend::open(int index, std::unique_ptr<Device>& out) {
    std::unique_ptr<VulkanDevice> d;
    Outcome o = open_vulkan(index, d);
    if (!o.ok) return o;
    out = std::move(d);
    return {};
}

}  // namespace vulkan_detail

std::unique_ptr<Backend> vulkan_make() { return std::make_unique<vulkan_detail::VulkanBackend>(); }

}  // namespace basalt::backend
