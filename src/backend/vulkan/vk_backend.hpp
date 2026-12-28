// src/backend/vulkan/vk_backend.hpp - the Vulkan backend class, for the registry and for tests that need the Vulkan device.
#pragma once

#include "basalt/backend/backend.hpp"

#include "vk_device.hpp"

#include <memory>
#include <optional>
#include <string>

namespace basalt::backend {

/// The constructor src/backend/builtin.cpp registers.
std::unique_ptr<Backend> vulkan_make();

namespace vulkan_detail {

class VulkanBackend : public Backend {
public:
    const char* name() const override;
    Outcome enumerate(std::vector<DeviceDesc>& out) override;
    Outcome open(int index, std::unique_ptr<Device>& out) override;
    std::string real_pack_needs() const override;
    std::vector<std::string> supported_formats() const override;
    /// Where the pipeline cache file lives; empty (the default) is the platform's cache directory, named from the product constant.
    void set_cache_directory(std::string dir) { cache_dir_ = std::move(dir); }
    /// The devices this backend opens from now on are made with one queue only, whatever the card offers (see VulkanDevice::create). Off by default; for tests.
    void set_one_queue(bool on) { one_queue_ = on; }
    /// A diagnostic, off by default: the devices this backend opens from now on ask the driver for the statistics of every pipeline when it is made and log one line each (vk_pipeline_stats.cpp).
    void set_pipeline_statistics(bool on) { pipeline_statistics_ = on; }
    /// The same open, handing back the Vulkan device itself (its test hooks).
    Outcome open_vulkan(int index, std::unique_ptr<VulkanDevice>& out);
    /// FOR TESTS: the devices opened after this read their cooperative-matrix support as given, and only that is changed: the device is made with what it really has, so nothing may be dispatched
    /// that needs more. Given at open, so nothing can change a plan's capability on a device that is open.
    void set_matrix_support_for_test(MatrixSupport s) { matrix_pretended_ = std::move(s); }

private:
    Outcome runtime(std::shared_ptr<Runtime>& out);
    std::shared_ptr<Runtime> runtime_;
    std::string cache_dir_;
    std::optional<MatrixSupport> matrix_pretended_;
    bool one_queue_ = false, pipeline_statistics_ = false;
};

}  // namespace vulkan_detail
}  // namespace basalt::backend
