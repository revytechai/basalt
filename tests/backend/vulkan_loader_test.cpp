// tests/backend/vulkan_loader_test.cpp - the loader and the listing: the probe at the listing level over an absent driver,
// and the capabilities read from the device. Run as `vulkan_loader_test absent` (ctest sets VK_ICD_FILENAMES to a
// file that is not there) or `vulkan_loader_test present` (the lavapipe ICD, or the system's).
#include "vulkan_test.hpp"

#include "basalt/backend/policy.hpp"
#include "basalt/backend/builder.hpp"
#include "basalt/backend/memory_budget.hpp"
#include "basalt/backend/probe.hpp"
#include "basalt/backend/selector.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>

using namespace vkt;

static void absent() {
    VulkanBackend b;
    const ProbeReport r = probe_backend(b, 0, ProbeLevel::Enumerate);
    CHECK(r.state == ProbeState::Unavailable);
    CHECK_MSG(has(r.reason, "vkCreateInstance"), "reason: %s", r.reason.c_str());
    CHECK_MSG(has(r.reason, "VK_ERROR_INCOMPATIBLE_DRIVER"), "reason: %s", r.reason.c_str());
    CHECK(r.devices.empty());
    std::printf("absent driver: %s\n", r.reason.c_str());
}

// when a driver's budget is used, over numbers given by hand
static void budget_rule() {
    constexpr uint64_t g = 1ull << 30;
    const MemoryBudget freebsd = {1 * g, 123 * g, 0};   // lavapipe on FreeBSD: a 124 GiB heap, a data size limit of 1 GiB
    CHECK(budget_contradicts(freebsd, true, 124 * g, 0, 70 * g));
    CHECK(budget_contradicts({60 * g, 64 * g, 0}, true, 124 * g, 0, 50 * g));   // the same driver without the limit, on a loaded host
    CHECK(!budget_contradicts(freebsd, false, 124 * g, 0, 70 * g));   // a discrete card: other programs do use its memory
    CHECK(!budget_contradicts({1 * g, 15 * g, 0}, false, 16 * g, 0, 70 * g));
    CHECK(!budget_contradicts({100 * g, 0, 100 * g}, true, 124 * g, 0, 100 * g));   // a unified device whose numbers agree
    CHECK(!budget_contradicts({100 * g, 60 * g, 40 * g}, true, 124 * g, 60 * g, 90 * g));   // the usage is ours: a large model is loaded
    CHECK(!budget_contradicts({120 * g, 70 * g, 50 * g}, true, 124 * g, 0, 52 * g));   // a driver that counts the whole system, and is right
    CHECK(!budget_contradicts({2 * g, 0, 2 * g}, true, 124 * g, 0, 70 * g));   // a small budget alone is a limit someone set, not a contradiction
    CHECK(!budget_contradicts(freebsd, true, 124 * g, 0, 0));   // the RAM is unknown: nothing to judge it by
}

static void present() {
    VulkanBackend b;
    std::vector<DeviceDesc> devices;
    Outcome o = b.enumerate(devices);
    if (!o.ok) no_device("no vulkan device", o.why);
    CHECK(devices.size() >= 1);
    const DeviceDesc& d = devices[0];
    std::printf("device 0: %s, driver '%s', vendor id 0x%x\n", d.name.c_str(), d.driver.c_str(), (unsigned) d.vendor_id);
    const Capabilities& c = d.caps;
    std::printf("caps: unified %d, f16 arith %d, f16 storage %d, int8 dot %d, subgroup %u, shared %llu, max buffer %llu, "
                "max storage range %llu, total %llu, free %llu\n",
                c.unified_memory, c.f16_arith, c.f16_storage, c.int8_dot, c.subgroup_size, (unsigned long long) c.shared_bytes,
                (unsigned long long) c.max_buffer_bytes, (unsigned long long) c.max_storage_range_bytes,
                (unsigned long long) c.total_bytes, (unsigned long long) c.free_bytes);
    CHECK(d.index == 0);
    CHECK(c.subgroup_size > 0);
    CHECK(c.shared_bytes > 0);
    CHECK(c.max_buffer_bytes > 0);
    CHECK(c.max_storage_range_bytes > 0);
    CHECK(c.total_bytes > 0);
    CHECK(c.free_source != FreeBytesSource::Unknown);
    // a device that shares the host's memory reports a free figure the RAM bears out, whatever its driver's budget says; an open device agrees with the listing
    const uint64_t ram = basalt::platform::available_memory();
    if (c.unified_memory && ram != 0) CHECK_MSG(c.free_bytes >= std::min(ram, c.total_bytes) / 4, "free %llu, RAM available %llu", (unsigned long long) c.free_bytes, (unsigned long long) ram);
    {
        std::unique_ptr<VulkanDevice> dev;
        CHECK(b.open_vulkan(0, dev).ok);
        if (dev && c.unified_memory && ram != 0) CHECK_MSG(dev->free_bytes() >= std::min(ram, c.total_bytes) / 4, "open device: free %llu", (unsigned long long) dev->free_bytes());
        if (dev) CHECK(dev->desc().caps.budget_ignored == c.budget_ignored && !(c.budget_ignored && c.free_source == FreeBytesSource::Budget));
    }
    // the identity a pairing uses: the device UUID is read (32 hex digits); a software device has no PCI address and says so
    std::printf("identity: uuid %s, pci address '%s', luid '%s'\n", d.uuid.c_str(), d.bus_id.c_str(), d.luid.c_str());
    CHECK_MSG(d.uuid.size() == 32 && d.uuid.find_first_not_of("0123456789abcdef") == std::string::npos, "uuid '%s'", d.uuid.c_str());
    // selected by its own UUID (a prefix of the one just read), alone and through the builder, as the CLI's device word does
    {
        const DeviceSelection sel = select_device(d.uuid.substr(0, 12), devices);
        CHECK_MSG(sel.ok && sel.index == 0, "selecting by uuid prefix: %s", sel.error.c_str());
        const std::vector<BackendEntry> entries = {{"vulkan", nullptr}};
        const ProbeFn probe = [&](const std::string&, int, ProbeLevel) {
            ProbeReport r;
            r.name = "vulkan";
            r.state = ProbeState::Available;
            r.devices = devices;
            return r;
        };
        const BackendChoice c = BackendBuilder().want("vulkan").device_selector(d.uuid.substr(0, 12)).choose(entries, probe);
        CHECK_MSG(c.name == "vulkan" && c.device.uuid == d.uuid, "chosen '%s': %s", c.name.c_str(), c.error.c_str());
        std::printf("selected by uuid prefix %s: %s\n", d.uuid.substr(0, 12).c_str(), c.device.name.c_str());
    }
    std::printf("kind: %s\n", device_kind_name(d.kind));
    if (d.name.find("llvmpipe") != std::string::npos) CHECK(d.kind == DeviceKind::Cpu);
    CHECK(d.kind != DeviceKind::Unknown);
    if (d.name.find("llvmpipe") != std::string::npos) CHECK_MSG(d.bus_id.empty(), "a software device has no PCI address: '%s'", d.bus_id.c_str());
    else CHECK_MSG(d.bus_id.empty() || (d.bus_id.size() == 12 && d.bus_id[4] == ':' && d.bus_id[7] == ':' && d.bus_id[10] == '.'), "pci address '%s'", d.bus_id.c_str());
    CHECK(c.free_bytes <= c.total_bytes);
    CHECK(!d.name.empty());
    if (d.name.find("llvmpipe") != std::string::npos) {   // the CPU implementation lavapipe is
        CHECK(d.vendor_id == kVendorIdMesa);
        CHECK(d.vendor == Vendor::Software);
        CHECK(c.unified_memory);
    }
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "present";
    budget_rule();   // needs no device
    if (mode == "absent") absent();
    else present();
    return finish("vulkan_loader_test");
}
