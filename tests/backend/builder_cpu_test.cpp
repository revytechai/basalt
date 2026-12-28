// tests/backend/builder_cpu_test.cpp - a CPU implementation of the API (VkPhysicalDeviceType CPU: lavapipe) runs a model only when the user named the device. When the graphics card's own driver
// fails to initialise the loader leaves it out and the next device becomes device 0: the choice must refuse that in plain words (a fake list, the real choice), unless the device was named
// (a selector, or allow_cpu), and a list with both a card and a CPU device must take the card whatever the order. The probe is a stub: no driver is needed.
#include "basalt/backend/builder.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                                                \
    do {                                                                                        \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; }        \
    } while (0)
#define CHECK_MSG(c, ...)                                                                                        \
    do {                                                                                                         \
        if (!(c)) { std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } \
    } while (0)

static DeviceDesc device(int index, const char* name, DeviceKind kind, uint32_t pci_id) {
    DeviceDesc d;
    d.index = index;
    d.vendor_id = pci_id;
    d.vendor = vendor_of_id(pci_id);
    d.name = name;
    d.kind = kind;
    return d;
}
static DeviceDesc gpu(int index) { return device(index, "NVIDIA GB10", DeviceKind::Integrated, kVendorIdNvidia); }
static DeviceDesc cpu(int index) { return device(index, "llvmpipe (LLVM 19.1.7, 128 bits)", DeviceKind::Cpu, kVendorIdMesa); }

// a stub world: the Vulkan backend lists `devices`; the full probe says Available for the index it is asked about, and records that index
struct World {
    std::vector<DeviceDesc> devices;                          // the Vulkan backend's list
    std::map<std::string, std::vector<DeviceDesc>> others;    // another backend's list (CUDA's), and it is unusable: its full probe fails
    std::vector<int> probed_at;                               // the indexes the Vulkan backend was probed fully at
    int failing_index = -1;                                   // the full probe of the Vulkan device at this index fails with failing_reason
    std::string failing_reason;
    std::string enumerate_reason;                             // the Vulkan backend lists no device at all: its loader has no driver (the reason is the loader's own)
    ProbeFn fn() {
        return [this](const std::string& name, int index, ProbeLevel level) {
            ProbeReport r;
            r.name = name;
            const bool vk = name == "vulkan";
            if (vk && !enumerate_reason.empty()) {
                r.state = ProbeState::Unavailable;
                r.reason = enumerate_reason;
                return r;
            }
            r.devices = vk ? devices : others[name];
            r.state = ProbeState::NotProbed;
            if (level == ProbeLevel::Full) {
                if (vk) probed_at.push_back(index);
                r.state = vk ? ProbeState::Available : ProbeState::Unavailable;
                if (!vk) r.reason = "launch: no kernel image";
                if (vk && index == failing_index) { r.state = ProbeState::Unavailable; r.reason = failing_reason; }   // the card is listed and does not open
                r.probed_device = index;
            }
            return r;
        };
    }
};

static std::unique_ptr<Backend> none() { return nullptr; }
static const std::vector<BackendEntry> kVulkanOnly = {{"vulkan", none}};
static const std::vector<BackendEntry> kBoth = {{"cuda", none}, {"vulkan", none}};

static bool says(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

static void only_cpu_refused() {
    {   // only a CPU device is listed (the card's driver failed): auto and vulkan refuse, in words that say what to do
        for (const char* want : {"auto", "vulkan"}) {
            World w;
            w.devices = {cpu(0)};
            const BackendChoice c = BackendBuilder().want(want).choose(kVulkanOnly, w.fn());
            CHECK_MSG(c.name.empty(), "--backend %s on a list with only a CPU device chose %s", want, c.name.c_str());
            CHECK_MSG(says(c.error, "CPU implementation") && says(c.error, "llvmpipe") && says(c.error, "--device 0") && says(c.error, "no graphics card with a Vulkan driver") && !says(c.error, "did not initialise"),
                      "--backend %s: the refusal is not plain: %s", want, c.error.c_str());
        }
    }
}

static void named_device_runs() {
    {   // the user named the device (a selector, or allow_cpu): the CPU device runs
        World w;
        w.devices = {cpu(0)};
        BackendChoice c = BackendBuilder().want("vulkan").device_selector("0").choose(kVulkanOnly, w.fn());
        CHECK_MSG(c.name == "vulkan" && c.device.kind == DeviceKind::Cpu, "--backend vulkan --device 0 did not run on the CPU device: %s", c.error.c_str());
        World w2;
        w2.devices = {cpu(0)};
        c = BackendBuilder().want("auto").allow_cpu(true).choose(kVulkanOnly, w2.fn());
        CHECK_MSG(c.name == "vulkan", "allow_cpu did not allow the CPU device: %s", c.error.c_str());
    }
}

// the same rule in the pure choice over reports: a selector names the device
static void named_in_the_pure_choice() {
    ProbeReport r;
    r.name = "vulkan";
    r.state = ProbeState::Available;
    r.devices = {cpu(0)};
    BackendRequest request;
    request.want = "vulkan";
    CHECK_MSG(choose_backend(request, {r}, default_policy()).name.empty(), "a CPU device nobody named was chosen");
    request.device_selector = "0";
    const BackendChoice c = choose_backend(request, {r}, default_policy());
    CHECK_MSG(c.name == "vulkan", "the CPU device was named and refused: %s", c.error.c_str());
}

static void card_beside_cpu() {
    {   // a card and a CPU device in one list: the card, whatever the order, and the probe is made on the card's index
        for (const bool cpu_first : {true, false}) {
            for (const char* want : {"auto", "vulkan"}) {
                World w;
                w.devices = cpu_first ? std::vector<DeviceDesc>{cpu(0), gpu(1)} : std::vector<DeviceDesc>{gpu(0), cpu(1)};
                const int card = cpu_first ? 1 : 0;
                const BackendChoice c = BackendBuilder().want(want).choose(kVulkanOnly, w.fn());
                CHECK_MSG(c.name == "vulkan" && c.device.kind != DeviceKind::Cpu && c.device.index == card, "--backend %s, cpu first %d: chose %s (index %d): %s", want, (int) cpu_first,
                          c.device.name.c_str(), c.device.index, c.error.c_str());
                CHECK_MSG(!w.probed_at.empty() && w.probed_at.back() == card, "--backend %s, cpu first %d: the full probe was made at %d, not at the card's %d", want, (int) cpu_first,
                          w.probed_at.empty() ? -1 : w.probed_at.back(), card);
            }
        }
    }
}

static void card_alone() {
    {   // a card alone is unchanged
        World w;
        w.devices = {gpu(0)};
        const BackendChoice c = BackendBuilder().want("auto").choose(kVulkanOnly, w.fn());
        CHECK(c.name == "vulkan" && c.device.index == 0);
    }
}

static void card_beside_cpu_with_cuda() {
    {   // CUDA is compiled in: either it lists nothing, or it lists the same card (with its identity) and is unusable; Vulkan lists [CPU, card] or [card, CPU]: the card in every case
        for (const bool cuda_lists_card : {false, true}) {
            for (const bool cpu_first : {true, false}) {
                for (const char* want : {"auto", "vulkan"}) {
                    World w;
                    DeviceDesc card_vk = gpu(0), card_cuda = gpu(0);
                    card_vk.uuid = card_cuda.uuid = "0123456789abcdef0123456789abcdef";
                    card_vk.bus_id = card_cuda.bus_id = "0000:01:00.0";
                    card_vk.index = cpu_first ? 1 : 0;
                    DeviceDesc cp = cpu(cpu_first ? 0 : 1);
                    w.devices = cpu_first ? std::vector<DeviceDesc>{cp, card_vk} : std::vector<DeviceDesc>{card_vk, cp};
                    if (cuda_lists_card) w.others["cuda"] = {card_cuda};
                    const BackendChoice c = BackendBuilder().want(want).choose(kBoth, w.fn());
                    CHECK_MSG(c.name == "vulkan" && c.device.kind != DeviceKind::Cpu && c.device.index == card_vk.index,
                              "--backend %s, CUDA %s, cpu first %d: chose '%s' (%s) at %d: %s", want, cuda_lists_card ? "lists the card" : "lists nothing", (int) cpu_first, c.name.c_str(),
                              c.device.name.c_str(), c.device.index, c.error.c_str());
                    CHECK_MSG(!w.probed_at.empty() && w.probed_at.back() == card_vk.index, "--backend %s, CUDA %s, cpu first %d: the full probe of vulkan was made at %d, not at the card's %d", want,
                              cuda_lists_card ? "lists the card" : "lists nothing", (int) cpu_first, w.probed_at.empty() ? -1 : w.probed_at.back(), card_vk.index);
                }
            }
        }
    }
}

static void listed_card_fails() {
    {   // a card is LISTED but fails its probe (does not open): the choice does not move on to the CPU device beside it; the error is the driver's own, with the step that failed
        for (const bool cpu_first : {true, false}) {
            for (const char* want : {"auto", "vulkan"}) {
                World w;
                const int card = cpu_first ? 1 : 0;
                w.devices = cpu_first ? std::vector<DeviceDesc>{cpu(0), gpu(1)} : std::vector<DeviceDesc>{gpu(0), cpu(1)};
                w.failing_index = card;
                w.failing_reason = "open: vkCreateDevice: VK_ERROR_INITIALIZATION_FAILED";
                const BackendChoice c = BackendBuilder().want(want).choose(kVulkanOnly, w.fn());
                CHECK_MSG(c.name.empty(), "--backend %s, cpu first %d: the card did not open and the choice went on to %s", want, (int) cpu_first, c.name.c_str());
                CHECK_MSG(says(c.error, "open: vkCreateDevice: VK_ERROR_INITIALIZATION_FAILED") && !says(c.error, "CPU implementation"), "--backend %s, cpu first %d: the error is not the driver's own: %s", want,
                          (int) cpu_first, c.error.c_str());
            }
        }
    }
}

// a device is named and no backend lists any: the refusal gives each backend's own reason, not only "no backend lists a device"
static void named_device_no_driver() {
    for (const char* want : {"auto", "vulkan"}) {
        World w;
        w.enumerate_reason = "vkCreateInstance: VK_ERROR_INCOMPATIBLE_DRIVER (no driver found, or none could start; VK_LOADER_DEBUG=error shows why)";
        const BackendChoice c = BackendBuilder().want(want).device_selector("0").choose(kVulkanOnly, w.fn());
        CHECK_MSG(c.name.empty(), "--backend %s --device 0 with no driver chose %s", want, c.name.c_str());
        CHECK_MSG(says(c.error, "no backend lists a device") && says(c.error, "vulkan") && says(c.error, "VK_ERROR_INCOMPATIBLE_DRIVER") && says(c.error, "VK_LOADER_DEBUG=error"),
                  "--backend %s --device 0 with no driver: the refusal gives no reason: %s", want, c.error.c_str());
    }
}

int main() {
    named_device_no_driver();
    only_cpu_refused();
    named_in_the_pure_choice();
    named_device_runs();
    card_beside_cpu();
    card_alone();
    card_beside_cpu_with_cuda();
    listed_card_fails();
    std::printf(g_fail == 0 ? "builder_cpu_test: ok\n" : "builder_cpu_test: FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
