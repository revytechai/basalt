// tests/backend/policy_test.cpp - choose_backend over stub probe reports: which backend each vendor gets, what the log and
// the refusal say, and that a probe which answers Available for everything (the liar) is told apart from the honest ones.
#include "basalt/backend/builder.hpp"
#include "basalt/backend/policy.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CHECK_STR(got, want)                                                                         \
    do {                                                                                             \
        const std::string g_ = (got);                                                                \
        const std::string w_ = (want);                                                               \
        if (g_ != w_) { std::printf("FAIL %s:%d: got \"%s\" want \"%s\"\n", __FILE__, __LINE__, g_.c_str(), w_.c_str()); ++g_fail; } \
    } while (0)

static DeviceDesc dev(uint32_t pci_id, const char* name, int index = 0) {
    DeviceDesc d;
    d.index = index;
    d.vendor_id = pci_id;
    d.vendor = vendor_of_id(pci_id);
    d.name = name;
    return d;
}

static ProbeReport rep(const char* name, ProbeState state, std::vector<DeviceDesc> devices, const char* reason = "") {
    ProbeReport r;
    r.name = name;
    r.state = state;
    r.reason = reason;
    r.devices = std::move(devices);
    return r;
}

static const char* kCudaGone = "cudaGetDeviceCount: no CUDA-capable device is detected (code 100)";
static const char* kVulkanGone = "vkCreateInstance: VK_ERROR_INCOMPATIBLE_DRIVER (no ICD found)";

static bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
static bool log_has(const BackendChoice& c, const std::string& part) {
    for (const std::string& l : c.log)
        if (has(l, part)) return true;
    return false;
}

// What a case expects of the choice; empty strings and Other are "no expectation".
struct Expect {
    std::string name;                 // "" = a refusal
    bool check_vendor = false;
    Vendor vendor = Vendor::Other;    // of the chosen device
    std::vector<std::string> log_has;
    std::vector<std::string> error_has;
    std::vector<std::string> error_lacks;
};

static bool meets(const BackendChoice& c, const Expect& e) {
    if (c.name != e.name) return false;
    if (e.check_vendor && c.device.vendor != e.vendor) return false;
    for (const std::string& s : e.log_has)
        if (!log_has(c, s)) return false;
    for (const std::string& s : e.error_has)
        if (!has(c.error, s)) return false;
    for (const std::string& s : e.error_lacks)
        if (has(c.error, s)) return false;
    return true;
}

struct Case {
    const char* title;
    BackendRequest request;
    std::vector<ProbeReport> reports;   // what the honest probes say
    Expect expect;
    bool liar_equal = false;            // the case is one the liar answers like the truth (nothing fails there)
};

// the liar: Available for every name asked about, with a made-up NVIDIA device
static std::vector<ProbeReport> liar_reports(const Case& c) {
    std::vector<ProbeReport> out;
    std::vector<std::string> names;
    for (const ProbeReport& r : c.reports) names.push_back(r.name);
    if (c.request.want != "auto") {
        bool known = false;
        for (const std::string& n : names) known = known || n == c.request.want;
        if (!known) names.push_back(c.request.want);
    }
    for (const std::string& n : names) out.push_back(rep(n.c_str(), ProbeState::Available, {dev(kVendorIdNvidia, "liar GPU")}));
    return out;
}

static std::vector<Case> cases() {
    const DeviceDesc nv = dev(kVendorIdNvidia, "NVIDIA GB10");
    BackendRequest forced_cuda;
    forced_cuda.want = "cuda";
    BackendRequest forced_metal;
    forced_metal.want = "metal";
    BackendRequest forced_vulkan3;
    forced_vulkan3.want = "vulkan";
    forced_vulkan3.device = 3;

    std::vector<Case> v;
    {
        Case c{"nvidia, cuda available", {}, {rep("cuda", ProbeState::Available, {nv}), rep("vulkan", ProbeState::NotProbed, {nv})},
               {"cuda", true, Vendor::Nvidia, {"cuda: chosen", "vulkan: not probed, cuda preferred and available"}, {}, {}}, true};
        v.push_back(c);
    }
    v.push_back({"nvidia, cuda unavailable",
                 {},
                 {rep("cuda", ProbeState::Unavailable, {}, kCudaGone), rep("vulkan", ProbeState::Available, {nv})},
                 {"vulkan", true, Vendor::Nvidia, {kCudaGone, "vulkan: chosen"}, {}, {}}});
    v.push_back({"amd",
                 {},
                 {rep("vulkan", ProbeState::Available, {dev(kVendorIdAmd, "Radeon")})},
                 {"vulkan", true, Vendor::Amd, {"hip: not compiled in"}, {}, {}}});
    v.push_back({"intel",
                 {},
                 {rep("vulkan", ProbeState::Available, {dev(kVendorIdIntel, "Arc")})},
                 {"vulkan", true, Vendor::Intel, {"level-zero: not compiled in"}, {}, {}}});
    v.push_back({"software (lavapipe, vendor id 0x10005)",
                 {},
                 {rep("vulkan", ProbeState::Available, {dev(kVendorIdMesa, "llvmpipe")})},
                 {"vulkan", true, Vendor::Software, {}, {}, {}}});
    v.push_back({"other vendor",
                 {},
                 {rep("vulkan", ProbeState::Available, {dev(0x1234, "Mystery")})},
                 {"vulkan", true, Vendor::Other, {}, {}, {}}});
    v.push_back({"several vendors: nvidia sets the order",
                 {},
                 {rep("vulkan", ProbeState::NotProbed, {dev(kVendorIdAmd, "Radeon")}), rep("cuda", ProbeState::Available, {nv})},
                 {"cuda", true, Vendor::Nvidia, {}, {}, {}},
                 true});
    v.push_back({"nothing available",
                 {},
                 {rep("cuda", ProbeState::Unavailable, {nv}, kCudaGone), rep("vulkan", ProbeState::Unavailable, {nv}, kVulkanGone)},
                 {"", false, Vendor::Other, {}, {kCudaGone, kVulkanGone}, {}}});
    v.push_back({"forced cuda, cuda unavailable, vulkan available",
                 forced_cuda,
                 {rep("cuda", ProbeState::Unavailable, {nv}, kCudaGone), rep("vulkan", ProbeState::Available, {nv})},
                 {"", false, Vendor::Other, {}, {"backend cuda: forced, probe failed: ", kCudaGone}, {"vulkan"}}});
    v.push_back({"forced metal, no such backend",
                 forced_metal,
                 {rep("cuda", ProbeState::Available, {nv}), rep("vulkan", ProbeState::Available, {nv})},
                 {"", false, Vendor::Other, {}, {"backend metal: not compiled in"}, {}}});
    v.push_back({"available with no device",
                 {},
                 {rep("cuda", ProbeState::Available, {}), rep("vulkan", ProbeState::Available, {nv})},
                 {"vulkan", true, Vendor::Nvidia, {"cuda: skipped, probe reported available with no device"}, {}, {}}});
    v.push_back({"forced vulkan on a device it lacks",
                 forced_vulkan3,
                 {rep("vulkan", ProbeState::Available, {nv})},
                 {"", false, Vendor::Other, {}, {"backend vulkan: device 3 not found (1 device)"}, {}},
                 true});
    return v;
}

int main() {
    // the name, vendor and id tables
    CHECK(vendor_of_id(kVendorIdNvidia) == Vendor::Nvidia);
    CHECK(vendor_of_id(kVendorIdAmd) == Vendor::Amd);
    CHECK(vendor_of_id(kVendorIdIntel) == Vendor::Intel);
    CHECK(vendor_of_id(kVendorIdApple) == Vendor::Apple);
    CHECK(vendor_of_id(kVendorIdMesa) == Vendor::Software);
    CHECK(vendor_of_id(0x1234) == Vendor::Other);
    CHECK_STR(vendor_name(Vendor::Nvidia), "NVIDIA");
    CHECK_STR(order_for(default_policy(), Vendor::Nvidia).front(), "cuda");
    CHECK(order_for(default_policy(), Vendor::Software).size() == 1);

    const PolicyTable& table = default_policy();
    for (const Case& c : cases()) {
        // the honest probes
        const BackendChoice honest = choose_backend(c.request, c.reports, table);
        if (!meets(honest, c.expect)) {
            std::printf("FAIL %s: honest probes: name \"%s\", error \"%s\"\n", c.title, honest.name.c_str(), honest.error.c_str());
            for (const std::string& l : honest.log) std::printf("    log: %s\n", l.c_str());
            ++g_fail;
        }
        // the liar: every case where something fails or another vendor owns the device must NOT be met by it
        Case liar = c;
        liar.reports = liar_reports(c);
        const BackendChoice lied = choose_backend(c.request, liar.reports, table);
        const bool liar_meets = meets(lied, c.expect);
        if (c.liar_equal) {
            CHECK(liar_meets);
        } else if (liar_meets) {
            std::printf("FAIL %s: the liar probe passed this case, so it checks nothing\n", c.title);
            ++g_fail;
        }
    }

    // the refusal lists every reason, one per line, in policy order (cuda before vulkan)
    {
        const BackendChoice c = choose_backend({}, {rep("vulkan", ProbeState::Unavailable, {dev(kVendorIdNvidia, "x")}, "second reason"),
                                                    rep("cuda", ProbeState::Unavailable, {dev(kVendorIdNvidia, "x")}, "first reason")},
                                               table);
        CHECK(c.name.empty());
        const size_t first = c.error.find("first reason"), second = c.error.find("second reason");
        CHECK(first != std::string::npos && second != std::string::npos && first < second);
        CHECK(c.error.find('\n') != std::string::npos);
    }
    // a chosen device is the one at the requested index
    {
        BackendRequest r;
        r.device = 1;
        const BackendChoice c = choose_backend(r, {rep("cuda", ProbeState::Available, {dev(kVendorIdNvidia, "a", 0), dev(kVendorIdNvidia, "b", 1)})}, table);
        CHECK_STR(c.name, "cuda");
        CHECK_STR(c.device.name, "b");
    }
    if (g_fail == 0) std::printf("policy_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
