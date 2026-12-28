// tests/backend/builder_test.cpp - BackendBuilder::choose probes lazily: which names the probe is asked about, and in what
// order. A recording probe appends every name it is asked to probe fully; listing (Enumerate) is recorded apart.
#include "basalt/backend/builder.hpp"
#include "fake_backend.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static std::string join(const std::vector<std::string>& v) {
    std::string s = "[";
    for (const std::string& x : v) s += (s.size() > 1 ? "," : "") + x;
    return s + "]";
}
#define CHECK_CALLS(got, ...)                                                                                  \
    do {                                                                                                       \
        const std::vector<std::string> g_ = (got);                                                             \
        const std::vector<std::string> w_ = {__VA_ARGS__};                                                     \
        if (g_ != w_) { std::printf("FAIL %s:%d: calls %s want %s\n", __FILE__, __LINE__, join(g_).c_str(), join(w_).c_str()); ++g_fail; } \
    } while (0)

static DeviceDesc dev(uint32_t pci_id, const char* name) {
    DeviceDesc d;
    d.index = 0;
    d.vendor_id = pci_id;
    d.vendor = vendor_of_id(pci_id);
    d.name = name;
    return d;
}

// the report of a name; one the fixture does not know is not compiled in (a builder that asks for it fails its test, it does not end the program)
static ProbeReport known(const std::map<std::string, ProbeReport>& reports, const std::string& name) {
    const auto it = reports.find(name);
    if (it != reports.end()) return it->second;
    ProbeReport r;
    r.name = name;
    r.state = ProbeState::NotCompiled;
    return r;
}

// A stub world: per name, what listing says and what the full probe says.
struct World {
    std::map<std::string, ProbeReport> list, full;
    std::vector<std::string> listed, probed;
    ProbeFn fn() {
        return [this](const std::string& name, int, ProbeLevel level) {
            if (level == ProbeLevel::Enumerate) {
                listed.push_back(name);
                return known(list, name);
            }
            probed.push_back(name);
            return known(full, name);
        };
    }
};

static ProbeReport rep(const char* name, ProbeState s, std::vector<DeviceDesc> d, const char* why = "") {
    ProbeReport r;
    r.name = name;
    r.state = s;
    r.devices = std::move(d);
    r.reason = why;
    return r;
}

static std::unique_ptr<Backend> none() { return nullptr; }
static const std::vector<BackendEntry> kBoth = {{"cuda", none}, {"vulkan", none}};
static const std::vector<BackendEntry> kVulkanFirst = {{"vulkan", none}, {"cuda", none}};

static World nvidia(bool cuda_ok) {
    DeviceDesc nv = dev(kVendorIdNvidia, "NVIDIA GB10");
    nv.uuid = "0123456789abcdef0123456789abcdef";   // a card both APIs list carries the identity they pair it by
    nv.bus_id = "0000:01:00.0";
    World w;
    w.list["cuda"] = rep("cuda", ProbeState::NotProbed, {nv});
    w.list["vulkan"] = rep("vulkan", ProbeState::NotProbed, {nv});
    w.full["cuda"] = cuda_ok ? rep("cuda", ProbeState::Available, {nv}) : rep("cuda", ProbeState::Unavailable, {nv}, "launch: no kernel image");
    w.full["vulkan"] = rep("vulkan", ProbeState::Available, {nv});
    return w;
}

// a forced backend with a device number that no list has: refused in words, below 0 as above the last
static void a_device_number_no_list_has() {
    World w = nvidia(true);
    const std::vector<ProbeReport> reports = {w.full["cuda"], w.full["vulkan"]};
    for (const int number : {-1, 7}) {
        BackendRequest request;
        request.want = "cuda";
        request.device = number;
        const BackendChoice c = choose_backend(request, reports, default_policy());
        CHECK(c.name.empty() && c.error.find("device " + std::to_string(number) + " not found") != std::string::npos);
    }
}

int main() {
    {   // cuda works: it alone is probed; vulkan is listed and never probed
        World w = nvidia(true);
        const BackendChoice c = BackendBuilder().choose(kBoth, w.fn());
        CHECK(c.name == "cuda");
        CHECK_CALLS(w.probed, "cuda");
        CHECK_CALLS(w.listed, "cuda", "vulkan");
    }
    a_device_number_no_list_has();
    {   // the policy order, not the registration order, decides who is probed first
        World w = nvidia(true);
        const BackendChoice c = BackendBuilder().choose(kVulkanFirst, w.fn());
        CHECK(c.name == "cuda");
        CHECK_CALLS(w.probed, "cuda");
    }
    {   // cuda fails: vulkan is probed next
        World w = nvidia(false);
        const BackendChoice c = BackendBuilder().choose(kBoth, w.fn());
        CHECK(c.name == "vulkan");
        CHECK_CALLS(w.probed, "cuda", "vulkan");
        bool said = false;
        for (const std::string& l : c.log) said = said || l.find("launch: no kernel image") != std::string::npos;
        CHECK(said);
    }
    {   // listing fails for cuda: it is not probed fully, vulkan is
        World w = nvidia(true);
        w.list["cuda"] = rep("cuda", ProbeState::Unavailable, {}, "cudaGetDeviceCount: no device");
        const BackendChoice c = BackendBuilder().choose(kBoth, w.fn());
        CHECK(c.name == "vulkan");
        CHECK_CALLS(w.probed, "vulkan");
    }
    {   // probe_all: every registered name, in registration order
        World w = nvidia(true);
        const BackendChoice c = BackendBuilder().probe_all(true).choose(kVulkanFirst, w.fn());
        CHECK(c.name == "cuda");
        CHECK_CALLS(w.probed, "vulkan", "cuda");
        CHECK(c.reports.size() == 2);
    }
    {   // forced: that one only, and no listing of the others
        World w = nvidia(true);
        const BackendChoice c = BackendBuilder().want("vulkan").choose(kBoth, w.fn());
        CHECK(c.name == "vulkan");
        CHECK_CALLS(w.probed, "vulkan");
        CHECK_CALLS(w.listed);
    }
    {   // forced and failing: a refusal, never a fallback
        World w = nvidia(false);
        const BackendChoice c = BackendBuilder().want("cuda").choose(kBoth, w.fn());
        CHECK(c.name.empty());
        CHECK_CALLS(w.probed, "cuda");
        CHECK(c.error.find("launch: no kernel image") != std::string::npos);
    }
    {   // forced and not in the registry: nothing is probed
        World w = nvidia(true);
        const BackendChoice c = BackendBuilder().want("metal").choose(kBoth, w.fn());
        CHECK(c.name.empty());
        CHECK_CALLS(w.probed);
        CHECK(c.error.find("backend metal: not compiled in") != std::string::npos);
    }
    {   // a build with no backend: the refusal says so
        World w;
        const BackendChoice c = BackendBuilder().choose({}, w.fn());
        CHECK(c.name.empty());
        CHECK(!c.error.empty());
    }
    {   // build() opens the chosen device through the registry entry
        struct FakeBackend : Backend {
            const char* name() const override { return "cuda"; }
            Outcome enumerate(std::vector<DeviceDesc>&) override { return {}; }
            Outcome open(int index, std::unique_ptr<Device>& out) override {
                DeviceDesc desc;
                desc.index = index;
                desc.name = "fake";
                out = std::make_unique<fake::FakeDevice>(desc, fake::Faults{});
                return {};
            }
        };
        const std::vector<BackendEntry> entries = {{"cuda", [] { return std::unique_ptr<Backend>(std::make_unique<FakeBackend>()); }}};
        World w = nvidia(true);
        std::unique_ptr<Backend> b;
        std::unique_ptr<Device> d;
        BackendChoice c;
        const Outcome o = BackendBuilder().build(entries, w.fn(), b, d, c);
        CHECK(o.ok);
        CHECK(b && d && d->desc().name == "fake");
        World bad = nvidia(false);
        std::unique_ptr<Backend> b2;
        std::unique_ptr<Device> d2;
        BackendChoice c2;
        const Outcome o2 = BackendBuilder().want("cuda").build(entries, bad.fn(), b2, d2, c2);
        CHECK(!o2.ok && !d2 && o2.why.find("launch: no kernel image") != std::string::npos);
    }
    if (g_fail == 0) std::printf("builder_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
