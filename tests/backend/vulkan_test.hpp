// tests/backend/vulkan_test.hpp - what the Vulkan tests share: the check macros, the skip rule and a device to work on.
//
// A test that finds no Vulkan device exits 77 with the probe's reason (ctest reads 77 as a skip), so a machine with no
// driver reports a skip with its words and never a pass.
#pragma once

#include "vk_backend.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace vkt {

using namespace basalt::backend;
using namespace basalt::backend::vulkan_detail;

inline constexpr int kSkipExit = 77;   ///< the exit status ctest reads as "skipped"
/// Set by ctest when a lavapipe driver was found at configure time: a device that then does not enumerate or open is a
/// failure, so a broken loader can never pass as a skip.
inline constexpr const char* kExpectDeviceVar = "BASALT_TEST_EXPECT_VULKAN_DEVICE";

inline int g_fail = 0;                       ///< the checks that failed
inline void (*g_exit_hook)(int) = nullptr;   ///< TEST HOOK (vulkan_open_late_test): takes a test's exit (it throws) in place of the end of the process
/// Every exit in the middle of a test. A skip after a check that failed is a failure: ctest reads 77 as a skip whatever the output says.
[[noreturn]] inline void leave(int code) {
    if (code == kSkipExit && g_fail > 0) {
        std::printf("not a skip: %d check(s) failed before it\n", g_fail);
        code = 1;
    }
    if (g_exit_hook != nullptr) g_exit_hook(code);
    std::exit(code);
}

/// A test of the integer-dot path on a build or a device that has none is a skip that says why, never a pass: the reason is the
/// caps' own words when the build made no shader, else the device's.
[[noreturn]] inline void skip_without_int_dot(VulkanDevice& dev) {
    const std::string why = dev.has_int8_dot_hardware() ? "int-dot unavailable (" + dev.desc().caps.int8_dot_note + ")"
                                                          : std::string("int-dot unavailable (the device has no VK_KHR_shader_integer_dot_product)");
    std::printf("SKIP (integer-dot path): %s\n", why.c_str());
    leave(kSkipExit);
}

/// What this process has done with the device so far: the opens that worked, the opens tried, and a TEST HOOK (vulkan_open_late_test): the Nth open tried is made to fail.
inline int g_opens = 0, g_open_attempts = 0, g_fail_nth_open = 0;
inline int g_spoof_device_at = 0;   ///< TEST HOOK: the Nth open tried reports a device with another name (what a loader does when the first driver fails to initialise: device 0 is the next one)
inline std::string g_first_device;  ///< the name and uuid of the first device this process opened: every later open must be that device

/// No device: a skip with the driver's words, or a failure when the build knows a driver is there.
[[noreturn]] inline void no_device(const char* what, const std::string& why) {
    if (g_opens > 0) {   // a device that opened earlier in this process and does not open now is a failure with its reason, never a skip (whether or not a driver was found at configure time)
        std::printf("FAIL: %s: %s (this process opened a device %d time(s) before)\n", what, why.c_str(), g_opens);
        leave(1);
    }
    if (std::getenv(kExpectDeviceVar) != nullptr) {
        std::printf("FAIL: %s: %s (a driver was found at configure time)\n", what, why.c_str());
        leave(1);
    }
    const char* note = std::getenv("BASALT_TEST_ICD_NOTE");   // set by ctest when this set of tests has no driver to run on
    std::printf("SKIP: %s: %s%s%s\n", what, why.c_str(), note != nullptr ? " - " : "", note != nullptr ? note : "");
    leave(kSkipExit);
}

#define CHECK(c)                                                                                   \
    do {                                                                                            \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++vkt::g_fail; }       \
    } while (0)
#define CHECK_MSG(c, ...)                                                                           \
    do {                                                                                            \
        if (!(c)) { std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++vkt::g_fail; } \
    } while (0)

inline bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/// The pipeline cache of the tests: a directory of the build tree (ctest's working directory), never the platform's.
inline constexpr const char* kTestCacheDirectory = "vulkan-test-pipeline-cache";

/// A Vulkan backend and the device 0 it opened, or the skip.
struct Env {
    std::unique_ptr<VulkanBackend> backend = std::make_unique<VulkanBackend>();
    Env() {
        backend->set_cache_directory(kTestCacheDirectory);   // never the user's own cache
        // BASALT_TEST_ONE_QUEUE=1: every device of the test is made with one queue only, as on a driver that has no second one (the copies then share the compute queue). Tests only
        const char* one = std::getenv("BASALT_TEST_ONE_QUEUE");
        if (one != nullptr && one[0] != '\0' && one[0] != '0') backend->set_one_queue(true);
    }
    std::unique_ptr<VulkanDevice> dev;
};

/// How long a test's device waits for its own fences and events before it calls the work stuck. The engine's default (10 s, VulkanDevice's kSyncTimeoutNs) is the production bound on a
/// device that is working; a CI host running other builds can take longer than that over a perfectly good run of thousands of tiny submits (expert_group_vulkan_stq_test timed out on
/// hosts with a load average above 25). A test that wants a short bound (the queue and retire tests) sets its own after opening.
inline constexpr uint64_t kTestSyncTimeoutNs = 120'000'000'000ull;
/// On a CPU implementation one shader of the experts can take many minutes to compile, inside the first wait that uses it (an x86 host of 2017: a test of 13 minutes).
inline constexpr uint64_t kTestCpuSyncTimeoutNs = 1'800'000'000'000ull;

inline void open_or_skip(Env& e) {
    ++g_open_attempts;
    std::vector<DeviceDesc> devices;
    Outcome o = e.backend->enumerate(devices);
    if (g_fail_nth_open == g_open_attempts) o = Outcome{false, "injected failure of open " + std::to_string(g_open_attempts) + " (test hook)"};
    if (!o.ok) no_device("no vulkan device", o.why);
    o = e.backend->open_vulkan(0, e.dev);
    if (!o.ok) no_device("vulkan device 0 does not open", o.why);
    ++g_opens;
    std::string who = e.dev->desc().name + " (uuid " + e.dev->desc().uuid + ")";
    if (g_spoof_device_at == g_open_attempts) who = "llvmpipe (test hook)";
    if (g_first_device.empty()) g_first_device = who;
    if (who != g_first_device) {   // the loader leaves out a driver that fails to initialise: device 0 is then the next one (lavapipe on the GB10). A test that goes on there measures something else.
        std::printf("FAIL: device 0 is %s, the first open of this process was %s: another device answered (a driver that failed to initialise is left out by the loader)\n", who.c_str(), g_first_device.c_str());
        leave(1);
    }
    e.dev->set_sync_timeout_ns(e.dev->desc().kind == DeviceKind::Cpu ? kTestCpuSyncTimeoutNs : kTestSyncTimeoutNs);
    // a test compares a form with the plain one, so nothing is on unless it asks for it; set_proven_forms_for_test(nullptr, 0) gives a device its own defaults back
    static const VulkanDevice::ProvenForm kPlain[] = {{"fusion", 0, "the tests start from the plain forms"}};
    e.dev->set_proven_forms_for_test(kPlain, sizeof kPlain / sizeof kPlain[0]);
}

/// A float in [lo, hi) from the generator: u = rng() / 2^32 (below 1), then ONE fused multiply-add, fma(hi - lo, u, lo). This is what libc++'s
/// std::uniform_real_distribution<float> computes under the compiler's default contraction ((b - a) * u + a fused), written out, so that the test
/// data are the same bit for bit with -ffp-contract=off, with a compiler that does not fuse, and with another standard library (the library's own
/// form is two roundings under the flag and one without it: 20% of the values differ in the last bit, and a BF16 or int8 rounding keeps the difference).
inline float uniform_float(std::mt19937& rng, float lo, float hi) {
    float u = (float) rng() / 4294967296.0f;
    if (u >= 1.0f) u = std::nextafter(1.0f, 0.0f);
    return std::fma(hi - lo, u, lo);
}

inline std::vector<float> random_floats(size_t n, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> v(n);
    for (float& x : v) x = uniform_float(rng, lo, hi);
    return v;
}

/// A buffer holding the values, uploaded; the span covers all of it.
inline Span upload_floats(Device& d, const std::vector<float>& v, bool* ok = nullptr) {
    Buffer b;
    Outcome o = d.alloc(v.size() * sizeof(float), false, b);
    if (o.ok) o = d.upload(b, 0, v.data(), v.size() * sizeof(float), d.queue());
    if (ok != nullptr) *ok = o.ok;
    if (!o.ok) std::printf("FAIL: upload_floats: %s\n", o.why.c_str());
    Span s;
    s.buf = b;
    s.count = v.size();
    return s;
}

inline std::vector<float> download_floats(Device& d, const Span& s) {
    std::vector<float> v(s.count);
    Outcome o = d.sync();
    if (o.ok) o = d.download(s.buf, s.offset * sizeof(float), v.data(), s.count * sizeof(float), d.queue());
    if (!o.ok) { std::printf("FAIL: download_floats: %s\n", o.why.c_str()); ++g_fail; }
    return v;
}

/// Whether the device's fma() is one rounding. Vulkan lets a driver compute fma as a multiply then an add (its precision table gives
/// fma the precision of the two operations), and the Mesa lavapipe of a distribution may do just that; the bit contracts of this
/// backend (moe_combine, stq_rows, the model and layer runs against the CPU's std::fma) hold only where the fma is fused. The probe
/// runs moe_combine (the first product rounds, the second fused) on 512 columns made so the fused and the unfused sums differ, and
/// reads which one the device gave. Returns 1 fused, 0 unfused (every column matches the unfused sum), -1 neither or no op.
inline int device_fma_is_fused(VulkanDevice& dev, std::string* seen = nullptr) {
    if (dev.ops().moe_combine == nullptr) { if (seen) *seen = "the device has no moe_combine"; return -1; }
    constexpr int n = 512;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(1.0f, 2.0f);
    std::vector<float> parts(2 * n), w(2);
    for (float& v : parts) v = dist(rng);
    w[0] = 1.0f + 1.0f / 3.0f;
    w[1] = 1.0f + 1.0f / 7.0f;
    std::vector<float> fused(n), unfused(n);
    size_t apart = 0;
    for (int c = 0; c < n; ++c) {
        const float first = parts[c] * w[0];
        fused[c] = std::fma(parts[n + c], w[1], first);
        volatile float prod = parts[n + c] * w[1];
        unfused[c] = first + prod;
        apart += fused[c] != unfused[c];
    }
    if (apart < 16) { if (seen) *seen = "the probe input does not tell fused from unfused"; return -1; }
    bool ok = true;
    Span sp = upload_floats(dev, parts, &ok), sw = upload_floats(dev, w), so = upload_floats(dev, std::vector<float>(n, -7.0f));
    Span none = sw;
    none.count = 0;
    int verdict = -1;
    if (ok && dev.ops().moe_combine(dev, dev.queue(), MoeCombineArgs{.parts = sp, .weights = sw, .shared = none, .out = so, .rows = 1, .k = 2, .n_embd = n}).ok) {
        const std::vector<float> got = download_floats(dev, so);
        size_t is_fused = 0, is_unfused = 0;
        for (int c = 0; c < n; ++c) {
            is_fused += std::memcmp(&got[c], &fused[c], 4) == 0;
            is_unfused += std::memcmp(&got[c], &unfused[c], 4) == 0;
        }
        if (is_fused == (size_t) n) verdict = 1;
        else if (is_unfused == (size_t) n) verdict = 0;
        if (seen) *seen = std::to_string(is_fused) + " of " + std::to_string(n) + " columns match the fused sum, " + std::to_string(is_unfused) + " the unfused";
    } else if (seen) *seen = "the probe did not run";
    for (Span* t : {&sp, &sw, &so}) dev.free(t->buf);
    return verdict;
}

/// A test whose contract is bits that need a fused fma, run on a device whose fma is two roundings, is a skip that says so, never a
/// pass and never a failure of ours: the probe's own count is printed.
inline void skip_without_fused_fma(VulkanDevice& dev) {
    std::string seen;
    if (device_fma_is_fused(dev, &seen) == 0) {
        std::printf("SKIP (fused fma): %s computes fma() as a multiply then an add (%s); this test's contract is bits that need one rounding\n",
                    dev.desc().name.c_str(), seen.c_str());
        leave(kSkipExit);
    }
}

inline int finish(const char* name) {
    if (g_fail == 0) std::printf("%s: ok\n", name);
    return g_fail == 0 ? 0 : 1;
}

}  // namespace vkt

namespace vkt {

// ---- half floats on the host (round to nearest even), for tests that hold f16 weights ----
inline uint16_t to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        uint32_t h = man >> shift;
        const uint32_t rest = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rest > half || (rest == half && (h & 1))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rest = man & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}

inline float from_half(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (man == 0) x = sign;
        else {
            int e = -1;
            uint32_t m = man;
            do { ++e; m <<= 1; } while (!(m & 0x400u));
            x = sign | ((uint32_t) (127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) x = sign | 0x7f800000u | (man << 13);
    else x = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

/// Rounds the values to half precision in place (so a reference multiplies what the device reads) and uploads them as an
/// f16 span. The buffer is rounded up to a whole word, as the shaders read halves in pairs.
inline Span upload_halves(Device& d, std::vector<float>& values, bool* ok = nullptr) {
    std::vector<uint16_t> halves(values.size() + (values.size() & 1), 0);
    for (size_t i = 0; i < values.size(); ++i) { halves[i] = to_half(values[i]); values[i] = from_half(halves[i]); }
    Buffer b;
    Outcome o = d.alloc(halves.size() * 2, false, b);
    if (o.ok) o = d.upload(b, 0, halves.data(), halves.size() * 2, d.queue());
    if (ok != nullptr) *ok = o.ok;
    if (!o.ok) std::printf("FAIL: upload_halves: %s\n", o.why.c_str());
    Span s;
    s.buf = b;
    s.count = values.size();
    s.dtype = Dtype::F16;
    return s;
}

}  // namespace vkt

namespace vkt {

/// An I32 span holding the values (positions, ids, an argmax result).
inline Span upload_ints(Device& d, const std::vector<int32_t>& v, bool* ok = nullptr) {
    Buffer b;
    Outcome o = d.alloc(v.size() * sizeof(int32_t), false, b);
    if (o.ok) o = d.upload(b, 0, v.data(), v.size() * sizeof(int32_t), d.queue());
    if (ok != nullptr) *ok = o.ok;
    if (!o.ok) std::printf("FAIL: upload_ints: %s\n", o.why.c_str());
    Span s;
    s.buf = b;
    s.count = v.size();
    s.dtype = Dtype::I32;
    return s;
}

inline std::vector<int32_t> download_ints(Device& d, const Span& s) {
    std::vector<int32_t> v(s.count);
    Outcome o = d.sync();
    if (o.ok) o = d.download(s.buf, s.offset * sizeof(int32_t), v.data(), s.count * sizeof(int32_t), d.queue());
    if (!o.ok) { std::printf("FAIL: download_ints: %s\n", o.why.c_str()); ++g_fail; }
    return v;
}

/// An op left null is a FAIL named "not implemented", never a skip.
inline bool op_present(Device& dev, bool present, const char* name) {
    if (!present) {
        std::printf("FAIL: %s: not implemented (null in the op table of %s)\n", name, dev.desc().name.c_str());
        ++g_fail;
    }
    return present;
}

}  // namespace vkt
