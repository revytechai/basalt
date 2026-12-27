// tests/backend/vulkan_test_util.hpp - the byte and float helpers the op parity tests each wrote for themselves: a byte upload and download, a scratch buffer
// filled with a marker value, a bit-for-bit comparison and the worst relative error against a reference in double. Kept apart from vulkan_test.hpp: a test
// that still has its own function of one of these names would find two of it if every test saw them.
#pragma once

#include "vulkan_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace vkt {

/// `v` on the device, padded to a multiple of 4 bytes; the span is `count` elements of `type` (by default the bytes themselves)
inline Span upload_bytes(Device& d, const std::vector<uint8_t>& v, Dtype type = Dtype::U8, uint64_t count = UINT64_MAX) {
    Buffer b;
    Outcome o = d.alloc((v.size() + 3) / 4 * 4, false, b);
    if (o.ok) o = d.upload(b, 0, v.data(), v.size(), d.queue());
    if (!o.ok) { std::printf("FAIL: upload_bytes: %s\n", o.why.c_str()); ++g_fail; }
    Span s;
    s.buf = b;
    s.count = count == UINT64_MAX ? v.size() : count;
    s.dtype = type;
    return s;
}

/// the first `bytes` bytes of the span's buffer, after the device is idle
inline std::vector<uint8_t> download_bytes(Device& d, const Span& s, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    Outcome o = d.sync();
    if (o.ok) o = d.download(s.buf, 0, v.data(), bytes, d.queue());
    if (!o.ok) { std::printf("FAIL: download_bytes: %s\n", o.why.c_str()); ++g_fail; }
    return v;
}

/// n floats of `fill`, a value no op writes, so an element an op did not write shows
inline Span scratch_floats(Device& d, size_t n, float fill = -7.0f) { return upload_floats(d, std::vector<float>(n, fill)); }

inline bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

/// the inputs of add_rms_norm over `rows` rows of n values (the seeds follow n), on the host and on the device, with a zeroed sum and out
struct AddNormInputs {
    std::vector<float> x, y, w;
    Span sx, sy, sw, sum, out;
    AddNormInputs(Device& dev, int rows, int n)
        : x(random_floats((size_t) rows * n, -2.0f, 2.0f, 71 + n)), y(random_floats((size_t) rows * n, -2.0f, 2.0f, 72 + n)), w(random_floats(n, 0.5f, 1.5f, 73)) {
        bool ok = true;
        sx = upload_floats(dev, x, &ok);
        sy = upload_floats(dev, y, &ok);
        sw = upload_floats(dev, w, &ok);
        sum = upload_floats(dev, std::vector<float>((size_t) rows * n, 0.0f), &ok);
        out = upload_floats(dev, std::vector<float>((size_t) rows * n, 0.0f), &ok);
    }
    /// the op over the inputs, a failure reported; false when it failed
    bool run(VulkanDevice& dev, int rows, int n, float eps) {
        const Outcome o = dev.ops().add_rms_norm(dev, dev.queue(), {.x = sx, .y = sy, .w = sw, .rows = rows, .n = n, .eps = eps, .sum = sum, .out = out});
        CHECK_MSG(o.ok, "add_rms_norm n=%d: %s", n, o.why.c_str());
        return o.ok;
    }
};

/// the worst relative difference of row r of the op's output `go` from (x + y) * inv * w, in double
inline double add_rms_norm_row_rel(const std::vector<float>& x, const std::vector<float>& y, const std::vector<float>& w, const std::vector<float>& go, int r, int n, double inv) {
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        const double want = ((double) x[(size_t) r * n + i] + y[(size_t) r * n + i]) * inv * w[i];
        worst = std::max(worst, std::fabs(go[(size_t) r * n + i] - want) / std::max(std::fabs(want), 1e-30));
    }
    return worst;
}

/// a dispatch of `shader` over `count` bindings of one small buffer and a zeroed push block of `push_words` words, for a device whose limits must refuse it: its outcome
inline Outcome dispatch_over_limit(VulkanDevice& dev, ShaderId shader, uint32_t count, size_t push_words) {
    Span any = upload_floats(dev, std::vector<float>(64, 0.0f));
    Binding one;
    if (!dev.binding_of(any.buf, one).ok) { std::printf("FAIL: binding_of\n"); ++g_fail; }
    std::vector<Binding> b(count, one);
    const std::vector<uint32_t> push(push_words, 0u);
    const Outcome o = dev.dispatch(static_cast<VulkanQueue&>(dev.queue()), shader, b.data(), count, push.data(), push.size() * sizeof(uint32_t), 1, 1);
    Buffer buf = any.buf;
    dev.free(buf);
    return o;
}

/// names the device and the reduction mode the test runs in ("subgroup", "shared" or "module") and sets it
inline void announce_and_set_reduce_mode(VulkanDevice& dev, const std::string& mode) {
    const Capabilities& c = dev.desc().caps;
    std::printf("device: %s, subgroup size %u, mode %s\n", dev.desc().name.c_str(), c.subgroup_size, mode.c_str());
    dev.set_reduce_mode(mode == "shared" ? ReduceMode::Shared : mode == "module" ? ReduceMode::SharedModule : ReduceMode::Subgroup);
}

/// opens the device of `e` (the test skips where there is none) and names it: these are correctness runs, a CI stand-in when the device is lavapipe
inline VulkanDevice& open_and_announce(Env& e) {
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s, subgroup size %u (a CI stand-in when it is lavapipe: these are correctness runs, not performance)\n", dev.desc().name.c_str(),
                dev.desc().caps.subgroup_size);
    return dev;
}

/// the largest absolute difference of `got` from `ref` over the largest reference magnitude; 1e30 for a non-finite value
template <typename G>
double worst_rel(const std::vector<G>& got, const std::vector<double>& ref) {
    double mx = 0, worst = 0;
    for (double r : ref) mx = std::max(mx, std::fabs(r));
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite((double) got[i])) return 1e30;
        worst = std::max(worst, std::fabs((double) got[i] - ref[i]));
    }
    return worst / std::max(mx, 1e-30);
}

/// an op that must refuse did, and its reason names `word`
inline void expect_refusal(const Outcome& o, const char* word) { CHECK(!o.ok && has(o.why, word)); }

/// `count` of the cells 0..cells-1, ascending and with gaps, chosen by the seed
inline std::vector<int32_t> ascending_selection(int count, uint32_t seed, int cells) {
    std::vector<int32_t> all((size_t) cells);
    std::iota(all.begin(), all.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(all.begin(), all.end(), rng);
    all.resize((size_t) count);
    std::sort(all.begin(), all.end());
    return all;
}

/// the relative error of the device's floats against the reference's: the largest difference over the largest reference value; INFINITY for a non-finite float
inline double rel_err(const std::vector<float>& got, const std::vector<double>& ref) {
    double scale = 1e-30, worst = 0;
    for (double r : ref) scale = std::max(scale, std::fabs(r));
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        worst = std::max(worst, std::fabs((double) got[i] - ref[i]) / scale);
    }
    return worst;
}

/// 1 / sqrt(mean(x^2) + eps) over the n values at x, in double: the factor an RMS norm multiplies a row by
inline double rms_inverse(const double* x, int n, double eps) {
    double ss = 0;
    for (int e = 0; e < n; ++e) ss += x[e] * x[e];
    return 1.0 / std::sqrt(ss / n + eps);
}

}  // namespace vkt
