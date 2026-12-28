// tests/backend/dense_shared.hpp - what the dense Vulkan tests share: a raw byte buffer on the device, as the weights a form reads, and the int8 head's arithmetic on the host.
#pragma once

#include "vulkan_test.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>
#include <vector>

namespace vkt {

/// A raw byte buffer on the device: the span holds the bytes as they are, of the dtype the form reads them as.
inline Span upload_raw(Device& d, const std::vector<uint8_t>& v, Dtype t, uint64_t count) {
    Buffer b;
    CHECK(d.alloc((v.size() + 3) / 4 * 4, false, b).ok && d.upload(b, 0, v.data(), v.size(), d.queue()).ok);
    Span s;
    s.buf = b;
    s.count = count;
    s.dtype = t;
    return s;
}

/// The int8 head's arithmetic on the host: one scale a column, rint to nearest even, an exact int32 sum, then (float) acc * s * row scale. The variants are the falsifiers: the tie away from zero, the scale
/// one ulp up, the scales multiplied first, the codes read as unsigned (the kernel's fault of leaving the signed operands out), and the row's scale before the token's.
struct HeadVariant { bool away = false; bool scale_ulp = false; bool other_order = false; bool unsigned_codes = false; bool row_scale_first = false; };

inline std::vector<float> head_reference(const std::vector<int8_t>& codes, const std::vector<float>& sw, const std::vector<float>& x, int rows, int n_in, int ncols, HeadVariant v = {}) {
    std::vector<float> y((size_t) ncols * rows);
    for (int t = 0; t < ncols; ++t) {
        const float* xr = &x[(size_t) t * n_in];
        float amax = 0.0f;
        for (int k = 0; k < n_in; ++k) amax = std::fmax(amax, std::fabs(xr[k]));
        const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
        const float s_used = v.scale_ulp ? std::nextafter(s, std::numeric_limits<float>::infinity()) : s;
        std::vector<int> q(n_in);
        for (int k = 0; k < n_in; ++k) {
            const float tq = xr[k] * inv;
            q[k] = std::max(-127, std::min(127, (int) (v.away ? std::round(tq) : std::nearbyint(tq))));
        }
        for (int r = 0; r < rows; ++r) {
            int32_t acc = 0;
            for (int k = 0; k < n_in; ++k) {
                const int32_t c = v.unsigned_codes ? (int32_t) (uint8_t) codes[(size_t) r * n_in + k] : (int32_t) codes[(size_t) r * n_in + k];
                const int32_t qk = v.unsigned_codes ? (int32_t) (uint8_t) (int8_t) q[k] : (int32_t) q[k];
                acc += qk * c;
            }
            const float a = (float) acc;
            y[(size_t) t * rows + r] = v.other_order ? a * (s_used * sw[r]) : v.row_scale_first ? (a * sw[r]) * s_used : (a * s_used) * sw[r];
        }
    }
    return y;
}

inline bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

/// A product's sizes: `rows` x K codes against `tokens` activation rows.
struct ProductSize { int rows = 0, K = 0, tokens = 0; };

/// One product with the kernels of `choices`, `call(x, y)`, over uploaded activations: its results, and whether something was written past the last of them.
template <typename Call>
std::vector<float> guarded_run(VulkanDevice& dev, const KernelChoices& choices, const ProductSize& size, const std::vector<float>& x, bool* tail_intact, Call call) {
    std::string said;
    CHECK_MSG(dev.select_kernels(choices, &said).ok, "select_kernels: %s", said.c_str());
    const size_t n = (size_t) size.rows * size.tokens;
    constexpr size_t kGuard = 4096;
    constexpr float kMark = -7.0f;
    Span sx = upload_floats(dev, x), sy = upload_floats(dev, std::vector<float>(n + kGuard, kMark));
    const Outcome o = call(sx, sy);
    CHECK_MSG(o.ok, "rows=%d K=%d T=%d: %s", size.rows, size.K, size.tokens, o.why.c_str());
    std::vector<float> got = o.ok ? download_floats(dev, sy) : std::vector<float>();
    if (tail_intact != nullptr) *tail_intact = got.size() > n && std::all_of(got.begin() + (long) n, got.end(), [](float v) { return v == kMark; });
    got.resize(n);
    dev.free(sx.buf);
    dev.free(sy.buf);
    return got;
}

/// A device that has every feature of the matrix kernels and lists no shape: `choices` is taken, the kernel `module` of the plan is not there, and the report has both words.
inline void check_no_shape(const KernelChoices& choices, ShaderId VulkanDevice::KernelPlan::* module, const char* what, const char* reason) {
    constexpr uint32_t kSubgroupWidth = 32;   // the pretended device's subgroup width
    MatrixSupport none;
    none.extension = none.feature = none.float16 = none.int8 = none.storage8 = none.memory_model = none.maintenance4 = true;
    none.subgroup_min = none.subgroup_max = kSubgroupWidth;
    Env e;
    e.backend->set_matrix_support_for_test(none);
    open_or_skip(e);
    std::string said;
    CHECK_MSG(e.dev->select_kernels(choices, &said).ok, "the refusal: the request was refused: %s", said.c_str());
    CHECK_MSG(e.dev->kernel_plan().*module == ShaderId::Count, "the refusal: the plan has the matrix kernel");
    CHECK_MSG(said.find(what) != std::string::npos && said.find(reason) != std::string::npos, "the refusal: the report does not say why: %s", said.c_str());
    std::printf("REFUSAL no matrix shape: %s\n", said.c_str());
}

}  // namespace vkt
