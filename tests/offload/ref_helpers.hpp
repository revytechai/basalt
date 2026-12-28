// tests/offload/ref_helpers.hpp - the small decoders and uploads that hc_ple_vulkan_test and layer_moe_vulkan_test each carried a copy of: bf16 bits and values, the E4M3 decode
// by ldexp (independent of the shaders' bit arithmetic), a byte upload and a bf16 span. Both tests compare the device against these, never the device against itself.
#pragma once

#include "vulkan_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace reftest {

inline uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);   // round to nearest even
    return (uint16_t) (u >> 16);
}
inline float bf16_value(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// E4M3 as the shaders decode it (the NaN code reads as 0), by ldexp: independent of the shader's bit arithmetic
inline double e4m3_ref(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return 0.0;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (c & 0x80) ? -v : v;
}

// the per-group RMS norm of a stack of `groups` rows of n values with the gamma row of the same shape: x * rsqrt(mean(x^2) + 1e-6) * gamma, in double
inline std::vector<double> grouped_rms(const std::vector<double>& x, const std::vector<float>& gamma, int groups, int n) {
    std::vector<double> out((size_t) groups * n);
    for (int g = 0; g < groups; ++g) {
        double ss = 0;
        for (int d = 0; d < n; ++d) ss += x[(size_t) g * n + d] * x[(size_t) g * n + d];
        const double rs = 1.0 / std::sqrt(ss / n + 1e-6);
        for (int d = 0; d < n; ++d) out[(size_t) g * n + d] = x[(size_t) g * n + d] * rs * gamma[(size_t) g * n + d];
    }
    return out;
}

// the dot product of group g's n values of a and b, over sqrt(n): the pre-activation of the n-gram block's per-stream gate
inline double scaled_dot(const std::vector<double>& a, const std::vector<double>& b, int g, int n) {
    double s = 0;
    for (int d = 0; d < n; ++d) s += a[(size_t) g * n + d] * b[(size_t) g * n + d];
    return s / std::sqrt((double) n);
}

// sign(s) * sqrt(max(|s|, 1e-6)): the signed square root the gate's sigmoid takes
inline double signed_sqrt(double s) {
    const double mag = std::sqrt(std::max(std::fabs(s), 1e-6)), sign = (s > 0) - (s < 0);
    return sign * mag;
}

inline basalt::backend::Span upload_bytes(basalt::backend::Device& d, const std::vector<uint8_t>& v, basalt::backend::Dtype type = basalt::backend::Dtype::U8, uint64_t count = 0) {
    basalt::backend::Buffer b;
    basalt::backend::Outcome o = d.alloc((v.size() + 3) / 4 * 4, false, b);
    if (o.ok) o = d.upload(b, 0, v.data(), v.size(), d.queue());
    if (!o.ok) { std::printf("FAIL: upload_bytes: %s\n", o.why.c_str()); ++vkt::g_fail; }
    basalt::backend::Span s;
    s.buf = b;
    s.count = count ? count : v.size();
    s.dtype = type;
    return s;
}
inline basalt::backend::Span bf16_span(basalt::backend::Device& d, const std::vector<uint16_t>& v) {
    std::vector<uint8_t> raw(v.size() * 2);
    std::memcpy(raw.data(), v.data(), raw.size());
    return upload_bytes(d, raw, basalt::backend::Dtype::BF16, v.size());
}

}  // namespace reftest
