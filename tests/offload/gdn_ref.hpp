// tests/offload/gdn_ref.hpp - the delta-net's recurrence over the heads, in double: the part of the references (layer_moe_vulkan_test, tiny_model.hpp) that was written twice.
// h is the conv's output with the q and k heads normalised ([q heads | k heads | v heads] of S each), gate and beta are the heads' decay and update rate, z the output gate and
// gamma the norm weights; `state` ([S][HV][S]) is advanced one token. Returns the heads' outputs [HV][S].
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

inline double ref_sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// the sizes the recurrence runs at: S (a head's width), HV value heads, HK key heads, and the norm's epsilon
struct GdnDims {
    int S, HV, HK;
    float eps;
};

inline std::vector<double> gdn_heads_ref(const std::vector<double>& h, const std::vector<double>& gate, const std::vector<double>& beta, const std::vector<double>& z,
                                         const std::vector<float>& gamma, std::vector<double>& state, const GdnDims& dims) {
    const int S = dims.S, HV = dims.HV, HK = dims.HK;
    const float eps = dims.eps;
    std::vector<double> y((size_t) HV * S);
    for (int head = 0; head < HV; ++head) {
        const int qh = head % HK;
        const double* q = &h[(size_t) qh * S];
        const double* k = &h[(size_t) (HK + qh) * S];
        const double* v = &h[(size_t) (2 * HK) * S + (size_t) head * S];
        const double g = std::exp(gate[(size_t) head]), bt = beta[(size_t) head];
        std::vector<double> o((size_t) S, 0.0);
        for (int j = 0; j < S; ++j) {
            double kv = 0;
            for (int i = 0; i < S; ++i) kv += state[((size_t) i * HV + head) * S + j] * k[i];
            const double delta = (v[j] - g * kv) * bt;   // the decay BEFORE the rank-1 update
            double acc = 0;
            for (int i = 0; i < S; ++i) {
                double& cell = state[((size_t) i * HV + head) * S + j];
                cell = g * cell + k[i] * delta;
                acc += cell * q[i];
            }
            o[(size_t) j] = acc / std::sqrt((double) S);
        }
        double ss = 0;
        for (double x : o) ss += x * x;
        const double scale = 1.0 / std::sqrt(ss / S + (double) eps);
        for (int j = 0; j < S; ++j) y[(size_t) head * S + j] = o[(size_t) j] * scale * (double) gamma[(size_t) j] * ref_sigmoid(z[(size_t) head * S + j]);
    }
    return y;
}
