// src/backend/rope_table.cpp - the rotary angle table, in double, from the engine's scaling contract.
#include "basalt/backend/rope_table.hpp"

#include <cmath>

namespace basalt::backend {

std::vector<float> build_rope_table(const kernels::RopeScaling& scaling, int n_rot, int n_positions) {
    if (n_rot <= 0 || (n_rot & 1) != 0 || n_positions <= 0) return {};
    const int pairs = n_rot / 2;
    const kernels::RopeKernelArgs a = scaling.kernel_args(n_rot);   // the identity constants for `none`
    const double freq_scale = a.freq_scale, ext_factor = a.ext_factor;
    // the magnitude correction is one constant for the run: attn_factor, times the log term when correcting (ggml's rope_yarn)
    double mscale = a.attn_factor;
    if (ext_factor != 0.0) mscale *= 1.0 + 0.1 * std::log(1.0 / freq_scale);
    std::vector<float> table((size_t) n_positions * n_rot);
    for (int pos = 0; pos < n_positions; ++pos)
        for (int i = 0; i < pairs; ++i) {
            const double inv_freq = std::pow(scaling.freq_base, -2.0 * (double) i / (double) n_rot);
            const double theta_extrap = (double) pos * inv_freq;
            double theta = freq_scale * theta_extrap;
            if (ext_factor != 0.0) {
                const double ramp_mix = (double) kernels::rope_yarn_ramp(a.corr_low, a.corr_high, i) * ext_factor;
                theta = theta * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
            }
            table[(size_t) pos * n_rot + i] = (float) (std::cos(theta) * mscale);
            table[(size_t) pos * n_rot + pairs + i] = (float) (std::sin(theta) * mscale);
        }
    return table;
}

std::vector<float> build_mrope_rows(const kernels::RopeScaling& scaling, int n_rot, const int32_t* thw, int n_rows) {
    if (n_rot <= 0 || (n_rot & 1) != 0 || n_rows <= 0 || thw == nullptr) return {};
    int32_t top = 0;
    for (int i = 0; i < 3 * n_rows; ++i) {
        if (thw[i] < 0) return {};
        top = thw[i] > top ? thw[i] : top;
    }
    // the angle of pair i at position p is the position table's: the frequency, the ramp and the magnitude correction belong to the pair index
    const std::vector<float> table = build_rope_table(scaling, n_rot, (int) top + 1);
    const int pairs = n_rot / 2;
    std::vector<float> rows((size_t) n_rows * n_rot);
    for (int r = 0; r < n_rows; ++r)
        for (int i = 0; i < pairs; ++i) {
            const size_t from = (size_t) thw[(size_t) r * 3 + (size_t) (i % 3)] * n_rot;
            rows[(size_t) r * n_rot + i] = table[from + i];
            rows[(size_t) r * n_rot + pairs + i] = table[from + pairs + i];
        }
    return rows;
}

}  // namespace basalt::backend
