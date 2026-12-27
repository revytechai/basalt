// tests/offload/stq_blobs.hpp - synthetic STQ-Trellis (PAIR1) expert blobs for the tests, at a rate per expert: [gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d], each
// matrix a pair-major trellis of random bytes (any bytes are a valid trellis), the six vectors fp16 (the input signs and scales small, the output ones near one, so a
// layer's rows stay finite and of a size the layer can show). The type of a rate n is 192 + (n - 24) / 2, as the engine's reader names it.
#pragma once

#include "basalt/backend/stq_types.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "vulkan_test.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace stqblob {

inline int type_of(int rate) { return basalt::backend::stq_rate_type(rate); }

/// The rates the tests spread over a layer's experts: low, middle and high ends of 24 .. 64, so the blob sizes differ by more than one slot class.
inline const std::vector<int>& rates() {
    static const std::vector<int> r = {28, 40, 56, 32, 48, 64, 24, 36};
    return r;
}

/// The bytes of a blob of `type` at the widths.
inline uint64_t blob_bytes(int type, int n_embd, int n_ff) {
    namespace cpu = basalt::kernels::cpu;
    return 2 * cpu::stq_pair_matrix_bytes(type, n_embd, n_ff) + cpu::stq_pair_matrix_bytes(type, n_ff, n_embd) + cpu::stq_pair_vec_bytes(n_embd, n_ff);
}

inline std::vector<uint8_t> make_blob(int type, int n_embd, int n_ff, uint32_t seed, float in_scale = 0.1f) {
    namespace cpu = basalt::kernels::cpu;
    std::vector<uint8_t> b((size_t) blob_bytes(type, n_embd, n_ff));
    std::mt19937 rng(seed);
    const size_t mats = (size_t) (2 * cpu::stq_pair_matrix_bytes(type, n_embd, n_ff) + cpu::stq_pair_matrix_bytes(type, n_ff, n_embd));
    for (size_t i = 0; i < mats; ++i) b[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> su(0.4f * in_scale, 2.0f * in_scale), sv(0.6f, 1.6f);
    uint8_t* v = b.data() + mats;
    const int n[6] = {n_embd, n_ff, n_embd, n_ff, n_ff, n_embd};   // suh_g svh_g suh_u svh_u suh_d svh_d
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < n[m]; ++i, v += 2) {
            const uint16_t h = vkt::to_half(((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
            v[0] = (uint8_t) (h & 0xFF);
            v[1] = (uint8_t) (h >> 8);
        }
    return b;
}

/// The type of expert `e` of layer `l`: the rates in turn, shifted by the layer, so the layers differ as well as the experts.
inline int type_at(int l, int e) { return type_of(rates()[(size_t) (e + l) % rates().size()]); }

}  // namespace stqblob
