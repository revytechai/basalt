// tests/offload/nvfp4_blobs.hpp - synthetic NVFP4 expert blobs for the tests: the exact block layout (a UE4M3 scale of each 16 values and the E2M1 codes, 36 bytes per 64
// values) and the tail of three f32 scales, random codes and scales in ranges that keep a layer's outputs near one and finite.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace nvfp4 {

inline void fill_region(std::mt19937& rng, uint8_t* p, size_t rows, size_t row_bytes) {
    constexpr size_t block = 36;
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < row_bytes / block; ++b) {
            uint8_t* q = p + r * row_bytes + b * block;
            for (size_t i = 0; i < block; ++i) q[i] = (uint8_t) rng();
            for (int s = 0; s < 4; ++s) {   // four UE4M3 scales: exponents 3..6, a mantissa
                const uint32_t v = rng();
                q[s] = (uint8_t) (((3 + v % 4) << 3) | ((v >> 8) % 8));
            }
        }
}

inline std::vector<uint8_t> make_blob(const basalt::kernels::cpu::NativeFmt& f, uint32_t seed) {
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(seed);
    fill_region(rng, blob.data(), (size_t) f.n_ff, f.gu_row);
    fill_region(rng, blob.data() + f.up_off, (size_t) f.n_ff, f.up_row);
    fill_region(rng, blob.data() + f.down_off, (size_t) f.n_embd, f.d_row);
    const float tail[4] = {0.5f * (1.0f + 0.1f * (seed % 5)), 0.4f, 1.0f, 0.0f};   // {gate, up, down, 0}
    std::memcpy(blob.data() + f.bytes - f.tail, tail, sizeof tail);
    return blob;
}

}  // namespace nvfp4
