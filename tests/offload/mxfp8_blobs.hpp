// tests/offload/mxfp8_blobs.hpp - synthetic MXFP8 expert blobs for the tests: the exact block layout, random codes, scales around 2^-8 so a
// layer's outputs stay near one, and no NaN codes so a forward stays finite.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace mxfp8 {

inline std::vector<uint8_t> make_blob(const basalt::kernels::cpu::NativeFmt& f, uint32_t seed) {
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(seed);
    const auto region = [&](uint8_t* p, size_t rows, size_t row_bytes) {
        for (size_t r = 0; r < rows; ++r)
            for (size_t b = 0; b < row_bytes / 132; ++b) {
                uint8_t* q = p + r * row_bytes + b * 132;
                for (int s = 0; s < 4; ++s) q[s] = (uint8_t) (119 + rng() % 2);   // UE8M0 scales 2^-8, 2^-7
                for (int i = 4; i < 132; ++i) {
                    q[i] = (uint8_t) rng();
                    if ((q[i] & 0x7f) == 0x7f) q[i] = 0x7e;                       // no NaN codes: the forward must stay finite
                }
            }
    };
    region(blob.data(), (size_t) f.n_ff, f.gu_row);
    region(blob.data() + f.up_off, (size_t) f.n_ff, f.up_row);
    region(blob.data() + f.down_off, (size_t) f.n_embd, f.d_row);
    return blob;
}

}  // namespace mxfp8
