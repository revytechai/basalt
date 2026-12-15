// src/models/ergo/q2_fixtures.hpp - Amazon Ergo (2823): test fixtures for the 2-bit warm tier, shared by the CPU
// test (q2_test.cpp) and the GPU test (kernels/ops_gpu_test.cu) so the two cannot drift apart.
#pragma once

#include "models/ergo/q2.hpp"
#include "models/ergo/ref_ops.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace basalt::models::ergo::fixtures {

/// blocks MXFP4 blocks whose every value is already a Q2 level: E2M1 +-0.5 and +-1.5 only, value 0 of each block
/// +1.5 (so each block's largest is 1.5 and its Q2 step is its scale), scales 120..127.  Converts losslessly.
inline std::vector<uint8_t> lossless_mx_expert(size_t blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    const uint8_t nib[4] = {0x1, 0x3, 0x9, 0xB};   // E2M1 0.5, 1.5, -0.5, -1.5
    std::vector<uint8_t> mx(blocks * (size_t) ref::kBlockBytes);
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* blk = mx.data() + b * (size_t) ref::kBlockBytes;
        blk[0] = (uint8_t) (120 + rng() % 8u);
        blk[1] = (uint8_t) (0x3 | (nib[rng() % 4u] << 4));
        for (int j = 2; j < ref::kBlockBytes; ++j) blk[j] = (uint8_t) (nib[rng() % 4u] | (nib[rng() % 4u] << 4));
    }
    return mx;
}

/// The fixture's own invariant: mxfp4_to_q2 then q2_dequant_row gives mxfp4_dequant_row's floats exactly for every
/// block.  Both tests check it, so a fixture that stops being lossless fails in both binaries.
inline bool lossless_round_trips(const std::vector<uint8_t>& mx) {
    const size_t blocks = mx.size() / (size_t) ref::kBlockBytes;
    std::vector<uint8_t> q2(blocks * (size_t) kQ2BlockBytes);
    if (!mxfp4_to_q2(mx.data(), blocks, q2.data())) return false;
    std::vector<float> a((size_t) ref::kBlock), b((size_t) ref::kBlock);
    for (size_t i = 0; i < blocks; ++i) {
        ref::mxfp4_dequant_row(mx.data() + i * (size_t) ref::kBlockBytes, ref::kBlock, a.data());
        q2_dequant_row(q2.data() + i * (size_t) kQ2BlockBytes, ref::kBlock, b.data());
        if (a != b) return false;
    }
    return true;
}

}  // namespace basalt::models::ergo::fixtures
