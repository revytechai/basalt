// src/models/ergo/q2.hpp - Amazon Ergo (2823): the 2-bit warm tier of the expert cache.  A block cache block that
// cools out of the MXFP4 tier keeps a 2-bit copy: each 32-value MXFP4 block (17 bytes) becomes a Q2 block of 9
// bytes, one E8M0 scale byte s and 32 two-bit codes, code c meaning (c - 1.5) * 2^(s - 127), so the levels are
// -1.5, -0.5, 0.5 and 1.5 times the block's step.  The conversion works in MXFP4 code space (no float rounding):
// the step is the smallest power of two with every |value| <= 2 * step, so each value lands within half a step of
// its level.  9 / 17 of the MXFP4 bytes: one cache block (16 up rows or 32 down rows, 69,632 bytes) becomes 36,864
// bytes, nine 4 KiB pages, so the warm copies keep the block layout and stay page aligned.  Header-only, no CUDA.
// RETIRED (Track 2823, 2026-12-15): the E8M0 Q2 warm tier lost too much accuracy on real Ergo experts (cosine
// 0.42-0.75). Nothing writes Q2 copies any more (the copy pass is warm_pack.hpp, in src/moe/warm_format.hpp
// formats), and moe.warm_format refuses "q2". This header stays only for kernels/ops.cu's GPU dequant and its
// tests until a GPU kernel for the warm formats replaces them; do not build new code on it.
#pragma once

#include "models/ergo/expert_cache.hpp"
#include "models/ergo/ref_ops.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::models::ergo {

/// Bytes of one Q2 block: the E8M0 step byte and 8 bytes of 2-bit codes, value j in byte 1 + j / 4 at bit 2 (j % 4).
inline constexpr int kQ2BlockBytes = 9;

/// One cache block's 2-bit copy: the same rows as kCacheBlockBytes of MXFP4, at 9 bytes per 17.
inline constexpr uint64_t kCacheBlockQ2Bytes = kCacheBlockBytes / ref::kBlockBytes * kQ2BlockBytes;

/// The level of 2-bit code c in steps: -1.5, -0.5, 0.5, 1.5.
inline constexpr float q2_level(unsigned c) { return (float) c - 1.5f; }

/// The step exponent byte for an MXFP4 block (scale byte e, largest |E2M1| code value amax): e + k for the smallest
/// k with amax <= 2 * 2^k, floored at 0 (a larger step keeps the half-step bound); -1 when it passes 254 (E8M0's
/// largest finite scale) or when e itself is not a finite E8M0 scale (255 is NaN), which the conversion refuses.
inline int q2_step_byte(int e, float amax) {
    if (e < 0 || e > 254) return -1;                  // 255 is E8M0's NaN: refused, never turned into a step
    if (amax == 0.0f) return 0;
    int k = -2;                                       // amax 0.5, the smallest nonzero E2M1 magnitude
    while (amax > 2.0f * std::ldexp(1.0f, k)) ++k;    // at most 6 = 2 * 2^2 (k ends in -2..2)
    const int s = e + k < 0 ? 0 : e + k;
    return s > 254 ? -1 : s;
}

/// Converts n_blocks MXFP4 blocks (17 bytes each) into Q2 blocks (9 bytes each).  All or nothing: false, with q2
/// untouched, when a pointer is null, a block's scale byte is 255 (E8M0's NaN), or a block's step byte would pass
/// 254, E8M0's largest finite scale (q2_step_byte returns -1: for example scale 253 with a 6, or 254 with anything
/// above 2).
inline bool mxfp4_to_q2(const uint8_t* mx, size_t n_blocks, uint8_t* q2) {
    if (!mx || !q2) return false;
    const auto amax_of = [](const uint8_t* blk) {
        float a = 0.0f;
        for (int j = 1; j < ref::kBlockBytes; ++j)
            a = std::fmax(a, std::fmax(std::fabs(ref::kE2M1[blk[j] & 0x0F]), std::fabs(ref::kE2M1[blk[j] >> 4])));
        return a;
    };
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = mx + b * (size_t) ref::kBlockBytes;
        if (q2_step_byte(blk[0], amax_of(blk)) < 0) return false;
    }
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = mx + b * (size_t) ref::kBlockBytes;
        uint8_t* out = q2 + b * (size_t) kQ2BlockBytes;
        const int s = q2_step_byte(blk[0], amax_of(blk));
        out[0] = (uint8_t) s;
        for (int j = 1; j < kQ2BlockBytes; ++j) out[j] = 0;
        for (int j = 0; j < ref::kBlock; ++j) {
            const uint8_t q = blk[1 + j % (ref::kBlock / 2)];
            const float code = ref::kE2M1[j < ref::kBlock / 2 ? (q & 0x0F) : (q >> 4)];
            const double steps = std::ldexp((double) code, blk[0] - s);   // the value in steps, exact
            const double c = std::floor(steps + 2.0);
            const unsigned cc = c < 0.0 ? 0u : c > 3.0 ? 3u : (unsigned) c;
            out[1 + j / 4] |= (uint8_t) (cc << (2 * (j % 4)));
        }
    }
    return true;
}

/// One Q2 row of cols values (a whole number of 32-value blocks) as floats: level * 2^(s - 127), exact in float.
inline void q2_dequant_row(const uint8_t* q2, int cols, float* out) {
    for (int b = 0; b < cols / ref::kBlock; ++b) {
        const uint8_t* blk = q2 + (size_t) b * (size_t) kQ2BlockBytes;
        for (int j = 0; j < ref::kBlock; ++j) {
            const unsigned c = (blk[1 + j / 4] >> (2 * (j % 4))) & 3u;
            out[(size_t) b * ref::kBlock + j] = std::ldexp(q2_level(c), (int) blk[0] - 127);
        }
    }
}

/// One routed expert straight from its 2-bit copy: ref::expert_forward's arithmetic over Q2 rows (the blob is up
/// [ff x hidden] then down [hidden x ff], each row hidden / 32 or ff / 32 Q2 blocks).
inline void q2_expert_forward(const uint8_t* q2_blob, int hidden, int ff, const float* x, const float* out_norm,
                              double eps, float* out) {
    ref::expert_forward_rows(q2_blob, hidden, ff, {kQ2BlockBytes, q2_dequant_row}, x, out_norm, eps, out);
}

}  // namespace basalt::models::ergo
