// tests/backend/vulkan_q8.hpp - Q8_0 rows in the repo's own layout (ggml's block_q8_0: fp16 d, int8 qs[32], 34 bytes), built on the
// host from f32 values, with the dequantised values the reference multiplies.
#pragma once

#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include "vulkan_test.hpp"

#include <cmath>

namespace vkt {

static_assert(sizeof(block_q8_0) == 34, "the Q8_0 block is 34 bytes");
inline constexpr int kQ8Block = QK8_0;

struct Q8Rows {
    std::vector<uint8_t> bytes;       ///< rows * K/32 blocks
    std::vector<float> dequant;       ///< rows * K: d * q as f32, what the shaders compute from a block
    int rows = 0, K = 0;
};

/// Quantises f32 rows the way ggml's reference does: per 32 values d = amax / 127 stored as fp16, q = round(x / d).
inline Q8Rows quantize_q8_0(const std::vector<float>& x, int rows, int K) {
    Q8Rows r;
    r.rows = rows;
    r.K = K;
    const int blocks = K / kQ8Block;
    r.bytes.resize((size_t) rows * blocks * sizeof(block_q8_0));
    r.dequant.resize((size_t) rows * K);
    for (int row = 0; row < rows; ++row)
        for (int b = 0; b < blocks; ++b) {
            const float* v = &x[(size_t) row * K + (size_t) b * kQ8Block];
            float amax = 0;
            for (int j = 0; j < kQ8Block; ++j) amax = std::fmax(amax, std::fabs(v[j]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            block_q8_0 blk;
            const uint16_t dh = to_half(d);
            std::memcpy(&blk.d, &dh, sizeof dh);
            const float dq = from_half(dh);
            for (int j = 0; j < kQ8Block; ++j) {
                blk.qs[j] = (int8_t) std::nearbyint(v[j] * id);
                r.dequant[(size_t) row * K + (size_t) b * kQ8Block + j] = dq * (float) blk.qs[j];
            }
            std::memcpy(&r.bytes[((size_t) row * blocks + b) * sizeof(block_q8_0)], &blk, sizeof blk);
        }
    return r;
}

/// A Q8_0 span of the rows on the device.
inline Span upload_q8(Device& d, const Q8Rows& q, bool* ok = nullptr) {
    Buffer b;
    // whole words, so a reader that fetches 32-bit words never runs past the buffer
    Outcome o = d.alloc((q.bytes.size() + 3) / 4 * 4, false, b);
    if (o.ok) o = d.upload(b, 0, q.bytes.data(), q.bytes.size(), d.queue());
    if (ok != nullptr) *ok = o.ok;
    if (!o.ok) std::printf("FAIL: upload_q8: %s\n", o.why.c_str());
    Span s;
    s.buf = b;
    s.count = (uint64_t) q.rows * q.K;
    s.dtype = Dtype::Q8_0;
    return s;
}

}  // namespace vkt
