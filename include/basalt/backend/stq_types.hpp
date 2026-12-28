// include/basalt/backend/stq_types.hpp - the STQ-Trellis (PAIR1) expert types the backends' stq ops read: 192 to 212, the rates of 24 to 64 halfwords a tile, codewords of 16 bits.
//
// The engine's own kernels read more (213 to 216: the rates below 24, 217 to 227: codewords of 18 bits), and its constants and stq_pair_supported() follow it. So every place where a type
// comes in asks here, and a type the shaders do not read is refused by its number instead of decoded wrong. tests/offload/stq_types_test.cpp holds these numbers against the engine's.
#pragma once

namespace basalt::backend {

inline constexpr int kStqTypeFirst = 192, kStqTypeLast = 212;
inline constexpr int kStqRateFirst = 24;

/// Whether the stq ops read `type`.
constexpr bool stq_type_read(int type) { return type >= kStqTypeFirst && type <= kStqTypeLast; }
/// The halfwords a tile of a type they read.
constexpr int stq_type_rate(int type) { return kStqRateFirst + 2 * (type - kStqTypeFirst); }
/// The type of a rate, 24 to 64 and even.
constexpr int stq_rate_type(int rate) { return kStqTypeFirst + (rate - kStqRateFirst) / 2; }

}  // namespace basalt::backend
