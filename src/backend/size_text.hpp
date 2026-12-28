// src/backend/size_text.hpp - a number of bytes in words, for the lines and refusals of this layer.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::backend {

/// "12 GiB", or "512 MiB" below one GiB, rounded to the nearest; right up to the largest number.
inline std::string size_text(uint64_t bytes) {
    constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
    const uint64_t unit = bytes >= kGiB ? kGiB : kMiB;
    return std::to_string(bytes / unit + (bytes % unit >= unit / 2 ? 1 : 0)) + (unit == kGiB ? " GiB" : " MiB");
}

}  // namespace basalt::backend
