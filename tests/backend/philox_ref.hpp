// tests/backend/philox_ref.hpp - the sampler's Philox 4x32-10 worked out in the test: the stream a seed and a counter name, from the algorithm and not from the sampler.
//
// The sampler draws with this stream (backend/sampler_reference.cpp, the shaders' philox_uniform): the counter's low and high words are the
// counter, the seed's are the key, and ten rounds of the two multipliers follow. A test that wants the token a draw gives writes its own copy here
// rather than asking the code under test.
#pragma once

#include <cstdint>

namespace philox_ref {

constexpr uint32_t kRounds = 10;                                  // the rounds of Philox 4x32-10
constexpr uint32_t kMulHi0 = 0x9E3779B9u, kMulHi1 = 0xBB67AE85u;   // the multipliers, as the sampler's stream has them
constexpr float kUniformScale = 1.0f / 16777216.0f;                // 24 bits of mantissa, so never 1.0

inline uint32_t mulhi(uint32_t a, uint32_t b) { return (uint32_t) (((uint64_t) a * (uint64_t) b) >> 32); }

/// A uniform in [0, 1) from Philox 4x32-10 at (seed, counter) on the stream 0 (the pick's): 24 bits, so never 1.0.
inline float uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32), c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t i = 0; i < kRounds; ++i) {
        const uint32_t hi0 = mulhi(kMulHi0, c0), hi1 = mulhi(kMulHi1, c2), lo0 = kMulHi0 * c0, lo1 = kMulHi1 * c2;
        const uint32_t n0 = hi1 ^ c1 ^ i, n1 = lo1, n2 = hi0 ^ c3, n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * kUniformScale;
}

}  // namespace philox_ref
