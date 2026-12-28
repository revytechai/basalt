// tests/offload/values_checksum.hpp - the fingerprint of a vector of values: a checksum of the bytes in order, so two vectors with the same sum and the same sum of magnitudes
// but a different order do not have the same checksum (the sums alone cannot tell them apart). The FNV-1a the repo's parity tools use, over the bytes of the values.
#pragma once

#include <cstdint>
#include <vector>

namespace values {

/// FNV-1a over the bytes of the values, in the order they are in.
inline uint64_t fnv1a_f32(const std::vector<float>& v) {
    uint64_t h = 14695981039346656037ull;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(float); ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

}  // namespace values
