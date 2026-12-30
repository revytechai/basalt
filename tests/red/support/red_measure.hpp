// tests/red/support/red_measure.hpp - the measure the red tests share: how far two sets of logits are from each other.
//
// One copy of it, so every red test of the set compares the way the others do.
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace redsupport {

/// The distance of a set that cannot be compared with the other: far enough that no bound holds it.
constexpr double kFar = 1e30;

/// The relative distance between two sets of logits: the root of the mean of the squared differences over the size of
/// the reference. A set of another size, or an empty one, is at the far end, so a caller cannot mistake it for a close
/// one.
inline double distance_of(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size() || got.empty()) return kFar;
    double sum = 0.0, size = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        sum += (double) (got[i] - want[i]) * (double) (got[i] - want[i]);
        size += (double) want[i] * (double) want[i];
    }
    if (size <= 0.0) return kFar;
    return std::sqrt(sum / size);
}

}  // namespace redsupport
