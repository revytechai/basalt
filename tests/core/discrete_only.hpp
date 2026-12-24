// tests/core/discrete_only.hpp - whether a GPU test written for a discrete card runs on this device. The decision
// takes the device's cudaDevAttrIntegrated value (the attribute core::current_device_integrated reads), so it is plain
// data and is tested without a GPU (discrete_only_test).
#pragma once

#include <string>

namespace basalt::test {

struct DeviceGate {
    bool run = true;      // false: the test exits 77 (skipped) after printing `reason`
    std::string reason;   // one line naming the attribute and its value; empty when the test runs
};

/// `test` is the program's name for the reason line; `integrated` the device's cudaDevAttrIntegrated value.
inline DeviceGate discrete_only(const char* test, int integrated) {
    if (integrated == 0) return {};
    return {false, std::string(test) + ": skipped: cudaDevAttrIntegrated = " + std::to_string(integrated) +
                       " on this device (an integrated GPU); this test's slot counts assume a discrete card's own memory"};
}

}  // namespace basalt::test
