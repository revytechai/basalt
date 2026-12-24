// tests/core/discrete_only.hpp - what a GPU test may do with the device's memory, decided from the device's
// cudaDevAttrIntegrated value (the attribute core::current_device_integrated reads). The decisions are plain data, so
// they are tested without a GPU (discrete_only_test).
//
// On an integrated GPU (the GB10) the device's memory is the host's: a test that fills "the card" fills the machine,
// and on a GB10 one did (ds41_vision_reserve_test, 2026-12-22): NV_ERR_NO_MEMORY, the OOM killer, a reboot, and
// another service on the machine that shared the memory went down with it. So on such a device a test either skips
// (discrete_only) or takes a bounded budget (integrated_budget).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::test {

struct DeviceGate {
    bool run = true;      // false: the test exits 77 (skipped) after printing `reason`
    std::string reason;   // one line naming the attribute and its value; empty when the test runs
};

/// `test` is the program's name for the reason line; `integrated` the device's cudaDevAttrIntegrated value; `why`
/// what the test needs that an integrated GPU cannot give it safely.
inline DeviceGate discrete_only(const char* test, int integrated, const char* why) {
    if (integrated == 0) return {};
    return {false, std::string(test) + ": skipped: cudaDevAttrIntegrated = " + std::to_string(integrated) +
                       " on this device (an integrated GPU, its memory is the host's); " + why};
}

/// The share of an integrated GPU's total memory one test may take: 1/16, about 7.6 GiB of a GB10's 121 GiB.
inline constexpr uint64_t kIntegratedShareDivisor = 16;
/// The host memory a test leaves free on an integrated GPU after its budget: the OS, the page cache the engine reads
/// through, and what else the machine runs (a GB10 had another service of 23 GB on it).
inline constexpr uint64_t kIntegratedHostMarginBytes = 32ull << 30;

/// The bytes a test may allocate when it would take `wanted` bytes out of `free` of `total`. A discrete card: `wanted`,
/// unchanged. An integrated GPU: at most total / kIntegratedShareDivisor, and 0 (the test skips that part) when that
/// would leave less than kIntegratedHostMarginBytes of `free`.
inline uint64_t integrated_budget(uint64_t wanted, uint64_t free, uint64_t total, int integrated) {
    if (integrated == 0) return wanted;
    const uint64_t budget = std::min(wanted, total / kIntegratedShareDivisor);
    if (free < budget || free - budget < kIntegratedHostMarginBytes) return 0;
    return budget;
}

}  // namespace basalt::test
