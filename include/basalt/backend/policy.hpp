// include/basalt/backend/policy.hpp - which backend runs on which vendor's device, in order of preference.
//
// The table is data, defined once (src/backend/policy.cpp). The first backend in a vendor's order whose probe passes
// runs; a name no build contains is skipped with "not compiled in".
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::backend {

inline constexpr uint32_t kVendorIdNvidia = 0x10DE;
inline constexpr uint32_t kVendorIdAmd = 0x1002;
inline constexpr uint32_t kVendorIdIntel = 0x8086;
inline constexpr uint32_t kVendorIdApple = 0x106B;
inline constexpr uint32_t kVendorIdMesa = 0x10005;   // the software implementations of the portable graphics API

// the backend words the switch takes, named once
inline constexpr const char* kBackendCuda = "cuda";
inline constexpr const char* kBackendVulkan = "vulkan";

struct VendorPolicy {
    Vendor vendor;
    std::vector<std::string> order;   ///< backend names, most preferred first
};
using PolicyTable = std::vector<VendorPolicy>;

/// The shipped table.
const PolicyTable& default_policy();
/// The order for a vendor; the Other row when the table has none for it.
const std::vector<std::string>& order_for(const PolicyTable& table, Vendor v);

}  // namespace basalt::backend
