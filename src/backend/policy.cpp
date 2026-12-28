// src/backend/policy.cpp - the vendor policy table, defined once.
#include "basalt/backend/policy.hpp"

namespace basalt::backend {

const char* vendor_name(Vendor v) {
    switch (v) {
    case Vendor::Nvidia: return "NVIDIA";
    case Vendor::Amd: return "AMD";
    case Vendor::Intel: return "Intel";
    case Vendor::Apple: return "Apple";
    case Vendor::Software: return "software";
    case Vendor::Other: return "other";
    }
    return "other";
}

const char* device_kind_name(DeviceKind k) {
    switch (k) {
    case DeviceKind::Discrete: return "discrete";
    case DeviceKind::Integrated: return "integrated";
    case DeviceKind::Virtual: return "virtual";
    case DeviceKind::Cpu: return "cpu";
    case DeviceKind::Unknown: break;
    }
    return "unknown";
}

Vendor vendor_of_id(uint32_t id) {
    switch (id) {
    case kVendorIdNvidia: return Vendor::Nvidia;
    case kVendorIdAmd: return Vendor::Amd;
    case kVendorIdIntel: return Vendor::Intel;
    case kVendorIdApple: return Vendor::Apple;
    case kVendorIdMesa: return Vendor::Software;
    default: return Vendor::Other;
    }
}

const PolicyTable& default_policy() {
    static const PolicyTable table = {
        {Vendor::Nvidia, {kBackendCuda, kBackendVulkan}},
        {Vendor::Amd, {"hip", kBackendVulkan}},
        {Vendor::Intel, {"level-zero", kBackendVulkan}},
        {Vendor::Apple, {"metal", kBackendVulkan}},
        {Vendor::Software, {kBackendVulkan}},
        {Vendor::Other, {kBackendVulkan}},
    };
    return table;
}

const std::vector<std::string>& order_for(const PolicyTable& table, Vendor v) {
    static const std::vector<std::string> none;
    const std::vector<std::string>* other = &none;
    for (const VendorPolicy& p : table) {
        if (p.vendor == v) return p.order;
        if (p.vendor == Vendor::Other) other = &p.order;
    }
    return *other;
}

}  // namespace basalt::backend
