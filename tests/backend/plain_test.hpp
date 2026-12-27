// tests/backend/plain_test.hpp - what the tests that need no device share: the check macros, a substring test and a card's description.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstdio>
#include <string>

inline int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CHECK_MSG(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

inline bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

/// an NVIDIA card as the probe describes it, by ordinal, name, UUID and PCI address
inline basalt::backend::DeviceDesc plain_card(int index, const char* name, const char* uuid, const char* pci) {
    basalt::backend::DeviceDesc d;
    d.index = index;
    d.vendor_id = basalt::backend::kVendorIdNvidia;
    d.vendor = basalt::backend::Vendor::Nvidia;
    d.name = name;
    d.uuid = uuid;
    d.bus_id = pci;
    return d;
}
