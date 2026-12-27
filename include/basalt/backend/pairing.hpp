// include/basalt/backend/pairing.hpp - which device of one backend is the same physical card as a device of another.
//
// Two APIs number the same cards differently, so an ordinal says nothing across them. Devices are matched by what names the hardware:
// the device UUID first (both sides must have one; two UUIDs that differ are two cards whatever else says), then the PCI address
// (domain:bus:device.function), then the LUID. A device with none of them on a side is unpaired, never guessed.
#pragma once

#include "basalt/backend/backend.hpp"

#include <string>
#include <vector>

namespace basalt::backend {

enum class PairKey { None, Uuid, Pci, Luid };
const char* pair_key_name(PairKey k);   ///< "unpaired", "device uuid", "pci address", "luid"

struct Pairing {
    std::vector<int> b_of_a;        ///< for each device of `a`, the index in `b` of the same card; -1 when unpaired
    std::vector<PairKey> by;        ///< what matched it (None when unpaired)
};

/// `n` bytes of an identity (a UUID, a LUID) as lower-case hex: how every backend writes DeviceDesc::uuid and luid.
std::string identity_hex(const unsigned char* bytes, size_t n);

/// Pairs the devices of `a` with those of `b`, each device of `b` at most once.
Pairing pair_devices(const std::vector<DeviceDesc>& a, const std::vector<DeviceDesc>& b);

}  // namespace basalt::backend
