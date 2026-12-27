// include/basalt/backend/selector.hpp - choosing one device by what names it: an ordinal, a UUID prefix or a PCI address.
//
// The selector is one word, the same for every backend: `1` (one or two decimal digits: the ordinal), `3fa2c1` (four or more hex digits:
// the start of the device UUID) or `0000:03:00.0` / `03:00.0` (the PCI address, the domain optional). It is resolved against the devices
// of the first backend that lists any; the other backends then run on the device that pairs with that card (pairing.hpp), so one word
// names one physical card for every API. A word that matches no device, or more than one, is refused and the candidates are listed.
#pragma once

#include "basalt/backend/backend.hpp"

#include <string>
#include <vector>

namespace basalt::backend {

struct DeviceSelection {
    bool ok = false;
    int index = -1;         ///< within the list given
    std::string error;      ///< the refusal, the candidates listed one to a line
};

DeviceSelection select_device(const std::string& selector, const std::vector<DeviceDesc>& devices);

}  // namespace basalt::backend
