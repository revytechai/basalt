// src/backend/selector.cpp - device selection by ordinal, UUID prefix or PCI address.
#include "basalt/backend/selector.hpp"

#include <algorithm>

namespace basalt::backend {

namespace {

constexpr size_t kMaxOrdinalDigits = 2;    // "1" to "99": more digits is not an ordinal
constexpr size_t kMinUuidPrefix = 4;       // a shorter run of hex digits names too many cards to be a prefix

std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    return s;
}

bool all_of_class(const std::string& s, bool (*is)(char)) { return !s.empty() && std::all_of(s.begin(), s.end(), is); }
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_hex(char c) { return is_digit(c) || (c >= 'a' && c <= 'f'); }

std::string candidates(const std::vector<DeviceDesc>& devices, const std::vector<size_t>& which) {
    std::string out;
    for (size_t i : which) {
        const DeviceDesc& d = devices[i];
        out += "\n  " + std::to_string(i) + ": " + d.name + (d.uuid.empty() ? "" : ", uuid " + d.uuid) + (d.bus_id.empty() ? "" : ", pci " + d.bus_id);
    }
    return out;
}

// the devices whose PCI address is `word`: domain:bus:device.function, the domain optional
std::vector<size_t> match_pci(const std::string& word, const std::vector<DeviceDesc>& devices) {
    std::vector<size_t> match;
    for (size_t i = 0; i < devices.size(); ++i) {
        const std::string bus = lower(devices[i].bus_id);
        const bool full = bus == word, without_domain = word.size() < bus.size() && bus.size() > 5 && bus.compare(bus.size() - word.size(), word.size(), word) == 0 &&
                                                        bus[bus.size() - word.size() - 1] == ':';
        if (!bus.empty() && (full || without_domain)) match.push_back(i);
    }
    return match;
}

}  // namespace

DeviceSelection select_device(const std::string& raw, const std::vector<DeviceDesc>& devices) {
    DeviceSelection s;
    if (devices.empty()) { s.error = "device " + raw + ": no devices to choose from"; return s; }
    const std::string word = lower(raw);
    std::vector<size_t> all(devices.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    std::vector<size_t> match;
    if (all_of_class(word, is_digit) && word.size() <= kMaxOrdinalDigits) {
        const size_t n = (size_t) std::stoul(word);
        if (n >= devices.size()) { s.error = "device " + word + " not found (" + std::to_string(devices.size()) + (devices.size() == 1 ? " device)" : " devices)"); return s; }
        s.ok = true;
        s.index = (int) n;
        return s;
    }
    if (word.find(':') != std::string::npos) {   // a PCI address
        match = match_pci(word, devices);
    } else if (word.size() >= kMinUuidPrefix && all_of_class(word, is_hex)) {
        for (size_t i = 0; i < devices.size(); ++i)
            if (lower(devices[i].uuid).compare(0, word.size(), word) == 0) match.push_back(i);
    } else {
        s.error = "device '" + raw + "' is not an ordinal, a uuid prefix or a pci address (an ordinal is one or two digits, a uuid prefix four or more hex digits, a pci address like 03:00.0)";
        return s;
    }
    if (match.empty()) { s.error = "no device matches '" + raw + "'; the devices are:" + candidates(devices, all); return s; }
    if (match.size() > 1) { s.error = "'" + raw + "' matches " + std::to_string(match.size()) + " devices, name one:" + candidates(devices, match); return s; }
    s.ok = true;
    s.index = (int) match[0];
    return s;
}

}  // namespace basalt::backend
