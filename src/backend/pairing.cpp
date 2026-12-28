// src/backend/pairing.cpp - device pairing across backends.
#include "basalt/backend/pairing.hpp"

namespace basalt::backend {

const char* pair_key_name(PairKey k) {
    switch (k) {
    case PairKey::Uuid: return "device uuid";
    case PairKey::Pci: return "pci address";
    case PairKey::Luid: return "luid";
    case PairKey::None: break;
    }
    return "unpaired";
}

std::string identity_hex(const unsigned char* bytes, size_t n) {
    static const char* hex = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) { s += hex[bytes[i] >> 4]; s += hex[bytes[i] & 15]; }
    return s;
}

namespace {

std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    return s;
}

}  // namespace

namespace {

// the first unused device of `b` that has the same UUID as `ua` (both known); -1 when there is none
int partner_by_uuid(const std::vector<DeviceDesc>& b, const std::vector<bool>& used, const std::string& ua) {
    for (size_t j = 0; j < b.size(); ++j)
        if (!used[j] && !ua.empty() && ua == lower(b[j].uuid)) return (int) j;
    return -1;
}

// the first unused device of `b` whose `field` (bus id or luid) is `want`, unless both sides know a UUID: a pair of known UUIDs was decided by partner_by_uuid
int partner_by(const std::vector<DeviceDesc>& b, const std::vector<bool>& used, const std::string& ua, const std::string& want, std::string DeviceDesc::*field) {
    for (size_t j = 0; j < b.size(); ++j) {
        const std::string ub = lower(b[j].uuid);
        if (used[j] || (!ua.empty() && !ub.empty())) continue;
        if (!want.empty() && want == lower(b[j].*field)) return (int) j;
    }
    return -1;
}

}  // namespace

Pairing pair_devices(const std::vector<DeviceDesc>& a, const std::vector<DeviceDesc>& b) {
    Pairing p;
    p.b_of_a.assign(a.size(), -1);
    p.by.assign(a.size(), PairKey::None);
    std::vector<bool> used(b.size(), false);
    for (size_t i = 0; i < a.size(); ++i) {
        const std::string ua = lower(a[i].uuid), pa = lower(a[i].bus_id), la = lower(a[i].luid);
        auto take = [&](int j, PairKey k) { p.b_of_a[i] = j; p.by[i] = k; used[(size_t) j] = true; };
        // the UUID first: both known and equal. Two known UUIDs that differ are two cards, whatever the other keys say.
        int j = partner_by_uuid(b, used, ua);
        if (j >= 0) { take(j, PairKey::Uuid); continue; }
        j = partner_by(b, used, ua, pa, &DeviceDesc::bus_id);
        if (j >= 0) { take(j, PairKey::Pci); continue; }
        j = partner_by(b, used, ua, la, &DeviceDesc::luid);
        if (j >= 0) take(j, PairKey::Luid);
    }
    return p;
}

}  // namespace basalt::backend
