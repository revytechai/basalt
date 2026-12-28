// src/offload/profile.cpp - the routing profile reader (see profile.hpp).
#include "basalt/offload/profile.hpp"

#include <limits>

namespace basalt::offload {

namespace {
uint32_t u32(const uint8_t* p) { return (uint32_t) p[0] | (uint32_t) p[1] << 8 | (uint32_t) p[2] << 16 | (uint32_t) p[3] << 24; }
uint32_t u16(const uint8_t* p) { return (uint32_t) p[0] | (uint32_t) p[1] << 8; }
}  // namespace

bool parse_profile(const uint8_t* data, size_t size, int64_t n_layers, int64_t n_expert, Profile& out, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 || (uint64_t) n_layers > std::numeric_limits<uint32_t>::max() / (uint64_t) n_expert) {
        err = "profile: invalid model expert geometry";
        return false;
    }
    if (size < kProfileHeaderBytes) {
        err = "profile: the file is too short to hold a header";
        return false;
    }
    // hdr[0] is the version: a future format bumps it; the geometry check is what protects this reader today
    const uint32_t nl = u32(data + 4), ne = u32(data + 8), slots = u32(data + 12), n_ranked = u32(data + 16);
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        err = "profile: it is " + std::to_string(nl) + "x" + std::to_string(ne) + " but this model is " + std::to_string(n_layers) + "x" +
              std::to_string(n_expert) + ": a profile for a different artifact";
        return false;
    }
    if (n_ranked > slots) {
        err = "profile: the header claims more ranked pairs than slots";
        return false;
    }
    if ((uint64_t) n_ranked > (uint64_t) n_layers * (uint64_t) n_expert) {
        err = "profile: the header claims more ranked pairs than experts";
        return false;
    }
    if ((size - kProfileHeaderBytes) / kProfilePairBytes < n_ranked) {
        err = "profile: the ranked list is truncated";
        return false;
    }
    Profile p;
    p.slots = slots;
    p.ranked.reserve(n_ranked);
    std::vector<uint8_t> seen((size_t) n_layers * (size_t) n_expert, 0);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const uint8_t* at = data + kProfileHeaderBytes + (size_t) i * kProfilePairBytes;
        const int32_t l = (int32_t) u16(at), e = (int32_t) u16(at + 2);
        if (l >= n_layers || e >= n_expert) {
            err = "profile: pair " + std::to_string(i) + " is (layer " + std::to_string(l) + ", expert " + std::to_string(e) + "), out of range";
            return false;
        }
        uint8_t& s = seen[(size_t) l * (size_t) n_expert + (size_t) e];
        if (s) {
            err = "profile: duplicate pair " + std::to_string(i) + " (layer " + std::to_string(l) + ", expert " + std::to_string(e) + ")";
            return false;
        }
        s = 1;
        p.ranked.push_back({l, e});
    }
    out = std::move(p);
    return true;
}

std::vector<int32_t> rank_rows(const Profile& p, int n_layers, int n_expert) {
    std::vector<int32_t> rows((size_t) n_layers * (size_t) n_expert, 0);
    std::vector<int> next((size_t) n_layers, 0);
    std::vector<uint8_t> ranked((size_t) n_layers * (size_t) n_expert, 0);
    for (const auto& [l, e] : p.ranked) {
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert || ranked[(size_t) l * n_expert + e]) continue;
        ranked[(size_t) l * n_expert + e] = 1;
        rows[(size_t) l * n_expert + (size_t) next[(size_t) l]++] = e;
    }
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_expert; ++e)
            if (!ranked[(size_t) l * n_expert + e]) rows[(size_t) l * n_expert + (size_t) next[(size_t) l]++] = e;
    return rows;
}

}  // namespace basalt::offload
