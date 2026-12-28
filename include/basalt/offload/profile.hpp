// include/basalt/offload/profile.hpp - the routing profile: which experts of which layers a trace routed most, ranked, so a
// start can seed the card with the hot ones. Bytes in, ranked pairs out; the caller reads the file.
//
// The format (little-endian): `version, n_layers, n_expert, slots, n_ranked` as uint32, then n_ranked pairs (uint16 layer,
// uint16 expert) in descending routing frequency, then an n_layers x n_expert int32 table of each pair's rank (-1: not
// ranked). The reader takes the header and the pairs and leaves the table, as the engine's reader does: the pairs carry the
// order, the table is what a writer derives from them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::offload {

constexpr size_t kProfileHeaderBytes = 5 * sizeof(uint32_t);
constexpr size_t kProfilePairBytes = 2 * sizeof(uint16_t);

struct Profile {
    int64_t slots = 0;                                    ///< the card slots the profile was made for
    std::vector<std::pair<int32_t, int32_t>> ranked;      ///< (layer, expert), hottest first
};

/// Parses `data[0..size)` for a model of `n_layers` x `n_expert`. False with `err` (and `out` untouched) when the bytes are
/// too short for a header or cut inside the pairs, name another geometry, claim more pairs than slots or experts, or hold a
/// pair out of range or twice.
bool parse_profile(const uint8_t* data, size_t size, int64_t n_layers, int64_t n_expert, Profile& out, std::string& err);

/// The rank rows of `p`: [layer * n_expert + r] is the expert of rank r in the layer: the layer's ranked experts in the
/// profile's order, then the rest by index. Every row is a permutation.
std::vector<int32_t> rank_rows(const Profile& p, int n_layers, int n_expert);

}  // namespace basalt::offload
