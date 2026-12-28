// tests/offload/expert_profile_test.cpp - the routing profile reader of the offload layer: the engine's profile bytes parse
// to ranked (layer, expert) pairs, the rank rows seed ExpertHomes' placement, and a file cut short or lying about itself is
// refused with a reason and leaves the output alone. No device, no file: the bytes are built here.
#include "basalt/offload/expert_homes.hpp"
#include "basalt/offload/profile.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace basalt;
using offload::Where;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 3, kExperts = 48, kSlots = 8;
constexpr uint32_t kProfileSlots = 120;   // a profile holds at most as many pairs as the slots it was made for
using Bytes = std::vector<uint8_t>;

void put32(Bytes& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}
void put16(Bytes& b, uint16_t v) {
    b.push_back((uint8_t) v);
    b.push_back((uint8_t) (v >> 8));
}

// the profile's bytes: the header, the pairs, then the rank table
Bytes build(const std::vector<std::pair<int, int>>& pairs, uint32_t nl = kLayers, uint32_t ne = kExperts, uint32_t slots = kProfileSlots,
            int32_t n_ranked = -1) {
    Bytes b;
    put32(b, 1);
    put32(b, nl);
    put32(b, ne);
    put32(b, slots);
    put32(b, n_ranked < 0 ? (uint32_t) pairs.size() : (uint32_t) n_ranked);
    for (const auto& [l, e] : pairs) {
        put16(b, (uint16_t) l);
        put16(b, (uint16_t) e);
    }
    for (uint32_t i = 0; i < nl * ne; ++i) put32(b, (uint32_t) -1);
    return b;
}

// every layer ranks its experts from the last to the first, the first 40 of each only
std::vector<std::pair<int, int>> reversed_pairs() {
    std::vector<std::pair<int, int>> p;
    for (int r = 0; r < 40; ++r)
        for (int l = 0; l < kLayers; ++l) p.push_back({l, kExperts - 1 - r});
    return p;
}

bool refuses(const Bytes& b, size_t len, const char* why) {
    offload::Profile out;
    out.slots = 77;
    out.ranked = {{1, 1}};
    std::string err;
    const bool ok = offload::parse_profile(b.data(), len, kLayers, kExperts, out, err);
    // the whole output, not only its size: a refused profile leaves the output as it was, the ranked pairs included
    const bool untouched = out.slots == 77 && out.ranked == std::vector<std::pair<int32_t, int32_t>>{{1, 1}};
    const bool said = why == nullptr || err.find(why) != std::string::npos;
    if (ok || !untouched || !said || err.empty()) std::fprintf(stderr, "len %zu: ok=%d untouched=%d err='%s'\n", len, ok, untouched, err.c_str());
    return !ok && untouched && said && !err.empty();
}

}  // namespace

int main() {
    const Bytes good = build(reversed_pairs());
    offload::Profile prof;
    std::string err;
    CHECK(offload::parse_profile(good.data(), good.size(), kLayers, kExperts, prof, err));
    CHECK(prof.slots == kProfileSlots && prof.ranked.size() == 120);
    CHECK(prof.ranked.front() == std::make_pair(0, 47) && prof.ranked.back() == std::make_pair(2, 8));

    // the rank rows: the ranked experts first, in the profile's order, then the rest by index; every row a permutation
    const std::vector<int32_t> rows = offload::rank_rows(prof, kLayers, kExperts);
    CHECK(rows.size() == (size_t) kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int> seen(kExperts, 0);
        for (int r = 0; r < kExperts; ++r) ++seen[(size_t) rows[(size_t) l * kExperts + r]];
        for (int e = 0; e < kExperts; ++e) CHECK(seen[(size_t) e] == 1);
        CHECK(rows[(size_t) l * kExperts + 0] == 47 && rows[(size_t) l * kExperts + 39] == 8);
        CHECK(rows[(size_t) l * kExperts + 40] == 0 && rows[(size_t) l * kExperts + 47] == 7);
    }

    // the profile seeds the placement: the card starts with the hottest experts, RAM places follow the rank
    {
        offload::Spec spec;
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.card_slots = kSlots;
        spec.homes = offload::ExpertHomes::plan({kExperts, kSlots, kExperts, -1});
        spec.rank = rows;
        offload::ExpertHomes h(spec);
        CHECK(h.ok());
        for (int l = 0; l < kLayers; ++l) {
            for (int r = 0; r < kSlots; ++r) CHECK(h.where(l, 47 - r) == (offload::Spot{Where::Card, r}));
            CHECK(h.where(l, 0) == (offload::Spot{Where::Ram, 40}));   // rank 40 of 48
            CHECK(h.where(l, 39) == (offload::Spot{Where::Ram, 8}));
        }
        // a rank row that is not a permutation is refused, not guessed at
        offload::Spec bad = spec;
        bad.rank[5] = bad.rank[6];
        CHECK(!offload::ExpertHomes(bad).ok());
    }

    // refusals: every cut of the file short of its pairs, then each lie
    const size_t pairs_end = 20 + 120 * 4;
    CHECK(refuses(good, 0, "too short"));
    for (size_t len : {size_t(1), size_t(19)}) CHECK(refuses(good, len, "too short"));
    for (size_t len : {size_t(20), size_t(21), size_t(23), size_t(100), pairs_end - 1}) CHECK(refuses(good, len, "truncated"));
    {
        offload::Profile again;
        CHECK(offload::parse_profile(good.data(), pairs_end, kLayers, kExperts, again, err));   // the pairs are what is read
    }
    CHECK(refuses(build(reversed_pairs(), 3, 64), good.size(), "different artifact"));
    CHECK(refuses(build(reversed_pairs(), 4, kExperts), good.size(), "different artifact"));
    CHECK(refuses(build(reversed_pairs(), kLayers, kExperts, 100), good.size(), "more ranked pairs than slots"));
    CHECK(refuses(build(reversed_pairs(), kLayers, kExperts, 1000, 200), build(reversed_pairs(), kLayers, kExperts, 1000, 200).size(), "more ranked pairs than experts"));
    {
        auto p = reversed_pairs();
        p[3] = {0, 99};
        const Bytes b = build(p);
        CHECK(refuses(b, b.size(), "out of range"));
        p[3] = p[0];
        const Bytes d = build(p);
        CHECK(refuses(d, d.size(), "duplicate"));
    }
    // a lie in the header about how many pairs follow is a truncation
    CHECK(refuses(build(reversed_pairs(), kLayers, kExperts, 160, 140), pairs_end + 4 * 5, "truncated"));

    if (g_fail) return 1;
    std::printf("expert_profile_test: ok\n");
    return 0;
}
