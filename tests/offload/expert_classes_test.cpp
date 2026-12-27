// tests/offload/expert_classes_test.cpp - the offload layer's per-expert byte sizes: a layer's slots planned in capacity
// classes (a mixed-size layer wastes less than slots of its largest blob), a victim chosen only among slots whose capacity
// holds the incoming blob, the uniform layer giving today's single class, the RAM-holds-everything default (file = 0) and
// the compact RAM layout of exact sizes. No device.
#include "basalt/offload/expert_homes.hpp"
#include "basalt/offload/slot_classes.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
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
constexpr uint64_t kBig = 3072, kSmall = 1792;   // a hot expert at the higher rate, the rest at the lower; both 256-aligned

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

std::vector<uint64_t> mixed_row() {
    std::vector<uint64_t> b;
    for (int e = 0; e < kExperts; ++e) b.push_back(e % 4 == 0 ? kBig : kSmall);
    return b;
}
std::vector<int32_t> identity_rank() {
    std::vector<int32_t> r;
    for (int e = 0; e < kExperts; ++e) r.push_back(e);
    return r;
}

offload::Spec mixed_spec(const offload::Budgets& b) {
    offload::Spec spec;
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.card_slots = kSlots;
    spec.homes = offload::ExpertHomes::plan(b);
    const std::vector<uint64_t> row = mixed_row();
    for (int l = 0; l < kLayers; ++l) spec.expert_bytes.insert(spec.expert_bytes.end(), row.begin(), row.end());
    return spec;
}

// the invariant of the whole layer: every expert a slot holds fits it
void fits_everywhere(const offload::ExpertHomes& h, const std::vector<uint64_t>& row) {
    for (int l = 0; l < kLayers; ++l)
        for (int s = 0; s < h.card_slots(); ++s) {
            const int o = h.slot_owner(l, s);
            if (o >= 0) CHECK(row[(size_t) o] <= h.slot_cap(l, s));
        }
}

}  // namespace

// T0.4: the classes of a mixed layer, and what they save
static void test_mixed_classes(const std::vector<uint64_t>& row, const std::vector<int32_t>& rank) {
    {
        const std::vector<offload::SlotClass> cls = offload::plan_layer_classes(row, rank, kSlots);
        CHECK(cls.size() == 2);
        if (cls.size() == 2) {
            CHECK(cls[0].cap == kSmall && cls[0].count == 5);
            CHECK(cls[1].cap == kBig && cls[1].count == 3);
        }
        const uint64_t total = offload::class_bytes(cls), single = (uint64_t) kSlots * kBig;
        CHECK(total == 5 * kSmall + 3 * kBig);   // the planner's bytes are the sum of its classes
        CHECK(total == 18176);
        CHECK(single == 24576);
        CHECK(total < single && single - total == 6400);   // the mixed layer wastes 6400 bytes less than max-size slots
        // a per-layer byte budget: the most slots whose classes fit it, more than max-size slots would hold
        const int64_t n = offload::fit_layer_slots(row, rank, total);
        CHECK(n >= kSlots);
        CHECK(offload::class_bytes(offload::plan_layer_classes(row, rank, n)) <= total);
        CHECK(n == kExperts || offload::class_bytes(offload::plan_layer_classes(row, rank, n + 1)) > total);
        CHECK(n > (int64_t) (total / kBig));
        // the slot counts always add up
        for (int64_t N : {1, 2, 5, 8, 20, 48}) {
            int64_t sum = 0;
            for (const offload::SlotClass& c : offload::plan_layer_classes(row, rank, N)) sum += c.count;
            CHECK(sum == N);
        }
    }
}

// the uniform layer: one class, today's single-class plan, whatever the rounding
static void test_uniform_layer(const std::vector<int32_t>& rank) {
    {
        const std::vector<uint64_t> flat((size_t) kExperts, kBig), ragged((size_t) kExperts, 3000);
        for (const auto* b : {&flat, &ragged}) {
            const std::vector<offload::SlotClass> cls = offload::plan_layer_classes(*b, rank, kSlots);
            CHECK(cls.size() == 1 && cls[0].cap == kBig && cls[0].count == kSlots);
        }
    }
}

// T0.4: ExpertHomes over the classes
static void test_homes_over_classes(const std::vector<uint64_t>& row) {
    {
        offload::ExpertHomes h(mixed_spec({kExperts, kSlots, kExperts, -1}));
        CHECK(h.ok());
        CHECK(h.classes(0).size() == 2);
        for (int s = 0; s < 5; ++s) CHECK(h.slot_cap(0, s) == kSmall);
        for (int s = 5; s < 8; ++s) CHECK(h.slot_cap(0, s) == kBig);
        fits_everywhere(h, row);
        // the seeding fits each blob to the smallest slot that holds it
        CHECK(h.where(0, 0) == (offload::Spot{Where::Card, 5}));
        CHECK(h.where(0, 1) == (offload::Spot{Where::Card, 0}));
        CHECK(h.where(0, 4) == (offload::Spot{Where::Card, 6}));
        // the big slots' owners are used again, so the oldest slots are the small ones
        for (int32_t e : {4, 7, 0}) {
            h.begin_token(1);
            offload::Lookup lk;
            CHECK(h.lookup(0, &e, 1, lk));
            CHECK(lk.hits[0].at.where == Where::Card);
            h.stamp(0, lk);
        }
        // a big blob admitted on a repeat miss takes the oldest BIG slot (6, holding expert 4), not the oldest slot (0)
        const int32_t big = 44, small = 45;
        offload::Lookup lk;
        h.begin_token(1);
        CHECK(h.lookup(0, &big, 1, lk));
        h.stamp(0, lk);
        CHECK(h.promote(0, lk).empty());
        h.begin_token(5);
        CHECK(h.lookup(0, &big, 1, lk));
        h.stamp(0, lk);
        offload::Moves mv = h.promote(0, lk);
        CHECK(mv.size() == 1);
        if (mv.size() == 1) {
            CHECK(mv[0].to == 6 && mv[0].evicts == 4);
            CHECK(h.land(mv[0]));
        }
        // a small blob takes the oldest slot of any size (0, holding expert 1)
        h.begin_token(1);
        CHECK(h.lookup(0, &small, 1, lk));
        h.stamp(0, lk);
        CHECK(h.promote(0, lk).empty());
        h.begin_token(5);
        CHECK(h.lookup(0, &small, 1, lk));
        h.stamp(0, lk);
        mv = h.promote(0, lk);
        CHECK(mv.size() == 1);
        if (mv.size() == 1) {
            CHECK(mv[0].to == 0 && mv[0].evicts == 1);
            CHECK(h.land(mv[0]));
        }
        fits_everywhere(h, row);
    }
}

// T0.4: a long mixed stream never puts a blob in a slot too small for it, and the table is deterministic
static void test_long_stream(const std::vector<uint64_t>& row) {
    {
        offload::ExpertHomes a(mixed_spec({kExperts, kSlots, kExperts, -1})), b(mixed_spec({kExperts, kSlots, kExperts, -1}));
        Lcg r{99};
        int64_t moves = 0;
        for (int t = 0; t < 2000; ++t) {
            a.begin_token(1);
            b.begin_token(1);
            for (int l = 0; l < kLayers; ++l) {
                const uint32_t x = r.next() % kExperts, y = r.next() % kExperts;
                const int32_t id = (int32_t) std::min(x, y);
                offload::Lookup la, lb;
                CHECK(a.lookup(l, &id, 1, la) && b.lookup(l, &id, 1, lb));
                a.stamp(l, la);
                b.stamp(l, lb);
                const offload::Moves ma = a.promote(l, la), mb = b.promote(l, lb);
                CHECK(ma.size() == mb.size());
                for (const offload::Move& m : ma) CHECK(a.land(m));
                for (const offload::Move& m : mb) CHECK(b.land(m));
                moves += (int64_t) ma.size();
            }
            fits_everywhere(a, row);
        }
        CHECK(moves > 50);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) CHECK(a.where(l, e) == b.where(l, e));
    }
}

// T0.6: RAM holds everything, file = 0, and the RAM places hold exact bytes
static void test_ram_homes(const std::vector<uint64_t>& row) {
    {
        for (int cards : {0, 8, 60}) {
            const core::policy::Homes all = offload::ExpertHomes::plan(offload::Budgets::all_in_ram(kExperts, cards));
            CHECK(all.main == 0 && all.ram == kExperts && all.file == 0 && all.peer == 0);
        }
        offload::ExpertHomes h(mixed_spec(offload::Budgets::all_in_ram(kExperts, kSlots)));
        uint64_t sum = 0, end = 0;
        for (int e = 0; e < kExperts; ++e) {
            CHECK(h.ram_offset(1, e) == sum);   // one after another, in expert order, no padding
            sum += row[(size_t) e];
            end = std::max(end, h.ram_offset(1, e) + row[(size_t) e]);
        }
        CHECK(sum == 12 * kBig + 36 * kSmall && sum == 101376);
        CHECK(h.ram_span(1) == sum && end == sum);
        CHECK(h.ram_span(1) < (uint64_t) kExperts * kBig);   // the strided layout would take 147456
        // with the file holding some experts the places are slot-strided at the layer's largest blob
        offload::ExpertHomes f(mixed_spec({kExperts, kSlots, 20, -1}));
        CHECK(f.ram_span(0) == 20 * kBig);
        CHECK(f.ram_offset(0, 8) == 0 && f.ram_offset(0, 9) == kBig && f.ram_offset(0, 27) == 19 * kBig);
        CHECK(f.ram_offset(0, 28) == UINT64_MAX);   // the file's
    }
}

int main() {
    const std::vector<uint64_t> row = mixed_row();
    const std::vector<int32_t> rank = identity_rank();
    test_mixed_classes(row, rank);
    test_uniform_layer(rank);
    test_homes_over_classes(row);
    test_long_stream(row);
    test_ram_homes(row);
    if (g_fail) return 1;
    std::printf("expert_classes_test: ok\n");
    return 0;
}
