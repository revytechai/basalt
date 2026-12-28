// tests/offload/expert_homes_test.cpp - ExpertHomes, the pure placement tier of the offload layer, on synthetic id streams:
// its card slots follow a routing stream exactly as a host model of the rules does (placement table bit for bit), a repeat
// miss earns a slot only inside the window, and one stream always gives one table. No device.
//
//   expert_homes_test                run every case
//   expert_homes_test --window0      the falsifier: the admission window is patched to 0 and the window case runs alone; it
//                                    must FAIL (the ctest entry expert_homes_window0_test expects that)
#include "basalt/offload/expert_homes.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// a skewed draw: the low ids are hot
int draw(Lcg& r) {
    const uint32_t a = r.next() % kExperts, b = r.next() % kExperts;
    return (int) std::min(a, b);
}

// the placement table: per layer and expert one number, the card slot or 1000 + the RAM place or 2000 for the file
using Table = std::vector<int>;
int code(const offload::Spot& s) { return s.where == Where::Card ? s.index : s.where == Where::Ram ? 1000 + s.index : 2000; }
Table table_of(const offload::ExpertHomes& h) {
    Table t;
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) t.push_back(code(h.where(l, e)));
    return t;
}

// the rule on the host: per layer an LRU of kSlots experts seeded 0..kSlots-1 (0 the oldest), an expert that misses is
// admitted by the k-th miss (k > 0) or by a repeat miss within `window` tokens (k == 0), in place of the least recently used
// slot that this lookup does not use; the counts halve at every 128-token boundary. Off the card an expert is in RAM (its
// place number counted from `ram_from`) when below `ram_end`, else in the file.
struct Model {
    int k, window, ram_from, ram_end;
    uint64_t token = 0, tick = 0;
    std::vector<std::vector<std::pair<int, uint64_t>>> res;   // [layer] (expert, stamp), the slot is the position
    std::vector<uint16_t> uses;
    std::vector<uint64_t> last;
    Model(int k_, int window_, int ram_from_, int ram_end_)
        : k(k_), window(window_), ram_from(ram_from_), ram_end(ram_end_), res(kLayers),
          uses((size_t) kLayers * kExperts, 0), last((size_t) kLayers * kExperts, 0) {
        for (auto& l : res)
            for (int e = 0; e < kSlots; ++e) l.push_back({e, (uint64_t) e});
        tick = kSlots;
    }
    void begin(int n) {
        if (k > 0 && token / 128 != (token + (uint64_t) n) / 128)
            for (uint16_t& u : uses) u >>= 1;
        token += (uint64_t) n;
    }
    // a miss of expert idx: true when it is admitted (the k-th miss, or a repeat miss within `window` tokens)
    bool admitted_by_miss(size_t idx) {
        bool again;
        if (k > 0) {
            again = ++uses[idx] >= (uint16_t) k;
            if (again) uses[idx] = 0;
        } else {
            again = last[idx] != 0 && token + 1 - last[idx] <= (uint64_t) window;
        }
        last[idx] = token + 1;
        return again;
    }
    void look(int layer, const int* ids, int n) {
        const uint64_t now = ++tick;
        auto& slots = res[(size_t) layer];
        std::vector<int> admit;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            bool hit = false;
            for (auto& [ex, st] : slots) hit = hit || ex == e;
            if (hit) continue;
            if (admitted_by_miss((size_t) layer * kExperts + (size_t) e)) admit.push_back(e);
        }
        for (int i = 0; i < n; ++i)
            for (auto& [ex, st] : slots)
                if (ex == ids[i]) st = now;
        for (int e : admit) {
            bool in = false;
            for (auto& [ex, st] : slots) in = in || ex == e;
            if (in) continue;
            auto victim = slots.end();
            for (auto it = slots.begin(); it != slots.end(); ++it)
                if (it->second != now && (victim == slots.end() || it->second < victim->second)) victim = it;
            if (victim != slots.end()) *victim = {e, now};
        }
    }
    Table table() const {
        Table t;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                int c = e < ram_end && e >= ram_from ? 1000 + e - ram_from : 2000;
                for (size_t s = 0; s < res[(size_t) l].size(); ++s)
                    if (res[(size_t) l][s].first == e) c = (int) s;
                t.push_back(c);
            }
        return t;
    }
};

offload::ExpertHomes make(const offload::Budgets& b, int admit_uses, int window = core::policy::kPromoteWindow) {
    offload::Spec spec;
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.card_slots = kSlots;
    spec.homes = offload::ExpertHomes::plan(b);
    spec.admit_uses = admit_uses;
    spec.promote_window = window;
    return offload::ExpertHomes(spec);
}

void land_all(offload::ExpertHomes& h, const offload::Moves& moves) {
    for (const offload::Move& m : moves) CHECK(h.land(m));
}

// one stream through ExpertHomes and the model, tables compared after every token; returns the final table
Table follow(const offload::Budgets& b, int k, int ram_from, int ram_end, std::vector<Table>* trace = nullptr) {
    offload::ExpertHomes homes = make(b, k);
    Model model(k, core::policy::kPromoteWindow, ram_from, ram_end);
    CHECK(table_of(homes) == model.table());
    Lcg r{1234};
    bool same = true;
    for (int t = 0; t < 3000 && same; ++t) {   // single-expert lookups
        homes.begin_token(1);
        model.begin(1);
        for (int l = 0; l < kLayers; ++l) {
            const int32_t id = draw(r);
            offload::Lookup lk;
            CHECK(homes.lookup(l, &id, 1, lk));
            homes.stamp(l, lk);
            land_all(homes, homes.promote(l, lk));
            const int mid = id;
            model.look(l, &mid, 1);
        }
        same = table_of(homes) == model.table();
        if (!same) std::fprintf(stderr, "k=%d: token %d: the table differs from the rule's\n", k, t);
        if (trace) trace->push_back(table_of(homes));
    }
    CHECK(same);
    for (int t = 0; t < 500 && same; ++t) {   // windows of 12 distinct experts at once
        homes.begin_token(4);
        model.begin(4);
        for (int l = 0; l < kLayers; ++l) {
            int32_t ids[12];
            int n = 0;
            while (n < 12) {
                const int e = draw(r);
                bool dup = false;
                for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                if (!dup) ids[n++] = e;
            }
            int mids[12];
            std::copy(ids, ids + 12, mids);
            offload::Lookup lk;
            CHECK(homes.lookup(l, ids, 12, lk));
            homes.stamp(l, lk);
            land_all(homes, homes.promote(l, lk));
            model.look(l, mids, 12);
        }
        same = table_of(homes) == model.table();
        if (!same) std::fprintf(stderr, "k=%d: window %d: the table differs from the rule's\n", k, t);
    }
    CHECK(same);
    CHECK(homes.report().lookups == 3000 * kLayers + 500 * kLayers * 12);
    return table_of(homes);
}

// (b) a repeat miss within the window is admitted, one outside is not, the first miss never is; the edge is exact
void window_case(int window) {
    const int in_edge = window > 0 ? window : core::policy::kPromoteWindow;
    for (const auto& [gap, admitted] : {std::pair<int, bool>{10, true}, {in_edge, true}, {in_edge + 1, false}, {in_edge + 40, false}}) {
        offload::ExpertHomes h = make({kExperts, kSlots, kExperts, -1}, 0, window);
        const int32_t id = 40;   // never on the card at the start
        offload::Lookup lk;
        h.begin_token(1);
        CHECK(h.lookup(0, &id, 1, lk));
        CHECK(!lk.hits[0].again);
        h.stamp(0, lk);
        CHECK(h.promote(0, lk).empty());
        h.begin_token(gap);
        CHECK(h.lookup(0, &id, 1, lk));
        h.stamp(0, lk);
        const offload::Moves mv = h.promote(0, lk);
        if (admitted != (lk.hits[0].again && mv.size() == 1)) std::fprintf(stderr, "window %d, gap %d: expected %s\n", window, gap, admitted ? "admitted" : "not admitted");
        CHECK(admitted == lk.hits[0].again);
        CHECK(mv.size() == (admitted ? 1u : 0u));
        if (admitted && mv.size() == 1) {
            CHECK(mv[0].expert == 40 && mv[0].to == 0 && mv[0].evicts == 0 && mv[0].from.where == Where::Ram && mv[0].from.index == 40);
            CHECK(h.where(0, 40).where == Where::Ram);   // not there until it lands
            CHECK(h.land(mv[0]));
            CHECK(h.where(0, 40) == (offload::Spot{Where::Card, 0}));
            CHECK(h.where(0, 0).where == Where::Ram);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--window0") == 0) {
        window_case(0);   // the window patched to 0: the "within the window" rows must now fail
        std::printf("expert_homes_test --window0: %d failure(s)\n", g_fail);
        return g_fail ? 1 : 0;
    }

    // the plan: the homes of the first model's budgets, through core::policy::plan_homes
    {
        const core::policy::Homes roomy = offload::ExpertHomes::plan({kExperts, kSlots, kExperts, -1});   // RAM holds everything
        CHECK(roomy.main == 0 && roomy.ram == kExperts && roomy.file == 0 && roomy.peer == 0);
        const core::policy::Homes tight = offload::ExpertHomes::plan({kExperts, kSlots, 20, -1});
        CHECK(tight.main == kSlots && tight.ram == 20 && tight.file == kExperts - kSlots - 20 && tight.peer == 0);
    }

    // (a) the placement follows the reference model, RAM holding every expert and RAM short with the rest in the file
    for (int k : {0, 1, 2, 3}) {
        follow({kExperts, kSlots, kExperts, -1}, k, 0, kExperts);
        follow({kExperts, kSlots, 20, -1}, k, kSlots, kSlots + 20);
    }
    window_case(core::policy::kPromoteWindow);   // (b)

    // (c) determinism: one stream, two runs, equal tables after every token
    {
        std::vector<Table> one, two;
        const Table a = follow({kExperts, kSlots, kExperts, -1}, 0, 0, kExperts, &one);
        const Table b = follow({kExperts, kSlots, kExperts, -1}, 0, 0, kExperts, &two);
        CHECK(a == b);
        CHECK(one == two);
        CHECK(!one.empty() && one.front() != one.back());   // the stream did move experts
    }
    if (g_fail) return 1;
    std::printf("expert_homes_test: ok\n");
    return 0;
}
