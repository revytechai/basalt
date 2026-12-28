// tests/backend/vulkan_moe_plan_test.cpp - the routing plan built on the device (moe_plan) against the host's definition (offload/pair_plan.hpp plan_pairs), integer for integer, for the pair counts of a
// decode step (8) through a prompt chunk of 2048 rows (16384): moe_plan.comp takes up to 128 pairs, moe_plan_big.comp up to 2048, moe_plan_blocks.comp the rest. The plan is [sorted experts | jobs (first, count) | per sorted place
// (row, pair) | types | n_jobs]; the host's order is the oracle, every integer of the plan is compared (the rooms past the jobs are zero).
//   random experts; ALL pairs on one expert (one run of 2048, jobs of group_max); EVERY expert used (each of 256 experts equally often); experts that cut runs at a job boundary exactly;
//   group_max 1, 3, 16; with and without the types table.
// Pairs whose expert the model does not have never share a job with a real expert's, in all three shaders: the experts' kernels write NaN for a job by its first pair's expert.
// moe_plan_most_jobs, the bound the experts' kernels are started by: against random counts and every plan here, reached where every expert has one pair more than a multiple of group_max; and a plan
// that breaks it (experts outside the model) is a plan of the expert -1, never one with jobs past the bound.
#include "vulkan_test.hpp"

#include "basalt/offload/pair_plan.hpp"

#include <algorithm>
#include <random>
#include <string>

using namespace vkt;
namespace off = basalt::offload;

namespace {

struct Case { const char* what; int pairs, k, n_expert, group_max; bool types; std::vector<int32_t> ids; };

std::vector<int32_t> random_ids(int pairs, int n_expert, uint32_t seed, int hot = 0) {
    std::mt19937 rng(seed);
    std::vector<int32_t> v((size_t) pairs);
    for (int32_t& e : v) e = hot > 0 && rng() % 2 ? (int32_t) (rng() % (uint32_t) hot) : (int32_t) (rng() % (uint32_t) n_expert);   // a few hot experts: runs longer than group_max
    return v;
}

/// The device's plan the host's way: [0,P) experts, [P,3P) jobs, [3P,5P) (row, pair), [5P,6P) types, [6P] n_jobs.
std::vector<int32_t> host_plan(const Case& c, const std::vector<int32_t>& types) {
    const off::PairPlan pp = off::plan_pairs(c.ids.data(), c.pairs, c.group_max);
    const size_t P = (size_t) c.pairs;
    std::vector<int32_t> plan(6 * P + 1, 0);
    for (size_t s = 0; s < P; ++s) {
        plan[s] = pp.sorted[s];
        plan[3 * P + 2 * s] = pp.order[s] / c.k;
        plan[3 * P + 2 * s + 1] = pp.order[s];
        plan[5 * P + s] = c.types ? types[(size_t) pp.sorted[s]] : 0;
    }
    for (size_t j = 0; j < pp.jobs.size(); ++j) { plan[P + 2 * j] = pp.jobs[j].first; plan[P + 2 * j + 1] = pp.jobs[j].count; }
    plan[6 * P] = (int32_t) pp.jobs.size();
    return plan;
}

bool run_case(VulkanDevice& dev, const Case& c) {
    std::vector<int32_t> types((size_t) c.n_expert);
    for (int e = 0; e < c.n_expert; ++e) types[(size_t) e] = 192 + e % 21;
    Span ids = upload_ints(dev, c.ids), ty = upload_ints(dev, types), faults = upload_ints(dev, std::vector<int32_t>((size_t) kMoePlanFaults, 0)), plan = upload_ints(dev, std::vector<int32_t>((size_t) moe_plan_ints(c.pairs), -9));
    MoePlanArgs a;
    a.ids = ids; a.plan = plan; a.pairs = c.pairs; a.k = c.k; a.n_expert = c.n_expert; a.group_max = c.group_max;
    if (c.types) a.types = ty;
    a.faults = faults;
    const Outcome o = dev.ops().moe_plan(dev, dev.queue(), a);
    CHECK_MSG(o.ok, "moe_plan (%s, %d pairs): %s", c.what, c.pairs, o.why.c_str());
    bool same = false;
    if (o.ok) {
        const std::vector<int32_t> got = download_ints(dev, plan), want = host_plan(c, types);
        same = got == want;
        CHECK_MSG(download_ints(dev, faults) == std::vector<int32_t>((size_t) kMoePlanFaults, 0), "moe_plan (%s, %d pairs): a fault reported for a good plan", c.what, c.pairs);
        CHECK_MSG(got.back() <= moe_plan_most_jobs(c.pairs, c.n_expert, c.group_max), "moe_plan (%s, %d pairs): %d jobs, more than the bound", c.what, c.pairs, got.back());
        size_t first = 0;
        while (!same && first < got.size() && got[first] == want[first]) ++first;
        CHECK_MSG(same, "moe_plan (%s, %d pairs, k %d, group_max %d, types %d): the plan differs from the host's at integer %zu (device %d, host %d)", c.what, c.pairs, c.k, c.group_max, (int) c.types, first,
                  first < got.size() ? got[first] : 0, first < want.size() ? want[first] : 0);
    }
    for (Span* s : {&ids, &ty, &faults, &plan}) dev.free(s->buf);
    return same;
}

/// Every fifth pair names an expert outside 0 .. 255 (too large, or negative), among them many that name expert 255, the last one.
void check_outside(VulkanDevice& dev, int pairs) {
    constexpr int E = 256, W = 16;
    const size_t P = (size_t) pairs;
    std::vector<int32_t> experts(P);
    std::mt19937 rng(41u + (uint32_t) pairs);
    for (size_t p = 0; p < P; ++p) experts[p] = p % 5 == 0 ? (p % 2 ? -1 - (int32_t) (rng() % 9) : E + (int32_t) (rng() % 9)) : p % 5 == 1 ? E - 1 : (int32_t) (rng() % E);
    Span ids = upload_ints(dev, experts), plan = upload_ints(dev, std::vector<int32_t>((size_t) moe_plan_ints(pairs), -9));
    MoePlanArgs a;
    a.ids = ids; a.plan = plan; a.pairs = pairs; a.k = 1; a.n_expert = E; a.group_max = W;
    CHECK(dev.ops().moe_plan(dev, dev.queue(), a).ok);
    const std::vector<int32_t> got = download_ints(dev, plan);
    const auto real = [](int32_t e) { return e >= 0 && e < E; };
    std::vector<int> seen(P);
    int mixed = 0, lost = 0;
    for (size_t j = 0; j < P; ++j)
        for (int32_t s = got[P + 2 * j]; s < got[P + 2 * j] + got[P + 2 * j + 1]; ++s) {
            const int32_t pair = got[3 * P + 2 * (size_t) s + 1], first = got[(size_t) got[P + 2 * j]];
            ++seen[(size_t) pair];
            mixed += real(experts[(size_t) pair]) ? first != experts[(size_t) pair] : real(first);
        }
    for (const int n : seen) lost += n != 1;
    CHECK_MSG(mixed == 0 && lost == 0, "%d pairs, every fifth of no expert: %d run under a wrong expert, %d not in one job", pairs, mixed, lost);
    for (Span* s : {&ids, &plan}) dev.free(s->buf);
}

/// The bound against the jobs counted expert by expert: random counts, many of them 0, 1 or around a multiple of group_max.
void check_bound() {
    static_assert(moe_plan_most_jobs(16384, 256, 16) == 1264 && moe_plan_most_jobs(16384, 256, 128) == 382 && moe_plan_most_jobs(8, 256, 16) == 8 && moe_plan_most_jobs(77, 256, 1) == 77);
    std::mt19937 rng(17);
    int broken = 0, reached = 0;
    constexpr int kTries = 200000;
    for (int t = 0; t < kTries; ++t) {
        const int E = 1 + (int) (rng() % 40), W = 1 + (int) (rng() % 20), kind = (int) (rng() % 3);
        int pairs = 0, jobs = 0;
        for (int e = 0; e < E; ++e) {
            const int n = kind == 0 ? 1 + W * (int) (rng() % 4) : kind == 1 ? (int) (rng() % 2) : (int) (rng() % 61);
            pairs += n;
            jobs += (n + W - 1) / W;
        }
        const int most = moe_plan_most_jobs(pairs, E, W);
        broken += jobs > most;
        reached += jobs == most;
        if (kind == 0) CHECK_MSG(jobs == most, "one pair more than a multiple of %d for each of %d experts: %d jobs, the bound says %d", W, E, jobs, most);
    }
    CHECK_MSG(broken == 0, "%d of %d random plans have more jobs than moe_plan_most_jobs", broken, kTries);
    std::printf("moe_plan_most_jobs: %d random plans within the bound, %d of them at it\n", kTries - broken, reached);
}

/// 128 pairs of 128 experts, of which the model has 8: more jobs than there can be.
void check_lost(VulkanDevice& dev) {
    constexpr int P = 128, W = 16, E = 8;
    std::vector<int32_t> experts((size_t) P);
    for (int p = 0; p < P; ++p) experts[(size_t) p] = P - 1 - p;
    Span ids = upload_ints(dev, experts), plan = upload_ints(dev, std::vector<int32_t>((size_t) moe_plan_ints(P), -9));
    MoePlanArgs a;
    Span faults = upload_ints(dev, std::vector<int32_t>(2 * kMoePlanFaults, 0));
    a.ids = ids; a.plan = plan; a.pairs = P; a.k = 8; a.n_expert = E; a.group_max = W;
    a.faults = faults;
    a.faults.offset = kMoePlanFaults;   // the second layer's place: the first stays 0
    a.faults.count = kMoePlanFaults;
    CHECK(dev.ops().moe_plan(dev, dev.queue(), a).ok);
    const std::vector<int32_t> got = download_ints(dev, plan);
    int wrong = got[6 * P] != P / W || got[6 * P] > moe_plan_most_jobs(P, E, W);
    for (int p = 0; p < P; ++p) {
        wrong += got[(size_t) p] != -1 || got[(size_t) (P + 2 * p)] != (p < P / W ? p * W : 0) || got[(size_t) (P + 2 * p + 1)] != (p < P / W ? W : 0);
        wrong += got[(size_t) (3 * P + 2 * p + 1)] != P - 1 - p;   // each pair still at its place: its outputs are the ones that become NaN
    }
    CHECK_MSG(wrong == 0, "a plan of experts outside the model: %d integers are not the plan of expert -1 (%d jobs)", wrong, got[6 * P]);
    const std::vector<int32_t> said = download_ints(dev, faults);
    CHECK_MSG((said == std::vector<int32_t>{0, 0, 0, P, moe_plan_most_jobs(P, E, W), P - E}), "the plan's faults: %d jobs, at most %d, %d pairs outside", said[3], said[4], said[5]);
    for (Span* s : {&ids, &plan, &faults}) dev.free(s->buf);
}

constexpr int kChunkPairs = kMoePlanMaxPairs;   // the largest prompt chunk's: 2048 rows of 8 experts
constexpr int kSweepExperts = 256;

/// The ids of one size of the sweep; the size picks the shape, so neighbouring sizes differ in it: any expert (some stay empty), few experts (long runs of equal keys), one expert, every second one.
std::vector<int32_t> sweep_ids(int pairs) {
    const uint32_t seed = 101u + (uint32_t) pairs;
    if (pairs % 4 == 0) return random_ids(pairs, kSweepExperts, seed);
    if (pairs % 4 == 1) return random_ids(pairs, kSweepExperts, seed, 3);
    if (pairs % 4 == 2) return std::vector<int32_t>((size_t) pairs, pairs % kSweepExperts);
    std::vector<int32_t> v = random_ids(pairs, kSweepExperts / 2, seed);
    for (int32_t& e : v) e *= 2;
    return v;
}

/// Every number of pairs from 1 to the largest chunk's against the host's stable sort.
int run_sweep(VulkanDevice& dev) {
    int right = 0, first_wrong = 0;
    for (int pairs = 1; pairs <= kChunkPairs; ++pairs) {
        const bool same = run_case(dev, {"sweep", pairs, 1, kSweepExperts, 16, pairs % 2 == 0, sweep_ids(pairs)});
        right += same;
        if (!same && first_wrong == 0) first_wrong = pairs;
        if (first_wrong != 0 && pairs >= first_wrong + 3) break;   // the first few say it; the sizes after them would only repeat it
    }
    std::printf("moe_plan sweep: %d of %d sizes equal the host's plan integer for integer%s\n", right, kChunkPairs,
                first_wrong != 0 ? (", the first wrong one " + std::to_string(first_wrong) + " pairs").c_str() : "");
    return finish("vulkan_moe_plan_test sweep");
}

}  // namespace

int main(int argc, char** argv) {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (!op_present(dev, dev.ops().moe_plan != nullptr, "moe_plan")) return finish("vulkan_moe_plan_test");
    if (argc > 1 && std::string(argv[1]) == "sweep") return run_sweep(dev);
    for (const int pairs : {120, 1024, 8200}) check_outside(dev, pairs);   // one of each shader
    check_bound();
    check_lost(dev);
    std::vector<Case> cases;
    for (const int pairs : {8, 64, 128, 136, 256, 1024, 2048, 2056, 4096, 8200, kChunkPairs})   // 128 is the last of moe_plan.comp, 136 the first of moe_plan_big.comp (17 rows of 8), 2056 the first of moe_plan_blocks.comp
        for (const int gm : {1, 3, 16}) {
            cases.push_back({"random experts", pairs, 8, 256, gm, true, random_ids(pairs, 256, 7u + (uint32_t) pairs)});
            cases.push_back({"a few hot experts (runs longer than group_max)", pairs, 8, 256, gm, false, random_ids(pairs, 256, 11u + (uint32_t) pairs, 3)});
            cases.push_back({"every pair on one expert", pairs, 8, 256, gm, true, std::vector<int32_t>((size_t) pairs, 77)});
        }
    for (const int pairs : {256, 1024, 2048, 4096, kChunkPairs}) {   // every expert used, equally often, in pair order and in a shuffled order
        std::vector<int32_t> every((size_t) pairs);
        for (int p = 0; p < pairs; ++p) every[(size_t) p] = p % 256;
        cases.push_back({"every expert used (in order)", pairs, 8, 256, 16, true, every});
        std::mt19937 rng(5);
        std::shuffle(every.begin(), every.end(), rng);
        cases.push_back({"every expert used (shuffled)", pairs, 8, 256, 4, true, every});
    }
    cases.push_back({"a run of exactly group_max, then group_max + 1", 17 + 16, 1, 256, 16, false, [] { std::vector<int32_t> v(16, 5); v.insert(v.end(), 17, 9); return v; }()});
    cases.push_back({"a run cut at group_max over 129 pairs (the big shader)", 129 + 16, 1, 256, 16, false, [] { std::vector<int32_t> v(129, 200); v.insert(v.end(), 16, 3); return v; }()});
    int right = 0;
    for (const Case& c : cases) right += run_case(dev, c);
    std::printf("moe_plan: %d of %zu cases (8 to 16384 pairs, the three shaders) equal the host's plan integer for integer\n", right, cases.size());
    return finish("vulkan_moe_plan_test");
}
