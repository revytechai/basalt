// tests/backend/vulkan_plan_test.cpp - the moe_plan op: a layer's routing plan built on the device. The router's choices (the expert of each pair) are sorted stably by expert, cut into jobs of
// at most group_max pairs of one expert, and the per-pair rows and types are laid out as MoePlanArgs says; the host's definition of all of it is offload/pair_plan.hpp, and the device's plan is
// compared with it integer by integer, on id patterns that stress the sort (ties between pairs of one expert, one expert with more pairs than a job holds, all the pairs of one expert, all
// distinct, descending) at the row counts and group sizes the handoff uses. A wrong group size is a falsifier (its plan differs), and the op refuses a plan it cannot hold.
#include "basalt/offload/pair_plan.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <random>

using namespace vkt;
namespace off = basalt::offload;

namespace {

/// The plan the host's definition gives, laid out as MoePlanArgs says.
std::vector<int32_t> host_plan(const std::vector<int32_t>& ids, int k, int group_max, const std::vector<int32_t>& types) {
    const int P = (int) ids.size();
    const off::PairPlan pp = off::plan_pairs(ids.data(), P, group_max);
    std::vector<int32_t> plan((size_t) moe_plan_ints(P), 0);
    for (int s = 0; s < P; ++s) {
        plan[(size_t) s] = pp.sorted[(size_t) s];
        plan[(size_t) (3 * P + 2 * s)] = pp.order[(size_t) s] / k;
        plan[(size_t) (3 * P + 2 * s + 1)] = pp.order[(size_t) s];
        plan[(size_t) (5 * P + s)] = types.empty() ? 0 : types[(size_t) pp.sorted[(size_t) s]];
    }
    for (size_t j = 0; j < pp.jobs.size(); ++j) {
        plan[(size_t) P + 2 * j] = pp.jobs[j].first;
        plan[(size_t) P + 2 * j + 1] = pp.jobs[j].count;
    }
    plan[(size_t) (6 * P)] = (int32_t) pp.jobs.size();
    return plan;
}

constexpr int kSmallPlanPairs = 128, kBigPlanPairs = 2048;   // moe_plan.comp's workgroup, and moe_plan_big.comp's bound (vk_ops_moe.cpp)

/// A plan for `pairs` pairs on the device (the small shader up to 128 pairs, the big one above), the integers the host's; `group_max` 16, k 1, no types.
void check_plan_of(VulkanDevice& dev, const OpTable& t, int pairs, int n_expert, std::mt19937& g) {
    std::vector<int32_t> ids;
    for (int i = 0; i < pairs; ++i) ids.push_back((int32_t) (g() % (uint32_t) n_expert));
    Span sids = upload_ints(dev, ids);
    Span splan = upload_ints(dev, std::vector<int32_t>((size_t) moe_plan_ints(pairs), -7));
    MoePlanArgs a;
    a.ids = sids;
    a.plan = splan;
    a.pairs = pairs;
    a.k = 1;
    a.n_expert = n_expert;
    a.group_max = 16;
    const Outcome o = t.moe_plan(dev, dev.queue(), a);
    CHECK_MSG(o.ok, "moe_plan %d pairs: %s", pairs, o.why.c_str());
    if (o.ok) CHECK_MSG(download_ints(dev, splan) == host_plan(ids, 1, 16, {}), "moe_plan %d pairs: the plan differs from the host's", pairs);
    dev.free(sids.buf);
    dev.free(splan.buf);
}

/// One pair more than the big plan holds is refused, and the refusal names the bound.
void check_plan_refused_above_the_bound(VulkanDevice& dev, const OpTable& t, int n_expert) {
    const int pairs = kMoePlanMaxPairs + 1;
    Span sids = upload_ints(dev, std::vector<int32_t>((size_t) pairs, 1));
    Span splan = upload_ints(dev, std::vector<int32_t>((size_t) moe_plan_ints(pairs), 0));
    MoePlanArgs a;
    a.ids = sids;
    a.plan = splan;
    a.pairs = pairs;
    a.k = 1;
    a.n_expert = n_expert;
    a.group_max = 16;
    const Outcome o = t.moe_plan(dev, dev.queue(), a);
    CHECK_MSG(!o.ok && has(o.why, std::to_string(kMoePlanMaxPairs).c_str()), "moe_plan %d pairs: %s", pairs, o.ok ? "taken" : o.why.c_str());
    dev.free(sids.buf);
    dev.free(splan.buf);
}

/// The id patterns the plan is built from.
struct Pattern { const char* name; std::vector<int32_t> (*make)(int P, std::mt19937& g); };

constexpr int kExperts = 256;

/// What the plan cases share: the device, its op table, the experts' types, the host's plan and the counters.
struct PlanCase {
    VulkanDevice& dev;
    const OpTable& t;
    Span stypes;
    const std::vector<int32_t>& types;
    std::mt19937& rng;
    int cases = 0, differ_from_other_group = 0;
};

/// The rows a case's pairs are made of: the pairs of a row count and a k.
int rows_of(int P, int k) { return P / k; }

/// One id pattern at one group size: the plan the device makes against the host's.
void the_plan_of_one_pattern(PlanCase& c, const Pattern& pat, int P, int k, int group_max) {
    const std::vector<int32_t> ids = pat.make(P, c.rng);
    Span sids = upload_ints(c.dev, ids);
    Span splan = upload_ints(c.dev, std::vector<int32_t>((size_t) moe_plan_ints(P), -7));   // a mark that a slot the op does not write would keep
    MoePlanArgs a;
    a.ids = sids;
    a.types = c.stypes;
    a.plan = splan;
    a.pairs = P;
    a.k = k;
    a.n_expert = kExperts;
    a.group_max = group_max;
    const Outcome o = c.t.moe_plan(c.dev, c.dev.queue(), a);
    CHECK_MSG(o.ok, "moe_plan rows %d k %d group %d (%s): %s", rows_of(P, k), k, group_max, pat.name, o.why.c_str());
    if (o.ok) {
        const std::vector<int32_t> got = download_ints(c.dev, splan), want = host_plan(ids, k, group_max, c.types);
        CHECK_MSG(got == want, "moe_plan rows %d k %d group %d (%s): the plan differs from the host's", rows_of(P, k), k, group_max, pat.name);
        ++c.cases;
        if (group_max == 3 && host_plan(ids, k, 16, c.types) != want) ++c.differ_from_other_group;
        // no types: the plan's types stay zero
        if (group_max == 16) {
            MoePlanArgs b = a;
            b.types = Span{};
            Span splan2 = upload_ints(c.dev, std::vector<int32_t>((size_t) moe_plan_ints(P), -7));
            b.plan = splan2;
            CHECK(c.t.moe_plan(c.dev, c.dev.queue(), b).ok);
            const std::vector<int32_t> got2 = download_ints(c.dev, splan2), want2 = host_plan(ids, k, 16, {});
            CHECK_MSG(got2 == want2, "moe_plan without types rows %d k %d (%s): the plan differs", rows_of(P, k), k, pat.name);
            c.dev.free(splan2.buf);
        }
    }
    c.dev.free(sids.buf);
    c.dev.free(splan.buf);
}

/// Every id pattern at every group size: the plan of the device is the host's, in all of them.
void the_plans_of_every_pattern(PlanCase& c) {
    const Pattern patterns[] = {
        {"random experts", [](int P, std::mt19937& g) { std::vector<int32_t> v; for (int i = 0; i < P; ++i) v.push_back((int32_t) (g() % kExperts)); return v; }},
        {"few experts, many ties", [](int P, std::mt19937& g) { std::vector<int32_t> v; for (int i = 0; i < P; ++i) v.push_back((int32_t) (g() % 4)); return v; }},
        {"one expert for every pair", [](int P, std::mt19937&) { return std::vector<int32_t>((size_t) P, 7); }},
        {"all distinct, shuffled", [](int P, std::mt19937& g) { std::vector<int32_t> v; for (int i = 0; i < P; ++i) v.push_back(i * 2 + 1); std::shuffle(v.begin(), v.end(), g); return v; }},
        {"descending", [](int P, std::mt19937&) { std::vector<int32_t> v; for (int i = 0; i < P; ++i) v.push_back(kExperts - 1 - i); return v; }},
        {"the router's top-8 of every row the same", [](int P, std::mt19937&) { std::vector<int32_t> v; for (int i = 0; i < P; ++i) v.push_back(i % 8); return v; }},
    };
    for (const int k : {1, 2, 8})
        for (const int rows : {1, 2, 3, 16}) {
            const int P = rows * k;
            if (P > 128) continue;
            for (const int group_max : {1, 3, 16})
                for (const Pattern& pat : patterns) the_plan_of_one_pattern(c, pat, P, k, group_max);
        }
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const OpTable& t = dev.ops();
    if (t.moe_plan == nullptr) { std::printf("FAIL: moe_plan: not implemented (null in the op table of %s)\n", dev.desc().name.c_str()); return 1; }
    std::mt19937 rng(5);
    std::vector<int32_t> types;
    for (int i = 0; i < kExperts; ++i) types.push_back(192 + (int) (rng() % 21));
    Span stypes = upload_ints(dev, types);

    PlanCase c{dev, t, stypes, types, rng};
    the_plans_of_every_pattern(c);
    std::printf("moe_plan: %d cases (rows 1 to 16, k 1 2 8, group 1 3 16, six id patterns), every integer of every plan the host's; a group of 3 and a group of 16 make different plans in %d of them\n", c.cases,
                c.differ_from_other_group);
    CHECK(c.cases > 100 && c.differ_from_other_group > 10);   // the falsifier: the group size is read, so a wrong one is a different plan

    // more pairs than the small plan's workgroup holds (a prompt chunk's) go to the big plan, up to its bound: the plan is the host's all the same; one pair more is refused, naming the bound
    for (const int pairs : {kSmallPlanPairs, kSmallPlanPairs + 1, 700, kBigPlanPairs, kBigPlanPairs + 1, kMoePlanMaxPairs}) check_plan_of(dev, t, pairs, kExperts, rng);
    check_plan_refused_above_the_bound(dev, t, kExperts);

    // refusals: a group the shaders cannot take, a plan too small
    {
        std::vector<int32_t> ids(8, 1);
        Span sids = upload_ints(dev, ids);
        Span splan = upload_ints(dev, std::vector<int32_t>((size_t) moe_plan_ints(8), 0));
        MoePlanArgs a;
        a.ids = sids;
        a.plan = splan;
        a.k = 1;
        a.n_expert = kExperts;
        a.group_max = 16;
        Outcome o;
        a.pairs = 8;
        a.group_max = 17;
        o = t.moe_plan(dev, dev.queue(), a);
        CHECK(!o.ok && has(o.why, "group_max"));
        a.group_max = 4;
        a.plan.count = 10;   // 6 * 8 + 1 are needed
        o = t.moe_plan(dev, dev.queue(), a);
        CHECK(!o.ok && has(o.why, "plan"));
        dev.free(sids.buf);
        dev.free(splan.buf);
    }
    dev.free(stypes.buf);
    return finish("vulkan_plan_test");
}
