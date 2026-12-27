// tests/models/qwen4exp/load/diag_tier_test.cpp - the common expert-tier flags on Qwen4: --diag-tier-vram N becomes N
// expert slots per layer (the profile capped to N per layer, --expert-cache N x layers), --diag-tier-frozen turns the
// adaptive swaps off, --diag-tier-ram is refused by name; and --dump-routing keeps the doorbell graph (host only).
#include "models/qwen4exp/load/diag_tier.hpp"
#include "models/qwen4exp/decode/verify/zero_doorbell.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::models::qwen4exp::generate;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static DiagTierAsk ask() {
    DiagTierAsk a;
    a.n_layers = 40;
    a.n_expert = 256;
    a.top_k = 8;
    a.have_profile = true;
    return a;
}

static bool says(const DiagTierPlan& p, const char* text) { return p.refused.find(text) != std::string::npos; }

// nothing asked: nothing changes
static void nothing_asked() {
    const DiagTierPlan p = plan_diag_tier(ask());
    check(p.refused.empty() && !p.cap && !p.freeze, "no tier flag: no cap, no freeze, no refusal");
}

// --diag-tier-vram 64 on 40 layers: 64 per layer, 2560 slots in all
static void the_vram_tier() {
    DiagTierAsk a = ask();
    a.vram = 64;
    const DiagTierPlan p = plan_diag_tier(a);
    check(p.refused.empty() && p.cap && p.per_layer == 64 && p.expert_cache == 64 * 40, "--diag-tier-vram 64: 64 a layer, 2560 slots");
    a.vram = 256;
    const DiagTierPlan all = plan_diag_tier(a);
    check(all.cap && all.expert_cache == 256 * 40, "--diag-tier-vram 256: every expert of every layer");
}

// the refusals, each by name
static void the_refusals() {
    DiagTierAsk a = ask();
    a.vram = 64;
    a.expert_cache = 1000;
    check(says(plan_diag_tier(a), "--expert-cache"), "--diag-tier-vram with --expert-cache N is refused (one size, not two)");
    a.expert_cache = -1;
    check(says(plan_diag_tier(a), "--expert-cache"), "--diag-tier-vram with --expert-cache auto is refused");
    a = ask();
    a.vram = 7;
    check(says(plan_diag_tier(a), "fewer than"), "fewer slots a layer than a token's experts is refused");
    a.vram = 257;
    check(says(plan_diag_tier(a), "more than"), "more slots a layer than the layer has experts is refused");
    a = ask();
    a.vram = 64;
    a.have_profile = false;
    check(says(plan_diag_tier(a), "--expert-profile"), "without an expert profile the per-layer order is unknown: refused");
    a = ask();
    a.vram = 64;
    a.cards = 2;
    check(says(plan_diag_tier(a), "one card"), "two cards: refused");
    a = ask();
    a.ram = 4;
    const DiagTierPlan r = plan_diag_tier(a);
    check(says(r, "--diag-tier-ram") && says(r, "--expert-cache"), "--diag-tier-ram is refused by name, pointing at --expert-cache");
}

// --diag-tier-frozen: the adaptive swaps off
static void the_frozen_tier() {
    DiagTierAsk a = ask();
    a.frozen = true;
    const DiagTierPlan p = plan_diag_tier(a);
    check(p.refused.empty() && p.freeze && !p.cap, "--diag-tier-frozen alone freezes and caps nothing");
}

// the profile capped to N a layer: rank order kept, each layer filled to exactly N
static void the_capped_profile() {
    std::vector<std::pair<int32_t, int32_t>> prof;
    for (int32_t e = 0; e < 6; ++e) prof.push_back({0, 5 - e});   // layer 0 ranks 5,4,3,2,1,0
    prof.push_back({1, 2});                                       // layer 1 ranks only expert 2
    for (int32_t e = 0; e < 6; ++e) prof.push_back({2, e});       // layer 2 ranks 0..5
    cap_profile_per_layer(prof, 3, 6, 3);
    check(prof.size() == 9, "3 layers x 3: 9 pairs");
    int per[3] = {0, 0, 0};
    std::set<std::pair<int32_t, int32_t>> seen;
    for (const auto& p : prof) { ++per[p.first]; seen.insert(p); }
    check(per[0] == 3 && per[1] == 3 && per[2] == 3, "every layer exactly 3");
    check(seen.size() == 9, "no pair twice");
    check(prof[0] == std::make_pair(0, 5) && prof[1] == std::make_pair(0, 4) && prof[2] == std::make_pair(0, 3),
          "a layer keeps its hottest pairs in rank order");
    check(seen.count({1, 2}) && seen.count({1, 0}) && seen.count({1, 1}), "a layer the profile ranks too few of is filled from expert 0 up");
    check(!seen.count({2, 3}), "a layer's pairs past N are dropped");
}

// --dump-routing keeps the doorbell graph, which rings the host pool that writes the trace
static void the_doorbell_graph() {
    check(zero_doorbell_graph(true, false, false), "every expert resident: the zero-doorbell graph");
    check(!zero_doorbell_graph(true, false, true), "every expert resident and the routing dumped: the doorbell graph");
    check(!zero_doorbell_graph(true, true, true), "--force-zero-doorbell with the routing dumped: the dump wins");
    check(zero_doorbell_graph(false, true, false), "--force-zero-doorbell alone forces it");
    check(!zero_doorbell_graph(false, false, false), "an expert out of VRAM: the doorbell graph");
}

int main() {
    nothing_asked();
    the_vram_tier();
    the_refusals();
    the_frozen_tier();
    the_capped_profile();
    the_doorbell_graph();
    std::printf("%s\n", failures == 0 ? "diag_tier_test: ok" : "diag_tier_test: FAILED");
    return failures == 0 ? 0 : 1;
}
