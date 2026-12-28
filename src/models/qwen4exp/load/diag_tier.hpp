#pragma once
// The common expert-tier flags on this model.  Its experts on the card are one expert cache filled in the profile's
// rank order (--expert-cache N truncates the ranked list), not the per-layer ExpertTier the other models use, so the
// flags are translated here:
//   --diag-tier-vram N   N slots a layer: the ranked list is capped to N pairs a layer (a layer the profile ranks too
//                        few of is filled from expert 0 up) and the cache is N x layers, so every layer holds exactly
//                        its N hottest experts on the card and computes the rest from the host copy;
//   --diag-tier-frozen   the adaptive swaps off (--adapt-every 0, --adapt-swaps 0, no peer swaps): the placement of
//                        the load is the placement of the run;
//   --diag-tier-ram N    refused: the host copy is not a tier sized per layer here (--expert-cache sizes the card).

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::generate {

/// What the command line asked, and what the model is.
struct DiagTierAsk {
    int vram = -1;            ///< --diag-tier-vram (-1: not given)
    int ram = -1;             ///< --diag-tier-ram (-1: not given)
    bool frozen = false;      ///< --diag-tier-frozen
    int expert_cache = 0;     ///< --expert-cache as given (0: not given; -1: auto)
    int64_t n_layers = 0, n_expert = 0;
    int top_k = 0;            ///< the routed experts of a token
    bool have_profile = false;
    int cards = 1;            ///< the cards the run uses (a peer or a layer split counts as two)
};

/// What the start does with it: a refusal, or the cache size and the freeze.
struct DiagTierPlan {
    std::string refused;      ///< non-empty: the start ends with this
    bool cap = false;         ///< cap the profile to per_layer a layer and size the cache to expert_cache
    int per_layer = 0;
    int expert_cache = 0;
    bool freeze = false;      ///< turn the adaptive swaps off
};

inline DiagTierPlan plan_diag_tier(const DiagTierAsk& a) {
    DiagTierPlan p;
    if (a.ram >= 0) {
        p.refused = "--diag-tier-ram is not taken by this model: the experts off the card run from the host copy, which "
                    "is not a tier sized per layer; --expert-cache N (or --diag-tier-vram N a layer) sizes the card";
        return p;
    }
    p.freeze = a.frozen;
    if (a.vram < 0) return p;
    if (a.expert_cache != 0) {
        p.refused = "--diag-tier-vram N and --expert-cache both size the expert cache: give one (--diag-tier-vram N "
                    "is --expert-cache N x layers, N a layer)";
        return p;
    }
    if (a.cards > 1) {
        p.refused = "--diag-tier-vram is for one card on this model (a peer or a layer split places its own experts)";
        return p;
    }
    if (!a.have_profile) {
        p.refused = "--diag-tier-vram takes each layer's hottest experts in the order of the expert profile: give "
                    "--expert-profile";
        return p;
    }
    if (a.vram < a.top_k) {
        p.refused = "--diag-tier-vram " + std::to_string(a.vram) + " is fewer than the " + std::to_string(a.top_k) +
                    " experts a token routes a layer";
        return p;
    }
    if ((int64_t) a.vram > a.n_expert) {
        p.refused = "--diag-tier-vram " + std::to_string(a.vram) + " is more than the " + std::to_string(a.n_expert) +
                    " experts a layer has";
        return p;
    }
    p.cap = true;
    p.per_layer = a.vram;
    p.expert_cache = (int) ((int64_t) a.vram * a.n_layers);
    return p;
}

/// The ranked (layer, expert) list capped to `per_layer` pairs a layer, in rank order; a layer the list ranks fewer
/// than `per_layer` of is filled from expert 0 up, after the ranked pairs.  Pairs outside the model are dropped.
inline void cap_profile_per_layer(std::vector<std::pair<int32_t, int32_t>>& profile, int64_t n_layers, int64_t n_expert,
                                  int per_layer) {
    std::vector<int64_t> count((size_t) std::max<int64_t>(n_layers, 0), 0);
    std::vector<uint8_t> kept((size_t) std::max<int64_t>(n_layers * n_expert, 0), 0);
    std::vector<std::pair<int32_t, int32_t>> out;
    out.reserve((size_t) std::max<int64_t>(n_layers * per_layer, 0));
    for (const auto& pr : profile) {
        const int64_t l = pr.first, e = pr.second;
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) continue;
        uint8_t& k = kept[(size_t) (l * n_expert + e)];
        if (k != 0 || count[(size_t) l] >= per_layer) continue;
        k = 1;
        ++count[(size_t) l];
        out.push_back(pr);
    }
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t e = 0; e < n_expert && count[(size_t) l] < per_layer; ++e) {
            uint8_t& k = kept[(size_t) (l * n_expert + e)];
            if (k != 0) continue;
            k = 1;
            ++count[(size_t) l];
            out.emplace_back((int32_t) l, (int32_t) e);
        }
    profile.swap(out);
}

}  // namespace basalt::models::qwen4exp::generate
