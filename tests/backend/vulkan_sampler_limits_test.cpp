// tests/backend/vulkan_sampler_limits_test.cpp - the sampler's rules at their limits: the device (backend/vulkan/shaders/sample.comp) and the host
// (backend/sampler_reference.cpp) against the rule in kernels/sampler.hpp, on rows whose values lie exactly on a limit.
//
// Each case names the tokens the rule keeps, and the expected pick is worked out from that list and from the draw (the test's own Philox, in
// philox_ref.hpp), never from the reference sampler. The cases are the ones a planted fault slips past: top_p's cumulative reaching the limit (two
// equal logits with top_p 0.5, and four equal logits with the same), min_p's ratio on the limit, top_a's threshold on the limit, typical_p's mass on
// the limit, and top_k's last kept token. Every case runs on the device and on the host.
#include "vulkan_test.hpp"
#include "philox_ref.hpp"

#include "basalt/backend/sampler_reference.hpp"

#include <cmath>
#include <vector>

using namespace vkt;

namespace {

constexpr int kSeeds = 20;
constexpr double kOnBoundary = 1e-6;   // how near a cumulative a draw may sit and the case does not say

/// A case: the row's logits, the settings, and the tokens the rule keeps (best first) with their shares (the rule's own arithmetic, in double).
struct Case {
    const char* name;
    std::vector<float> logits;
    SamplerParams p;
    std::vector<int> kept;      ///< the tokens the rule keeps, best first
    std::vector<double> share;  ///< their shares of the kept list, summing to 1
};

/// The cases: a row whose value lies exactly on the rule's limit, and the rule (kernels/sampler.hpp) that says what is kept.
std::vector<Case> cases() {
    std::vector<Case> v;
    SamplerParams plain;   // the narrow list of everything, sampled
    plain.top_k = 2;
    plain.top_p = 1.0f;
    plain.min_p = 0.0f;
    plain.temperature = 1.0f;

    // top_p: the cumulative that reaches top_p ends the list. Two equal logits, top_p 0.5: the first token's share is 0.5, it reaches the limit, and
    // the first token alone stays (whatever the seed).
    SamplerParams tp = plain;
    tp.top_p = 0.5f;
    v.push_back({"top_p 0.5, two equal logits, the narrow list", {0.0f, 0.0f}, tp, {0}, {1.0}});
    // the same on the wide list (no top_k: the whole row is sorted)
    SamplerParams tpw = plain;
    tpw.top_k = 0;
    tpw.top_p = 0.5f;
    v.push_back({"top_p 0.5, two equal logits, the wide list", {0.0f, 0.0f}, tpw, {0}, {1.0}});
    // and a longer one: four equal logits, top_p 0.5: the cumulative reaches the limit at the second token, so the first two stay
    SamplerParams tpl = plain;
    tpl.top_k = 4;
    tpl.top_p = 0.5f;
    v.push_back({"top_p 0.5, four equal logits, the narrow list", {0.0f, 0.0f, 0.0f, 0.0f}, tpl, {0, 1}, {0.5, 0.5}});

    // min_p: the header keeps the tokens with p >= min_p * p_max. Two equal logits and min_p 1.0: the second token's ratio is exactly 1.0, so it stays.
    SamplerParams mp = plain;
    mp.min_p = 1.0f;
    v.push_back({"min_p 1.0, two equal logits", {0.0f, 0.0f}, mp, {0, 1}, {0.5, 0.5}});
    // and the same on the wide list, whose min_p stage is a stage of its own
    SamplerParams mpw = plain;
    mpw.top_k = 0;
    mpw.min_p = 1.0f;
    v.push_back({"min_p 1.0, two equal logits, the wide list", {0.0f, 0.0f}, mpw, {0, 1}, {0.5, 0.5}});

    // top_a: the header keeps p >= top_a * p_max^2. Two equal logits (a share of 0.5 each) and top_a 2.0: the threshold is exactly 0.5, so the second stays.
    SamplerParams ta = plain;
    ta.top_a = 2.0f;
    v.push_back({"top_a 2.0, two equal logits", {0.0f, 0.0f}, ta, {0, 1}, {0.5, 0.5}});

    // typical_p: the header keeps the smallest shifted-score set holding this much mass, and the engine's stage (src/kernels/cuda/sampler_tail.cuh)
    // ends the set at the cumulative that passes typical_p. Two equal logits and typical_p 0.5: the first token's share is 0.5, it does not pass the
    // limit, so both tokens stay. (The header's "holding this much mass" reads as "at least", which the engine and both Vulkan sides do not do: a
    // difference of wording, reported and not repaired.)
    SamplerParams ty = plain;
    ty.typical_p = 0.5f;
    v.push_back({"typical_p 0.5, two equal logits", {0.0f, 0.0f}, ty, {0, 1}, {0.5, 0.5}});

    // top_k: the header keeps the top_k as given. Four logits, top_k 1: the first token alone; top_k 2: the first two, the second exactly on the limit.
    SamplerParams k1 = plain;
    k1.top_k = 1;
    v.push_back({"top_k 1 of four", {3.0f, 2.0f, 1.0f, 0.0f}, k1, {0}, {1.0}});
    SamplerParams k2 = plain;
    k2.top_k = 2;
    v.push_back({"top_k 2 of four", {3.0f, 2.0f, 1.0f, 0.0f}, k2, {0, 1}, {0.73105858, 0.26894142}});
    // and top_k 0: the header keeps every token, so the wide list is the whole row
    SamplerParams k0 = plain;
    k0.top_k = 0;
    v.push_back({"top_k 0 (the whole row), the wide list", {3.0f, 2.0f, 1.0f, 0.0f}, k0, {0, 1, 2, 3}, {0.64391426, 0.23688282, 0.08714432, 0.03205860}});
    return v;
}

/// The token a draw at `u` picks over the kept list: the first whose cumulative the draw reaches. False with *on_boundary when the draw sits on a
/// cumulative (then the float arithmetic of the device and of the host may differ, and the case does not say).
int rule_pick(const Case& c, float u, bool* on_boundary) {
    double cum = 0.0;
    for (size_t i = 0; i < c.kept.size(); ++i) {
        cum += c.share[i];
        if (std::fabs((double) u - cum) < kOnBoundary) {
            *on_boundary = true;
            return -1;
        }
        if ((double) u < cum) return c.kept[i];
    }
    *on_boundary = false;
    return c.kept.back();
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (!op_present(dev, dev.ops().sample != nullptr, "sample")) return finish("vulkan_sampler_limits_test");

    int checked = 0, on_boundary = 0, differ = 0;
    for (const Case& c : cases()) {
        for (int seed = 1; seed <= kSeeds; ++seed) {
            SamplerParams p = c.p;
            p.seed = (uint64_t) seed * 0x9E3779B97F4A7C15ull;
            p.counter = (uint64_t) seed * 1000;
            bool ok = true, ok2 = true;
            Span sl = upload_floats(dev, c.logits, &ok);
            Span so = upload_ints(dev, std::vector<int32_t>(1, -1), &ok2);
            Span none;
            none.dtype = Dtype::I32;
            const Outcome o = dev.ops().sample(dev, dev.queue(), {.logits = sl, .history = none, .out = so, .rows = 1, .n_vocab = (int) c.logits.size(), .n_history = 0, .params = p});
            CHECK_MSG(o.ok, "%s: the device refused: %s", c.name, o.why.c_str());
            const int device_pick = o.ok ? download_ints(dev, so)[0] : -2;
            dev.free(sl.buf);
            dev.free(so.buf);
            const int host_pick = basalt::backend::sample_reference(c.logits.data(), (int) c.logits.size(), nullptr, 0, p, 0);
            bool edge = false;
            const float u = philox_ref::uniform(p.seed, p.counter);
            const int want = rule_pick(c, u, &edge);
            if (edge) {
                ++on_boundary;
                continue;
            }
            ++checked;
            if (device_pick != host_pick) ++differ;
            CHECK_MSG(device_pick == want, "%s, seed %d: the device picked %d, the rule's %d (u %.9g)", c.name, seed, device_pick, want, u);
            CHECK_MSG(host_pick == want, "%s, seed %d: the host picked %d, the rule's %d (u %.9g)", c.name, seed, host_pick, want, u);
        }
    }
    CHECK_MSG(differ == 0, "%d draws the device and the host answered differently", differ);
    std::printf("limits: %d cases over %d seeds, %d draws checked, %d on a boundary, %d the device and the host answered differently\n", (int) cases().size(), kSeeds, checked, on_boundary, differ);
    return finish("vulkan_sampler_limits_test");
}
