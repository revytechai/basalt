// tests/backend/sampler_reference_test.cpp - the host sampler's stages on lists small enough to work by hand. Each filter is shown by the
// set of tokens a few thousand draws reach: top_a, tfs and typical narrow the list, xtc drops the top token, the wide path (a top_k above
// 64, or none) keeps the whole sorted list and agrees with the narrow one where both apply.
#include "basalt/backend/sampler_reference.hpp"

#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static constexpr int kDraws = 3000;

static std::set<int> reached(const std::vector<float>& logits, SamplerParams p) {
    std::set<int> seen;
    for (int r = 0; r < kDraws; ++r) {
        p.counter = 0;
        seen.insert(sample_reference(logits.data(), (int) logits.size(), nullptr, 0, p, (uint64_t) r));
    }
    return seen;
}

static SamplerParams plain() {
    SamplerParams p;
    p.top_k = 6;
    p.top_p = 1.0f;
    p.temperature = 1.0f;
    p.seed = 99;
    return p;
}

static std::string show(const std::set<int>& s) {
    std::string t = "{";
    for (int v : s) t += (t.size() > 1 ? "," : "") + std::to_string(v);
    return t + "}";
}

int main() {
    // probabilities of this list at temperature 1: .459 .2785 .1689 .0621 .0229 .0084
    const std::vector<float> list = {3.0f, 2.5f, 2.0f, 1.0f, 0.0f, -1.0f};
    CHECK(reached(list, plain()) == (std::set<int>{0, 1, 2, 3, 4, 5}));
    {   SamplerParams p = plain(); p.top_a = 0.3f;   // threshold .3 * .459^2 = .0632: the first three
        CHECK(reached(list, p) == (std::set<int>{0, 1, 2})); }
    {   SamplerParams p = plain(); p.tfs_z = 0.5f;   // the second-derivative mass passes .5 at the third entry
        const std::set<int> got = reached(list, p);
        if (got != std::set<int>{0, 1}) { std::printf("FAIL tfs: %s\n", show(got).c_str()); ++g_fail; } }
    {   SamplerParams p = plain(); p.typical_p = 0.2f;   // the token nearest the entropy alone holds .2 of the mass
        CHECK(reached(list, p) == (std::set<int>{1})); }
    {   SamplerParams p = plain(); p.xtc_prob = 1.0f; p.xtc_thresh = 0.2f;   // always drop the tokens above .2 but the least likely of them
        CHECK(reached(list, p) == (std::set<int>{1, 2, 3, 4, 5})); }
    {   SamplerParams p = plain(); p.xtc_prob = 0.0f;
        CHECK(reached(list, p).count(0) == 1); }   // xtc off: the top token is drawn
    {   SamplerParams p = plain(); p.top_p = 0.7f;   // .459 + .2785 = .7375 >= .7: two tokens
        CHECK(reached(list, p) == (std::set<int>{0, 1})); }
    {   SamplerParams p = plain(); p.min_p = 0.5f;   // within half of the best: p >= .2295: two tokens
        CHECK(reached(list, p) == (std::set<int>{0, 1})); }
    {   SamplerParams p = plain(); p.temperature = 0.0f;   // greedy
        CHECK(reached(list, p) == (std::set<int>{0})); }
    {   // smoothing and dynamic temperature change the odds, not the set; both leave the list's order
        SamplerParams p = plain(); p.smooth_factor = 0.4f; p.smooth_curve = 2.0f;
        CHECK(reached(list, p).size() >= 2);
        p = plain(); p.dyna_low = 0.5f; p.dyna_high = 1.5f;
        CHECK(reached(list, p).size() >= 2); }
    {   // the wide path (no top_k) over the same list reaches the same tokens as the narrow one, draw for draw
        SamplerParams narrow = plain(), wide = plain();
        wide.top_k = 0;
        int differ = 0;
        for (int r = 0; r < kDraws; ++r) differ += sample_reference(list.data(), 6, nullptr, 0, narrow, (uint64_t) r) != sample_reference(list.data(), 6, nullptr, 0, wide, (uint64_t) r);
        CHECK(differ == 0);
        wide.top_k = 100;   // above the vocabulary and above 64
        differ = 0;
        for (int r = 0; r < kDraws; ++r) differ += sample_reference(list.data(), 6, nullptr, 0, narrow, (uint64_t) r) != sample_reference(list.data(), 6, nullptr, 0, wide, (uint64_t) r);
        CHECK(differ == 0);
    }
    {   // the wide path refuses the list-scoped stages, with the reason
        SamplerParams wide = plain();
        wide.top_k = 0;
        wide.top_a = 0.1f;
        std::string why;
        CHECK(sample_reference(list.data(), 6, nullptr, 0, wide, 0, &why) == -1 && why.find("top_k 1 to 64") != std::string::npos);
    }
    {   // a NaN is never drawn while a number is left, whatever the length of the list
        const std::vector<float> holes = {std::nanf(""), 1.0f, std::nanf(""), 2.0f, std::nanf(""), 1.5f};
        for (const int top_k : {2, 3, 0}) {
            SamplerParams p = plain();
            p.top_k = top_k;
            p.top_p = 0.999f;
            for (const int token : reached(holes, p)) CHECK(token == 1 || token == 3 || token == 5);
        }
        std::string none;
        CHECK(sample_reference(std::vector<float>(4, std::nanf("")).data(), 4, nullptr, 0, plain(), 0, &none) == -1 && none == "no number among the logits");
    }
    {   // the greedy pick passes over a NaN too, and a row of them is refused
        SamplerParams p = plain();
        p.temperature = 0.0f;
        const std::vector<float> first_is_none = {std::nanf(""), 1.0f};
        CHECK(sample_reference(first_is_none.data(), 2, nullptr, 0, p, 0) == 1);
        CHECK(sample_reference(std::vector<float>(3, std::nanf("")).data(), 3, nullptr, 0, p, 0) == -1);
    }
    {   // a filter that asks for no least number of tokens leaves one
        SamplerParams p = plain();
        p.min_keep = 0;
        p.tfs_z = 0.1f;
        const std::vector<float> steep = {std::log(0.9f), std::log(0.09f), std::log(0.01f)};
        CHECK(reached(steep, p) == (std::set<int>{0}));
        p.tfs_z = 1.0f;
        p.top_a = 5.0f;
        CHECK(reached(steep, p) == (std::set<int>{0}));
    }
    {   // a probability that is 0 in f32 has no entropy: the dynamic temperature stays a number, and the token is not drawn
        SamplerParams p = plain();
        p.dyna_low = 0.5f;
        p.dyna_high = 1.5f;
        const std::vector<float> far = {0.0f, -1000.0f};
        CHECK(reached(far, p) == (std::set<int>{0}));
        p.dyna_low = p.dyna_high = 0.0f;
        p.typical_p = 0.9f;
        CHECK(reached(far, p) == (std::set<int>{0}));
    }
    {   // what cannot be read is refused, not read
        SamplerParams p = plain();
        p.penalty_last_n = 4;
        std::string why;
        CHECK(sample_reference(list.data(), 6, nullptr, 3, p, 0, &why) == -1 && why.find("history") != std::string::npos);
        p.min_keep = -1;
        p.top_a = 0.1f;
        CHECK(sample_reference(list.data(), 6, nullptr, 0, p, 0, &why) == -1 && why.find("min_keep") != std::string::npos);
    }
    if (g_fail == 0) std::printf("sampler_reference_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
