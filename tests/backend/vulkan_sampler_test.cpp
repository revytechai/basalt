// tests/backend/vulkan_sampler_test.cpp - the device sampler against the host reference (basalt/backend/sampler_reference.hpp).
//
// The stages are the engine's chain in its order: penalties, top_k, top_p, min_p, temperature, the pick. The pick is a draw of the
// counter-based Philox 4x32-10 stream at (seed, counter + row), integer-only, so a seed names a token on the host and on the device.
// Checked: the Philox stream itself; the token of every draw equal to the reference's over many seeds and five settings (and a
// vocabulary of 262,144); ties going to the lowest index; the refusals; and the distribution of fixed settings over 10,000 draws
// within a named chi-square bound.
#include "vulkan_test.hpp"

#include "basalt/backend/sampler_reference.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr int kVocab = 4096, kBigVocab = 262144, kRows = 500, kSeeds = 20, kHistory = 64;
static constexpr int kDraws = 10000;
static constexpr size_t kWideBoundary = 2;   // see Setting::boundary: of 10,000 draws over lists of hundreds to thousands of terms
// the chi-square critical values at p = 0.001 for 1..10 degrees of freedom: a correct sampler exceeds them one run in a thousand
static constexpr double kChiSquareP001[] = {0.0, 10.83, 13.82, 16.27, 18.47, 20.52, 22.46, 24.32, 26.12, 27.88, 29.59};

// logits are uniform in +-spread, or steep (spread * u^8, so the top of the list falls away quickly and the tail filters have something to cut)
// `boundary`: draws allowed to land on the neighbour of the reference's token. A pick sits within one float rounding of a cumulative
// boundary now and then, and the exp of a shader and of libm differ in the last bit; over a list of hundreds of terms the running
// sums differ by that much, so one draw in some thousands may fall on the other side. The narrow paths (lists of 64) show none.
struct Setting { const char* name; SamplerParams p; int n_history; float spread = 6.0f; bool steep = false; size_t boundary = 0; };

static std::vector<Setting> settings() {
    std::vector<Setting> v;
    SamplerParams a;   // the usual: everything on
    a.top_k = 40; a.top_p = 0.9f; a.min_p = 0.02f; a.temperature = 0.8f; a.penalty_last_n = 32; a.penalty_repeat = 1.3f; a.penalty_freq = 0.1f; a.penalty_present = 0.1f;
    v.push_back({"top_k 40, top_p 0.9, min_p 0.02, T 0.8, all penalties", a, kHistory});
    SamplerParams g = a; g.temperature = 0.0f;
    v.push_back({"greedy with penalties", g, kHistory});
    SamplerParams k1 = a; k1.top_k = 1;
    v.push_back({"top_k 1", k1, kHistory});
    SamplerParams d; d.top_k = 64; d.top_p = 1.0f; d.min_p = 0.0f; d.temperature = 1.5f;
    v.push_back({"top_k 64, no top_p or min_p, T 1.5", d, 0});
    SamplerParams m = a; m.top_k = 8; m.top_p = 0.5f; m.min_p = 0.1f; m.min_keep = 2; m.temperature = 0.6f;
    v.push_back({"top_k 8, top_p 0.5, min_p 0.1, min_keep 2, T 0.6", m, kHistory});
    // the list-scoped filters of the narrow path, each alone on steep logits, then all together
    SamplerParams h; h.top_k = 40; h.top_p = 1.0f; h.temperature = 1.0f; h.top_a = 1.0f;
    v.push_back({"top_a 1.0", h, 0, 120.0f, true});
    SamplerParams t; t.top_k = 40; t.top_p = 1.0f; t.temperature = 1.0f; t.tfs_z = 0.6f;
    v.push_back({"tfs 0.6", t, 0, 120.0f, true});
    SamplerParams ty; ty.top_k = 40; ty.top_p = 1.0f; ty.temperature = 1.0f; ty.typical_p = 0.4f;
    v.push_back({"typical 0.4", ty, 0, 120.0f, true});
    SamplerParams x; x.top_k = 40; x.top_p = 1.0f; x.temperature = 1.0f; x.xtc_prob = 0.7f; x.xtc_thresh = 0.1f;
    v.push_back({"xtc 0.7 at 0.1", x, 0, 120.0f, true});
    SamplerParams dy; dy.top_k = 40; dy.top_p = 0.95f; dy.temperature = 0.9f; dy.dyna_low = 0.5f; dy.dyna_high = 1.5f; dy.dyna_exp = 1.2f; dy.smooth_factor = 0.3f; dy.smooth_curve = 1.5f;
    v.push_back({"dynamic temperature and smoothing", dy, 0, 120.0f, true});
    SamplerParams all = a; all.top_k = 50; all.top_a = 0.3f; all.tfs_z = 0.8f; all.typical_p = 0.9f; all.top_p = 0.9f; all.min_p = 0.02f; all.xtc_prob = 0.3f; all.xtc_thresh = 0.15f;
    all.dyna_low = 0.6f; all.dyna_high = 1.2f; all.smooth_factor = 0.2f; all.smooth_curve = 1.3f;
    v.push_back({"every stage together", all, kHistory, 120.0f, true});
    // the wide path: a top_k above 64, or none, by the sort over the whole row
    SamplerParams w1; w1.top_k = 0; w1.top_p = 0.9f; w1.temperature = 0.8f;
    v.push_back({"wide: no top_k, top_p 0.9, T 0.8", w1, 0, 6.0f, false, kWideBoundary});
    SamplerParams w2; w2.top_k = 1000; w2.top_p = 0.95f; w2.min_p = 0.01f; w2.temperature = 1.1f; w2.penalty_last_n = 32; w2.penalty_repeat = 1.2f; w2.penalty_freq = 0.05f;
    v.push_back({"wide: top_k 1000, top_p, min_p, penalties", w2, kHistory, 6.0f, false, kWideBoundary});
    SamplerParams w3; w3.top_k = 100; w3.top_p = 1.0f; w3.min_p = 0.2f; w3.temperature = 1.0f;
    v.push_back({"wide: top_k 100, min_p 0.2 (steep)", w3, 0, 120.0f, true, kWideBoundary});
    SamplerParams f; f.top_k = 40; f.top_p = 1.0f; f.min_p = 0.3f; f.temperature = 1.0f;   // min_p is the only cut
    v.push_back({"top_k 40, min_p 0.3 alone, T 1 (wide logits)", f, 0, 100.0f});
    return v;
}

static int host_token(const std::vector<float>& logits, int n, const std::vector<int32_t>& hist, int nh, const SamplerParams& p, uint64_t row) {
    return basalt::backend::sample_reference(logits.data() + (size_t) row * n, n, hist.data(), nh, p, row);
}

static std::vector<float> steep_or_uniform(size_t n, const Setting& s, uint32_t seed) {
    if (!s.steep) return random_floats(n, -s.spread, s.spread, seed);
    std::vector<float> v = random_floats(n, 0.0f, 1.0f, seed);
    for (float& u : v) { float u8 = u * u; u8 = u8 * u8; u8 = u8 * u8; u = s.spread * u8; }
    return v;
}

static void philox_stream() {
    using basalt::backend::philox_uniform;
    double sum = 0;
    int bad_range = 0;
    for (uint64_t i = 0; i < 100000; ++i) {
        const float u = philox_uniform(0xDEADBEEFCAFEull, i);
        bad_range += !(u >= 0.0f && u < 1.0f);
        sum += u;
    }
    CHECK(bad_range == 0);
    CHECK_MSG(std::fabs(sum / 100000 - 0.5) < 0.005, "the Philox mean is %.4f", sum / 100000);
    CHECK(philox_uniform(1, 2) == philox_uniform(1, 2));
    CHECK(philox_uniform(1, 2) != philox_uniform(2, 1) && philox_uniform(1, 2) != philox_uniform(1, 3) && philox_uniform(1, 2, 1) != philox_uniform(1, 2, 0));
    CHECK(philox_uniform(1ull << 40, 0) != philox_uniform(0, 0) && philox_uniform(0, 1ull << 40) != philox_uniform(0, 0));   // all 64 bits count
    std::printf("philox: mean %.4f over 100000 draws, in [0,1), seed and counter use all 64 bits\n", sum / 100000);
}

// the same tokens as the reference, over seeds, settings and rows of random logits
static void settings_against_reference(VulkanDevice& dev) {
    for (const Setting& s : settings()) {
        size_t compared = 0, differ = 0;
        for (int seed = 1; seed <= kSeeds; ++seed) {
            std::vector<float> logits = steep_or_uniform((size_t) kRows * kVocab, s, 1000 + seed);
            std::vector<int32_t> hist(kHistory);
            for (int32_t& h : hist) h = (int32_t) ((seed * 7919 + (&h - hist.data()) * 104729) % kVocab);
            SamplerParams p = s.p;
            p.seed = (uint64_t) seed * 0x9E3779B97F4A7C15ull;
            p.counter = (uint64_t) seed * 1000;
            bool ok = true, ok2 = true, ok3 = true;
            Span sl = upload_floats(dev, logits, &ok), sh = upload_ints(dev, hist, &ok2), so = upload_ints(dev, std::vector<int32_t>(kRows, -1), &ok3);
            CHECK(ok && ok2 && ok3);
            const Outcome o = dev.ops().sample(dev, dev.queue(), {.logits = sl, .history = sh, .out = so, .rows = kRows, .n_vocab = kVocab, .n_history = s.n_history, .params = p});
            CHECK_MSG(o.ok, "sample (%s): %s", s.name, o.why.c_str());
            if (!o.ok) { dev.free(sl.buf); dev.free(sh.buf); dev.free(so.buf); break; }
            const std::vector<int32_t> got = download_ints(dev, so);
            for (int r = 0; r < kRows; ++r) {
                ++compared;
                const int want = host_token(logits, kVocab, hist, s.n_history, p, r);
                if (got[r] != want) {
                    ++differ;
                    std::printf("  differs: seed %d row %d: device %d host %d (u %.9g)\n", seed, r, got[r], want, basalt::backend::philox_uniform(p.seed, p.counter + r));
                }
            }
            for (Span* x : {&sl, &sh, &so}) dev.free(x->buf);
        }
        CHECK_MSG(differ <= s.boundary, "%s: %zu of %zu tokens differ from the reference (at most %zu are a boundary draw)", s.name, differ, compared, s.boundary);
        std::printf("sample [%s]: %zu draws over %d seeds, %zu differ from the reference\n", s.name, compared, kSeeds, differ);
    }
}

// the device's sample of `rows` rows of the logits with no history: the uploaded logits and the output ids stay with the caller
static Outcome sample_rows(VulkanDevice& dev, const std::vector<float>& logits, int rows, int n_vocab, const SamplerParams& p, Span& sl, Span& so) {
    bool ok = true, ok2 = true;
    sl = upload_floats(dev, logits, &ok);
    so = upload_ints(dev, std::vector<int32_t>(rows, -1), &ok2);
    Span none;
    none.dtype = Dtype::I32;
    return dev.ops().sample(dev, dev.queue(), {.logits = sl, .history = none, .out = so, .rows = rows, .n_vocab = n_vocab, .n_history = 0, .params = p});
}

// ties: logits from a tiny integer set, so most are equal, and the order must be the lowest index first
static void ties_lowest_index(VulkanDevice& dev) {
    std::vector<float> logits((size_t) kRows * kVocab);
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = (float) ((i * 2654435761u >> 7) % 5);
    SamplerParams p;
    p.top_k = 16; p.top_p = 1.0f; p.temperature = 1.0f; p.seed = 77;
    Span sl, so;
    const Outcome o = sample_rows(dev, logits, kRows, kVocab, p, sl, so);
    CHECK_MSG(o.ok, "sample with ties: %s", o.why.c_str());
    size_t differ = 0;
    if (o.ok) {
        const std::vector<int32_t> got = download_ints(dev, so);
        for (int r = 0; r < kRows; ++r) differ += got[r] != host_token(logits, kVocab, {}, 0, p, r);
    }
    CHECK_MSG(differ == 0, "ties: %zu tokens differ", differ);
    std::printf("sample with ties (5 distinct logits over %d): %zu of %d differ\n", kVocab, differ, kRows);
    dev.free(sl.buf); dev.free(so.buf);
}

// a vocabulary of 262,144, a few rows
static void big_vocabulary(VulkanDevice& dev) {
    const int rows = 4;
    std::vector<float> logits = random_floats((size_t) rows * kBigVocab, -6.0f, 6.0f, 5150);
    SamplerParams p = settings()[0].p;
    p.seed = 424242;
    std::vector<int32_t> hist(kHistory);
    for (int i = 0; i < kHistory; ++i) hist[i] = (i * 7919) % kBigVocab;
    bool ok = true, ok2 = true, ok3 = true;
    Span sl = upload_floats(dev, logits, &ok), sh = upload_ints(dev, hist, &ok2), so = upload_ints(dev, std::vector<int32_t>(rows, -1), &ok3);
    const Outcome o = dev.ops().sample(dev, dev.queue(), {.logits = sl, .history = sh, .out = so, .rows = rows, .n_vocab = kBigVocab, .n_history = kHistory, .params = p});
    CHECK_MSG(o.ok, "sample over %d: %s", kBigVocab, o.why.c_str());
    if (o.ok) {
        const std::vector<int32_t> got = download_ints(dev, so);
        for (int r = 0; r < rows; ++r) CHECK_MSG(got[r] == host_token(logits, kBigVocab, hist, kHistory, p, r), "row %d: device %d", r, got[r]);
        std::printf("sample over a vocabulary of %d: %d rows, tokens %d %d %d %d\n", kBigVocab, rows, got[0], got[1], got[2], got[3]);
    }
    for (Span* x : {&sl, &sh, &so}) dev.free(x->buf);
}

// a vocabulary of 262,144 on the wide path: the sort over the whole row
static void big_vocabulary_wide(VulkanDevice& dev) {
    const int rows = 3;
    std::vector<float> logits = random_floats((size_t) rows * kBigVocab, -6.0f, 6.0f, 777);
    SamplerParams p;
    p.top_k = 0; p.top_p = 0.5f; p.temperature = 0.9f; p.min_p = 0.001f; p.seed = 1234;
    Span sl, so;
    const Outcome o = sample_rows(dev, logits, rows, kBigVocab, p, sl, so);
    CHECK_MSG(o.ok, "wide sample over %d: %s", kBigVocab, o.why.c_str());
    if (o.ok) {
        const std::vector<int32_t> got = download_ints(dev, so);
        for (int r = 0; r < rows; ++r) CHECK_MSG(got[r] == host_token(logits, kBigVocab, {}, 0, p, r), "wide row %d: device %d", r, got[r]);
        std::printf("wide sample over a vocabulary of %d: %d rows, tokens %d %d %d\n", kBigVocab, rows, got[0], got[1], got[2]);
    }
    dev.free(sl.buf); dev.free(so.buf);
}

// what is refused, with the reason
// rows and settings at the edge: NaNs among the logits, a filter that would keep nothing, a probability that is 0 in f32. The device gives the reference's token; a row without
// a number is refused by the reference and gives token 0 on the device, as in the engine's sampler
static void edges(VulkanDevice& dev) {
    constexpr int kN = 100;
    const float none = std::nanf("");
    std::vector<float> far(kN, -1000.0f), holes(kN, none), empty(kN, none), lowest(kN, -std::numeric_limits<float>::max());
    far[7] = 0.0f;
    holes[3] = 1.0f; holes[50] = 2.0f; holes[99] = 1.5f;
    SamplerParams usual; usual.top_k = 40; usual.top_p = 0.9f; usual.temperature = 0.8f;
    SamplerParams greedy = usual; greedy.temperature = 0.0f;
    SamplerParams wide = usual; wide.top_k = 0;
    SamplerParams tfs = usual; tfs.tfs_z = 0.1f; tfs.min_keep = 0;
    SamplerParams top_a = usual; top_a.top_a = 5.0f; top_a.min_keep = 0;
    SamplerParams dynamic = usual; dynamic.dyna_low = 0.5f; dynamic.dyna_high = 1.5f;
    SamplerParams typical = usual; typical.typical_p = 0.9f;
    const struct { const char* name; const std::vector<float>* row; SamplerParams p; } cases[] = {
        {"NaNs, greedy", &holes, greedy}, {"NaNs, top_k 40", &holes, usual}, {"NaNs, wide", &holes, wide}, {"no number, greedy", &empty, greedy}, {"no number, top_k 40", &empty, usual},
        {"no number, wide", &empty, wide}, {"tfs that keeps nothing", &far, tfs}, {"top_a that keeps nothing", &far, top_a}, {"dynamic temperature over a 0", &far, dynamic},
        {"typical over a 0", &far, typical}, {"the lowest number, all equal", &lowest, usual}, {"dynamic temperature, fewer numbers than top_k", &holes, dynamic}};
    for (const auto& c : cases)
        for (uint64_t seed = 1; seed <= 20; ++seed) {
            SamplerParams p = c.p;
            p.seed = seed;
            Span sl, so;
            const Outcome o = sample_rows(dev, *c.row, 1, kN, p, sl, so);
            const int want = std::max(basalt::backend::sample_reference(c.row->data(), kN, nullptr, 0, p, 0), 0);
            const int got = o.ok ? download_ints(dev, so)[0] : -2;
            CHECK_MSG(got == want, "%s, seed %d: device %d, reference %d %s", c.name, (int) seed, got, want, o.why.c_str());
            dev.free(sl.buf);
            dev.free(so.buf);
        }
    std::printf("edges: %zu cases over 20 seeds\n", std::size(cases));
}

static void refusals(VulkanDevice& dev) {
    std::vector<float> logits(kVocab, 0.0f);
    bool ok = true;
    Span sl = upload_floats(dev, logits, &ok), so = upload_ints(dev, {0}, &ok);
    Span none;
    none.dtype = Dtype::I32;
    SamplerParams p;
    // the list-scoped stages need the narrow path: with no top_k, or one above 64, they are refused and the reason names the limit
    for (int k : {0, 65}) {
        p.top_k = k;
        p.top_a = 0.1f;
        const Outcome o = dev.ops().sample(dev, dev.queue(), {.logits = sl, .history = none, .out = so, .rows = 1, .n_vocab = kVocab, .n_history = 0, .params = p});
        CHECK_MSG(!o.ok && has(o.why, "top_k 1 to 64"), "top_k %d with top_a: %s", k, o.why.c_str());
    }
    p.top_k = 40;
    p.top_a = 0.0f;
    p.min_keep = 0;
    CHECK(dev.ops().sample(dev, dev.queue(), {.logits = sl, .history = none, .out = so, .rows = 1, .n_vocab = kVocab, .n_history = 0, .params = p}).ok);   // min_keep 0 is taken as 1
    dev.free(sl.buf); dev.free(so.buf);
}

// the distribution of fixed settings over 10,000 draws: the same logits in every row, the draws at counters 0..9999
struct Dist { const char* name; SamplerParams p; };

// the kept list of one setting over `base` and its probabilities, in double, by the same stages
struct Kept {
    std::vector<int> order;
    int keep;
    std::vector<double> prob;
    double mass;
};

static Kept kept_list(const Dist& d, const std::vector<float>& base) {
    std::vector<int> order(16);
    for (int i = 0; i < 16; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return base[a] > base[b] || (base[a] == base[b] && a < b); });
    const int k = d.p.top_k;
    std::vector<double> e(k);
    double total = 0;
    for (int i = 0; i < k; ++i) { e[i] = std::exp((double) base[order[i]] - base[order[0]]); total += e[i]; }
    int keep = k;
    double cum = 0;
    if (d.p.top_p < 1.0f) for (int i = 0; i < k; ++i) { cum += e[i] / total; if (cum >= d.p.top_p) { keep = i + 1; break; } }
    if (d.p.min_p > 0.0f) { int m = 1; while (m < keep && e[m] >= d.p.min_p * e[0]) ++m; keep = m; }
    std::vector<double> prob(keep);
    double mass = 0;
    for (int i = 0; i < keep; ++i) { prob[i] = std::exp(((double) base[order[i]] - base[order[0]]) / d.p.temperature); mass += prob[i]; }
    return {order, keep, prob, mass};
}

// the chi-square of the drawn tokens against the kept list; `outside` counts draws that landed outside it
static double chi_square(const Kept& kl, const std::vector<int32_t>& got, int& outside) {
    const std::vector<int>& order = kl.order;
    const int keep = kl.keep;
    const std::vector<double>& prob = kl.prob;
    const double mass = kl.mass;
    std::vector<int> count(16, 0);
    for (int t : got) if (t >= 0 && t < 16) ++count[t];
    double chi2 = 0;
    outside = 0;
    for (int v = 0; v < 16; ++v) {
        int pos = -1;
        for (int i = 0; i < keep; ++i) if (order[i] == v) pos = i;
        if (pos < 0) { outside += count[v]; continue; }
        const double expect = kDraws * prob[pos] / mass;
        chi2 += (count[v] - expect) * (count[v] - expect) / expect;
    }
    return chi2;
}

static void distribution_case(VulkanDevice& dev, const Dist& d, const std::vector<float>& base) {
    std::vector<float> logits((size_t) kDraws * 16);
    for (int r = 0; r < kDraws; ++r) std::copy(base.begin(), base.end(), logits.begin() + (size_t) r * 16);
    Span sl, so;
    const Outcome o = sample_rows(dev, logits, kDraws, 16, d.p, sl, so);
    CHECK_MSG(o.ok, "distribution (%s): %s", d.name, o.why.c_str());
    if (!o.ok) return;
    const std::vector<int32_t> got = download_ints(dev, so);
    const Kept kl = kept_list(d, base);
    const int keep = kl.keep;
    int outside = 0;
    const double chi2 = chi_square(kl, got, outside);
    const int df = keep - 1;
    CHECK_MSG(outside == 0, "%s: %d draws outside the kept tokens", d.name, outside);
    CHECK_MSG(df >= 1 && df <= 10 && chi2 <= kChiSquareP001[df], "%s: chi-square %.2f over %d degrees of freedom exceeds %.2f", d.name, chi2, df, kChiSquareP001[std::min(df, 10)]);
    std::printf("distribution [%s]: %d draws, %d tokens kept, chi-square %.2f over %d degrees of freedom (bound %.2f at p = 0.001)\n", d.name, kDraws, keep, chi2, df,
                kChiSquareP001[std::min(std::max(df, 1), 10)]);
    dev.free(sl.buf); dev.free(so.buf);
}

static void distributions(VulkanDevice& dev) {
    SamplerParams d1; d1.top_k = 8; d1.top_p = 1.0f; d1.min_p = 0.0f; d1.temperature = 1.0f; d1.seed = 2026;
    SamplerParams d2; d2.top_k = 8; d2.top_p = 0.8f; d2.min_p = 0.05f; d2.temperature = 0.7f; d2.seed = 31337;
    const Dist dists[] = {{"top_k 8, T 1", d1}, {"top_k 8, top_p 0.8, min_p 0.05, T 0.7", d2}};
    const std::vector<float> base = random_floats(16, -2.0f, 2.0f, 99);
    for (const Dist& d : dists) distribution_case(dev, d, base);
}

int main() {
    philox_stream();
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (!op_present(dev, dev.ops().sample != nullptr, "sample")) return finish("vulkan_sampler_test");
    settings_against_reference(dev);
    ties_lowest_index(dev);
    big_vocabulary(dev);
    big_vocabulary_wide(dev);
    edges(dev);
    refusals(dev);
    distributions(dev);
    return finish("vulkan_sampler_test");
}
