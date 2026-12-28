// tests/offload/predictor_test.cpp - the offload layer's next-layer prediction and the file prefetch it drives (predictor.hpp), host only.
//
//   predictor_test                 every case
//   predictor_test chance_gate     the falsifier: the hit-rate floor applied to a predictor at chance; it must FAIL (the ctest entry
//                                  predictor_chance_gate_test expects that)
//   predictor_test score_bench     the scorers' time at Qwen4's size (not a ctest entry)
//   predictor_test bench_file <path> [direct|buffered]   the same two readers on regions of an existing large file (cold reads); a file too small for the experts it names is refused with a nonzero status
//   predictor_test bench <dir> [direct|buffered]   the prefetch on a pack file written in <dir>: direct and buffered reads (not a ctest entry)
//
// The synthetic model: routers of n_expert rows per layer, and per token a stream of layer inputs x_0, x_1, ... with x_(l+1) = a x_l +
// sqrt(1 - a^2) noise, so the next layer's routing is a known function of this layer's input and correlated with it (kStreamCorrelation).
// The truth is layer l's top k of the exact (double) logits of its router on x_l; the prediction is the 4-bit router of layer l on x_(l-1).
#include "basalt/offload/predictor.hpp"

#include "basalt/offload/expert_homes.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

using namespace basalt;
namespace off = basalt::offload;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define CHECK_MSG(c, ...)                                                                               \
    do {                                                                                                \
        if (!(c)) {                                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);                          \
            std::fprintf(stderr, __VA_ARGS__);                                                          \
            std::fprintf(stderr, "\n");                                                                 \
            ++g_fail;                                                                                   \
        }                                                                                               \
    } while (0)

namespace {

constexpr double kStreamCorrelation = 0.9;   // x_(l+1) = a x_l + sqrt(1 - a^2) noise

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
    double uniform() { return (next() + 1.0) / 2147483649.0; }
    double normal() {   // Box-Muller
        const double u = uniform(), v = uniform();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

struct Synth {
    int n_layers = 0, n_expert = 0, n_embd = 0, k = 0;
    std::vector<float> routers;   // [layer][expert][n_embd]
};

Synth make_synth(int n_layers, int n_expert, int n_embd, int k, uint64_t seed) {
    Synth m;
    m.n_layers = n_layers;
    m.n_expert = n_expert;
    m.n_embd = n_embd;
    m.k = k;
    Lcg r{seed};
    m.routers.resize((size_t) n_layers * n_expert * n_embd);
    for (float& v : m.routers) v = (float) r.normal();
    return m;
}

// per layer, n_tok rows: x_0 random, x_(l+1) = a x_l + sqrt(1 - a^2) n_l
std::vector<std::vector<float>> make_inputs(const Synth& m, double a, int n_tok, Lcg& r) {
    std::vector<std::vector<float>> x((size_t) m.n_layers, std::vector<float>((size_t) n_tok * m.n_embd));
    for (float& v : x[0]) v = (float) r.normal();
    const double b = std::sqrt(1.0 - a * a);
    for (int l = 1; l < m.n_layers; ++l)
        for (size_t i = 0; i < x[(size_t) l].size(); ++i) x[(size_t) l][i] = (float) (a * x[(size_t) l - 1][i] + b * r.normal());
    return x;
}

// the exact routing of layer l on row t of x: the top k of the double logits, ties by the lower index
std::vector<int> true_topk(const Synth& m, int l, const float* row) {
    std::vector<std::pair<double, int>> lg((size_t) m.n_expert);
    for (int e = 0; e < m.n_expert; ++e) {
        const float* w = &m.routers[((size_t) l * m.n_expert + e) * m.n_embd];
        double s = 0;
        for (int i = 0; i < m.n_embd; ++i) s += (double) w[i] * row[i];
        lg[(size_t) e] = {-s, e};
    }
    std::partial_sort(lg.begin(), lg.begin() + m.k, lg.end());
    std::vector<int> ids;
    for (int i = 0; i < m.k; ++i) ids.push_back(lg[(size_t) i].second);
    return ids;
}

off::RouterCopy copy_of(const Synth& m) { return off::make_router_copy(m.routers.data(), m.n_layers, m.n_expert, m.n_embd); }

// the recall of the first kPredictTop experts of the prediction of layer l from x_(l-1) against layer l's routing, over `calls` tokens
struct Rates { double recall = 0, precision = 0; int calls = 0; };
Rates stream_rates(const Synth& m, const off::Predictor& p, int calls, uint64_t seed) {
    Lcg r{seed};
    int64_t used = 0, routed = 0, named = 0;
    for (int c = 0; c < calls; ++c) {
        const auto x = make_inputs(m, kStreamCorrelation, 1, r);
        for (int l = 1; l < m.n_layers; ++l) {
            const std::vector<off::Predicted> ranked = p.predict(l, x[(size_t) l - 1].data(), 1);
            const std::vector<int> truth = true_topk(m, l, x[(size_t) l].data());
            std::set<int> top;
            for (size_t i = 0; i < ranked.size() && (int) i < off::kPredictTop; ++i) top.insert(ranked[i].expert);
            for (int e : truth) used += top.count(e);
            routed += (int64_t) truth.size();
            named += (int64_t) top.size();
        }
    }
    Rates out;
    out.calls = calls;
    out.recall = routed > 0 ? (double) used / (double) routed : 0.0;
    out.precision = named > 0 ? (double) used / (double) named : 0.0;
    return out;
}

// ----------------------------------------------------------------------------------------------------- 4-bit scoring

// the rule of cpu_warm.cpp:184-191 written out independently of the code under test: a block's 16 bytes
void expected_block(const float* v, uint8_t out[16], float& scale) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
    scale = amax / 7.0f;
    for (int i = 0; i < 16; ++i) {
        const long c0 = scale > 0 ? std::lrintf(v[i] / scale) : 0, c1 = scale > 0 ? std::lrintf(v[i + 16] / scale) : 0;
        out[i] = (uint8_t) ((std::clamp<long>(c0, -7, 7) + 8) | ((std::clamp<long>(c1, -7, 7) + 8) << 4));
    }
}

// the codes: bytes and scales equal the cpu_warm rule on a fixture of three experts of 64 values
void test_codes() {
    std::vector<float> rows(3 * 64);
    Lcg r{5};
    for (float& v : rows) v = (float) r.normal() * 3.0f;
    for (int i = 0; i < 32; ++i) rows[(size_t) 64 + i] = 0.0f;   // an all-zero block: scale 0, codes 8
    const off::RouterCopy rc = off::make_router_copy(rows.data(), 1, 3, 64);
    {
        off::RouterCopy no_scales = rc;
        no_scales.s.clear();
        CHECK(rc.ok() && !no_scales.ok());   // the scores read the scales too
    }
    CHECK(rc.ok() && rc.q.size() == 3 * 32 && rc.s.size() == 3 * 2);
    bool same = rc.ok();
    for (int e = 0; e < 3 && same; ++e)
        for (int b = 0; b < 2; ++b) {
            uint8_t want[16];
            float sc = 0;
            expected_block(&rows[(size_t) e * 64 + (size_t) b * 32], want, sc);
            same = same && std::memcmp(want, &rc.q[((size_t) e * 2 + b) * 16], 16) == 0 && rc.s[(size_t) e * 2 + b] == sc;
        }
    CHECK_MSG(same, "the 4-bit codes differ from cpu_warm's rule");
    CHECK(!off::make_router_copy(rows.data(), 1, 3, 48).ok());   // n_embd not a multiple of 32
}

// the scores against a double router, and the top-1 on constructed rows
void test_scores_vs_double() {
    const Synth m = make_synth(1, 128, 256, 8, 11);
    const off::RouterCopy rc = copy_of(m);
    Lcg r{12};
    const int rows = 16;
    std::vector<float> x((size_t) rows * m.n_embd), lg((size_t) rows * m.n_expert);
    for (float& v : x) v = (float) r.normal();
    off::score_router(rc, 0, x.data(), rows, lg.data());
    double err2 = 0, ref2 = 0;
    for (int t = 0; t < rows; ++t)
        for (int e = 0; e < m.n_expert; ++e) {
            double s = 0;
            for (int i = 0; i < m.n_embd; ++i) s += (double) m.routers[(size_t) e * m.n_embd + i] * x[(size_t) t * m.n_embd + i];
            const double d = lg[(size_t) t * m.n_expert + e] - s;
            err2 += d * d;
            ref2 += s * s;
        }
    const double rel = std::sqrt(err2 / std::max(ref2, 1e-30));
    CHECK_MSG(rel <= off::kRouter4BitRmsTol, "4-bit logits: rms error %.3g of the logits' rms > %.3g", rel, off::kRouter4BitRmsTol);
    std::printf("4-bit router scores: rms error %.3g of the logits' rms (bound %.3g)\n", rel, off::kRouter4BitRmsTol);
    // ten rows each built toward one expert: the exact argmax is that expert, and the 4-bit one agrees on at least 9 of 10
    int agree = 0, exact = 0;
    for (int t = 0; t < 10; ++t) {
        const int target = 7 + 11 * t;
        std::vector<float> row((size_t) m.n_embd);
        for (int i = 0; i < m.n_embd; ++i) row[(size_t) i] = 1.5f * m.routers[(size_t) target * m.n_embd + i] + (float) r.normal();
        std::vector<float> one((size_t) m.n_expert);
        off::score_router(rc, 0, row.data(), 1, one.data());
        const int top4 = (int) (std::max_element(one.begin(), one.end()) - one.begin());
        exact += true_topk(m, 0, row.data())[0] == target;
        agree += top4 == target;
    }
    CHECK_MSG(exact == 10 && agree >= 9, "constructed rows: exact top-1 %d of 10, 4-bit top-1 %d of 10", exact, agree);
    std::printf("4-bit router: top-1 right on %d of 10 constructed rows (exact: %d)\n", agree, exact);
}

// the ranking: weights summed over tokens, a skipped expert left out, ties to the lower index
void test_ranking() {
    // two tokens over 6 experts at k = 3: token 0 ranks e2 (5), e5 (3), e1 (1); token 1 ranks e5 (6), e2 (3), e4 (2)
    const float lg[12] = {0, 1, 5, 0, 0, 3,   /* token 1 */ 0, 0, 3, 0, 2, 6};
    const std::vector<off::Predicted> r = off::rank_experts(lg, 2, 6, 3);
    CHECK(r.size() == 4);
    const double s0 = 1.0 + std::exp(-2.0) + std::exp(-4.0), s1 = 1.0 + std::exp(-3.0) + std::exp(-4.0);
    const double w5 = std::exp(-2.0) / s0 + 1.0 / s1, w2 = 1.0 / s0 + std::exp(-3.0) / s1, w1 = std::exp(-4.0) / s0, w4 = std::exp(-4.0) / s1;
    if (r.size() == 4) {
        CHECK(r[0].expert == 5 && r[1].expert == 2 && r[2].expert == 4 && r[3].expert == 1);
        CHECK(std::fabs(r[0].weight - w5) < 1e-5 && std::fabs(r[1].weight - w2) < 1e-5 && std::fabs(r[2].weight - w4) < 1e-5 && std::fabs(r[3].weight - w1) < 1e-5);
    }
    const uint8_t skip[6] = {0, 0, 1, 0, 0, 0};
    const std::vector<off::Predicted> s2 = off::rank_experts(lg, 2, 6, 3, skip);
    bool has2 = false;
    for (const off::Predicted& p : s2) has2 = has2 || p.expert == 2;
    CHECK(!has2 && !s2.empty() && s2[0].expert == 5);
    // an exact tie: equal logits rank the lower index first
    const float tie[4] = {1, 1, 1, 0};
    const std::vector<off::Predicted> t = off::rank_experts(tie, 1, 4, 2);
    CHECK(t.size() == 2 && t[0].expert == 0 && t[1].expert == 1);
}

void test_scores() {
    test_codes();
    test_scores_vs_double();
    test_ranking();
}

// ---------------------------------------------------------------------------------------------------- the scorers' bits

// the contract written out in the test, independent of the code under test: ggml's NEON quantize_row_q8_1 and router_q4_dot_neon's order
void ref_scores(const off::RouterCopy& rc, int layer, const float* x, int n_tok, float* out) {
    const int nb = rc.n_embd / 32;
    for (int t = 0; t < n_tok; ++t) {
        std::vector<int> q((size_t) rc.n_embd);
        std::vector<float> d((size_t) nb);
        for (int b = 0; b < nb; ++b) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[(size_t) t * rc.n_embd + b * 32 + i]));
            const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
            d[(size_t) b] = kernels::f32_from_f16(kernels::f16_from_f32(dd));
            for (int i = 0; i < 32; ++i) q[(size_t) b * 32 + i] = (int) std::lrintf(x[(size_t) t * rc.n_embd + b * 32 + i] * id);
        }
        for (int e = 0; e < rc.n_expert; ++e) {
            float acc[4] = {0, 0, 0, 0};
            for (int b = 0; b < nb; ++b) {
                const size_t blk = ((size_t) layer * rc.n_expert + e) * nb + b;
                const uint8_t* w = &rc.q[blk * 16];
                const float sd = rc.s[blk] * d[(size_t) b];
                for (int j = 0; j < 4; ++j) {
                    int p = 0;
                    for (int i = 4 * j; i < 4 * j + 4; ++i) p += ((int) (w[i] & 15) - 8) * q[(size_t) b * 32 + i] + ((int) (w[i] >> 4) - 8) * q[(size_t) b * 32 + 16 + i];
                    acc[j] = std::fmaf((float) p, sd, acc[j]);
                }
            }
            out[(size_t) t * rc.n_expert + e] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        }
    }
}

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

void test_scorer_bits() {
    struct Shape { int n_expert, n_embd, n_tok; };
    int compared = 0;
    for (const Shape sh : {Shape{64, 256, 1}, Shape{256, 2048, 1}, Shape{128, 512, 3}, Shape{40, 256, 8}, Shape{40, 256, 11}}) {
        const Synth m = make_synth(2, sh.n_expert, sh.n_embd, 8, 41);
        const off::RouterCopy rc = copy_of(m);
        Lcg r{42};
        std::vector<float> x((size_t) sh.n_tok * sh.n_embd);
        for (float& v : x) v = (float) r.normal();
        // a row with an exact zero block and one with ties of the rounding (x / d a half), to hit the corners of the quantiser
        for (int i = 0; i < 32 && i < sh.n_embd; ++i) x[(size_t) i] = 0.0f;
        std::vector<float> want((size_t) sh.n_tok * sh.n_expert), sc(want.size(), -77.0f), ne(want.size(), -77.0f), dis(want.size(), -77.0f);
        ref_scores(rc, 1, x.data(), sh.n_tok, want.data());
        off::score_router_scalar(rc, 1, x.data(), sh.n_tok, sc.data());
        CHECK_MSG(same_bits(sc.data(), want.data(), want.size()), "scalar scorer differs from the contract (%d experts, %d wide, %d tokens)", sh.n_expert, sh.n_embd, sh.n_tok);
        off::score_router(rc, 1, x.data(), sh.n_tok, dis.data());
        CHECK_MSG(same_bits(dis.data(), want.data(), want.size()), "score_router differs from the contract (%d experts, %d wide, %d tokens)", sh.n_expert, sh.n_embd, sh.n_tok);
        if (off::score_router_neon_available()) {
            CHECK(off::score_router_neon(rc, 1, x.data(), sh.n_tok, ne.data()));
            CHECK_MSG(same_bits(ne.data(), want.data(), want.size()), "NEON scorer differs from the scalar one (%d experts, %d wide, %d tokens)", sh.n_expert, sh.n_embd, sh.n_tok);
            ++compared;
        }
    }
    // the layer index selects the layer, and the falsifier of the comparison: another layer's router gives other bits
    {
        const Synth m = make_synth(2, 64, 256, 8, 43);
        const off::RouterCopy rc = copy_of(m);
        Lcg r{44};
        std::vector<float> x(256), a(64), b(64);
        for (float& v : x) v = (float) r.normal();
        off::score_router(rc, 0, x.data(), 1, a.data());
        off::score_router(rc, 1, x.data(), 1, b.data());
        CHECK(!same_bits(a.data(), b.data(), 64));
    }
    if (off::score_router_neon_available()) std::printf("scorers: scalar, NEON and the contract agree bit for bit on %d shapes (1 to 11 tokens)\n", compared);
    else std::printf("scorers: scalar agrees with the contract bit for bit; no NEON scorer in this build (not an Arm64 build with the CPU kernels)\n");
}

// µs per token-layer at Qwen4's size, scalar and NEON (not a ctest entry)
void score_bench() {
    const Synth m = make_synth(1, 256, 2048, 8, 51);
    const off::RouterCopy rc = copy_of(m);
    Lcg r{52};
    std::vector<float> x((size_t) 8 * 2048), lg((size_t) 8 * 256);
    for (float& v : x) v = (float) r.normal();
    for (int ntok : {1, 8}) {
        for (int which = 0; which < 2; ++which) {
            if (which == 1 && !off::score_router_neon_available()) continue;
            const int iters = which == 0 ? 20 : 200;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                if (which == 0) off::score_router_scalar(rc, 0, x.data(), ntok, lg.data());
                else off::score_router_neon(rc, 0, x.data(), ntok, lg.data());
            }
            const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters / ntok;
            std::printf("score (256 experts x 2048): %s, %d token%s a call: %.1f us a token-layer\n", which == 0 ? "scalar" : "NEON  ", ntok, ntok > 1 ? "s" : " ", us);
        }
    }
}

// ------------------------------------------------------------------------------------------------------- hit rate

bool meets_floor(double recall) { return recall >= off::kPredictHitFloor; }

void test_hit_rate() {
    const Synth m = make_synth(4, 256, 256, 8, 21);
    const off::Predictor p(copy_of(m), off::kPredictMaxK);
    CHECK(p.ok());
    const Rates good = stream_rates(m, p, 60, 1);
    const double chance = (double) off::kPredictTop / m.n_expert;
    std::printf("hit rate on the correlated stream (a = %.2f): recall %.3f precision %.3f over %d tokens; chance recall %.3f, floor %.2f\n",
                kStreamCorrelation, good.recall, good.precision, good.calls, chance, off::kPredictHitFloor);
    CHECK_MSG(meets_floor(good.recall), "recall %.3f below the floor %.2f", good.recall, off::kPredictHitFloor);
    // the control: a predictor whose routers have nothing to do with the model's is at chance, within a named band, and the floor refuses it
    const Synth other = make_synth(4, 256, 256, 8, 999);
    const off::Predictor ctl(copy_of(other), off::kPredictMaxK);
    const Rates ch = stream_rates(m, ctl, 60, 1);
    std::printf("random control: recall %.3f (chance %.3f, band %.1f x)\n", ch.recall, chance, off::kPredictChanceBand);
    CHECK_MSG(ch.recall <= off::kPredictChanceBand * chance, "the control's recall %.3f is not within %.1f x chance %.3f", ch.recall, off::kPredictChanceBand, chance);
    CHECK_MSG(!meets_floor(ch.recall), "the hit-rate floor accepted a predictor at chance (recall %.3f)", ch.recall);
    CHECK(good.recall > 4.0 * ch.recall);
}

// the falsifier of the above: the floor applied to the chance predictor, as a result, not as a control. Must fail.
void chance_gate() {
    const Synth m = make_synth(4, 256, 256, 8, 21);
    const Synth other = make_synth(4, 256, 256, 8, 999);
    const off::Predictor ctl(copy_of(other), off::kPredictMaxK);
    const Rates ch = stream_rates(m, ctl, 60, 1);
    std::printf("chance_gate: recall %.3f against the floor %.2f\n", ch.recall, off::kPredictHitFloor);
    CHECK_MSG(meets_floor(ch.recall), "a predictor at chance (recall %.3f) is below the floor %.2f, as it must be", ch.recall, off::kPredictHitFloor);
}

// ----------------------------------------------------------------------------------------------------------- prefetch

struct Pack {
    std::string path;
    off::FileLayout layout;
    int fd = -1;
    uint8_t byte(int l, int e, uint64_t i) const {   // the blob's bytes are a function of (layer, expert, position)
        uint64_t h = ((uint64_t) l * 1000 + (uint64_t) e) * 0x9E3779B97F4A7C15ull + i * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
        h *= 0x94D049BB133111EBull;
        return (uint8_t) (h >> 32);
    }
    bool matches(int l, int e, const uint8_t* p) const {
        const size_t k = (size_t) l * layout.n_expert + (size_t) e;
        for (uint64_t i = 0; i < layout.bytes[k]; ++i)
            if (p[i] != byte(l, e, i)) return false;
        return true;
    }
};

// a pack of n_layers x n_expert blobs of different sizes, unaligned in the file
bool make_pack(Pack& pk, const std::string& path, int n_layers, int n_expert, uint64_t base_bytes) {
    pk.path = path;
    pk.layout.n_layers = n_layers;
    pk.layout.n_expert = n_expert;
    uint64_t at = 100;   // a header, so no blob starts on a boundary
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::vector<uint8_t> hdr(100, 0x5A);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_expert; ++e) {
            const uint64_t bytes = base_bytes + 977 * (uint64_t) ((l * n_expert + e) % 13);
            pk.layout.offset.push_back(at);
            pk.layout.bytes.push_back(bytes);
            std::vector<uint8_t> blob(bytes);
            for (uint64_t i = 0; i < bytes; ++i) blob[i] = pk.byte(l, e, i);
            std::fwrite(blob.data(), 1, blob.size(), f);
            at += bytes;
        }
    std::fclose(f);
    pk.fd = platform::open_fd_utf8(path);
    return pk.fd >= 0;
}

constexpr int kPLayers = 3, kPExperts = 32, kPCard = 4, kPPlaces = 12;

off::Spec homes_spec(const Pack& pk) {
    off::Spec spec;
    spec.n_layers = kPLayers;
    spec.n_expert = kPExperts;
    spec.card_slots = kPCard;
    spec.homes = off::ExpertHomes::plan({kPExperts, kPCard, 8, -1});   // the card 4, RAM 8, the file 20
    spec.expert_bytes = pk.layout.bytes;
    return spec;
}

std::vector<off::Predicted> ranked_of(const std::vector<int>& experts) {
    std::vector<off::Predicted> r;
    float w = 1.0f;
    for (int e : experts) { r.push_back({e, w}); w *= 0.9f; }
    return r;
}

bool drain(off::Prefetcher& pf) {
    std::string err;
    for (int guard = 0; guard < 1000; ++guard) {
        if (!pf.settle(err)) return false;
        if (!pf.pump(err)) break;
    }
    return pf.settle(err);
}

// A. only file experts are read, within the budget, each blob byte for byte
void prefetch_file_experts(const Pack& pk, const off::ExpertHomes& homes) {
    off::Prefetcher pf(pk.layout, kPPlaces);
    std::string err;
    CHECK(pf.open(pk.path, pk.fd, err));
    const std::vector<int> named = {2, 20, 6, 21, 13, 18, 30, 22, 17, 25, 28, 14, 31, 12, 4, 5};   // card, file, RAM, file, file ...
    const int planned = pf.plan(homes, 1, ranked_of(named), /*budget=*/6);
    CHECK_MSG(planned == 6, "planned %d, want the budget 6", planned);
    CHECK(pf.counters().predicted == off::kPredictTop);
    CHECK(pf.counters().skipped_resident == 4);                 // 2 (card); 6, 4 and 5 (RAM)
    CHECK(pf.counters().skipped_budget > 0);
    CHECK(drain(pf));
    CHECK(pf.counters().issued == 6 && pf.reads().size() == 6);
    for (const auto& r : pf.reads()) CHECK_MSG(homes.where(r.first, r.second).where == off::Where::File, "a read for (%d, %d), which is not a file expert", r.first, r.second);
    for (const auto& r : pf.reads()) {
        const uint8_t* b = nullptr;
        CHECK(pf.find(r.first, r.second, b, err) == off::Prefetcher::State::Ready && b != nullptr && pk.matches(r.first, r.second, b));
    }
    for (int e : {2, 6, 4}) {   // the card's and RAM's experts were never read ahead
        const uint8_t* b = nullptr;
        CHECK(pf.find(1, e, b, err) == off::Prefetcher::State::None && b == nullptr);
    }
    // B. what is read ahead is not read again
    const int again = pf.plan(homes, 1, ranked_of(named), 6);
    CHECK_MSG(again <= 6 && pf.counters().issued == 6, "planned %d again", again);   // the 6 are still there; only the ones the budget left out are new
    std::printf("prefetch: planned 6 of the file experts of a 16-expert prediction, issued %lld reads, skipped %lld resident, %lld past the budget\n",
                (long long) pf.counters().issued, (long long) pf.counters().skipped_resident, (long long) pf.counters().skipped_budget);
}

// C. a wrong prediction costs bandwidth only: nothing stale is ever found, and a freed place serves its new expert's bytes
void prefetch_wrong_prediction(const Pack& pk, const off::ExpertHomes& homes) {
    off::Prefetcher pf(pk.layout, 6);
    std::string err;
    CHECK(pf.open(pk.path, pk.fd, err));
    const std::vector<int> wrong = {12, 13, 14, 15, 16, 17};
    CHECK(pf.plan(homes, 1, ranked_of(wrong), 6) == 6);
    CHECK(drain(pf));
    const int32_t truth[4] = {20, 21, 22, 23};   // none of them named
    pf.resolve(1, truth, 4);
    CHECK(pf.counters().used == 0 && pf.counters().unused == 6 && pf.counters().unpredicted == 4);
    for (int e : wrong) {
        const uint8_t* b = nullptr;
        CHECK_MSG(pf.find(1, e, b, err) == off::Prefetcher::State::None && b == nullptr, "a wrong prediction (1, %d) is still served", e);
    }
    for (int32_t e : truth) {
        const uint8_t* b = nullptr;
        CHECK(pf.find(1, e, b, err) == off::Prefetcher::State::None && b == nullptr);   // not read ahead: the caller reads it itself
    }
    CHECK(pf.counters().missed == 10);
    // the freed places now hold layer 2's experts, and each is the bytes of its own key
    CHECK(pf.plan(homes, 2, ranked_of({26, 27, 28, 29, 30, 31}), 6) == 6);
    CHECK(drain(pf));
    int right = 0;
    for (int e : {26, 27, 28, 29, 30, 31}) {
        const uint8_t* b = nullptr;
        right += pf.find(2, e, b, err) == off::Prefetcher::State::Ready && b != nullptr && pk.matches(2, e, b);
    }
    CHECK_MSG(right == 6, "%d of 6 re-used places serve their own expert's bytes", right);
    for (int e : wrong) {   // and the old keys stay empty
        const uint8_t* b = nullptr;
        CHECK(pf.find(1, e, b, err) == off::Prefetcher::State::None);
    }
    std::printf("a wrong prediction: 0 of 6 used, 6 places freed, none served for the wrong key, re-used places hold their new keys' bytes\n");
}

// D. cancellation when the true routing arrives: reads not yet started and not wanted are dropped; one in flight is dropped when it lands
void prefetch_cancellation(const Pack& pk, const off::ExpertHomes& homes) {
    off::Prefetcher pf(pk.layout, kPPlaces);
    std::string err;
    CHECK(pf.open(pk.path, pk.fd, err));
    CHECK(pf.plan(homes, 1, ranked_of({12, 13, 14, 15, 16, 17, 18, 19}), 8) == 8);
    CHECK(pf.pump(err));   // 12 and 13 are reading; 14..19 are planned
    CHECK(pf.counters().issued == 2);
    const int32_t truth[4] = {12, 14, 25, 26};
    pf.resolve(1, truth, 4);
    CHECK_MSG(pf.counters().cancelled == 5, "cancelled %lld, want 5 (15..19)", (long long) pf.counters().cancelled);   // 14 is wanted: its read stays planned
    CHECK(pf.counters().used == 2 && pf.counters().unused == 6 && pf.counters().unpredicted == 2);   // named 8: 12 and 14 used; 25 and 26 not named
    CHECK(pf.counters().issued == 2);   // nothing more started by the cancellation
    const uint8_t* b = nullptr;
    CHECK(pf.find(1, 12, b, err) == off::Prefetcher::State::Reading && b != nullptr && pk.matches(1, 12, b));   // in flight: waited for
    CHECK(pf.find(1, 13, b, err) == off::Prefetcher::State::None && b == nullptr);                            // landed, not wanted: freed
    CHECK(pf.find(1, 14, b, err) == off::Prefetcher::State::Planned && b != nullptr && pk.matches(1, 14, b));   // wanted: started by the lookup itself
    for (int e : {15, 16, 17, 18, 19}) CHECK(pf.find(1, e, b, err) == off::Prefetcher::State::None && b == nullptr);   // cancelled: never read
    CHECK_MSG(pf.counters().issued == 3, "issued %lld, want 3 (12 and 13, then 14 by the lookup)", (long long) pf.counters().issued);
    for (const auto& r : pf.reads()) CHECK(r.second == 12 || r.second == 13 || r.second == 14);
    std::printf("cancellation: 5 planned reads dropped when the true routing arrived; 2 reads in flight, the wanted one waited for, the other freed\n");
}

// E. a lookup that finds the read still in flight waits for it and issues none of its own
void prefetch_waits_for_read(const Pack& pk, const off::ExpertHomes& homes) {
    off::Prefetcher pf(pk.layout, kPPlaces);
    std::string err;
    CHECK(pf.open(pk.path, pk.fd, err));
    CHECK(pf.plan(homes, 2, ranked_of({20, 21, 22, 23}), 4) == 4);
    CHECK(pf.pump(err));   // 20 and 21 reading
    const int64_t issued = pf.counters().issued;
    const uint8_t* b = nullptr;
    CHECK(pf.find(2, 21, b, err) == off::Prefetcher::State::Reading && b != nullptr && pk.matches(2, 21, b));
    CHECK(pf.counters().found_reading == 1 && pf.counters().issued == issued);
    CHECK(pf.counters().served == 0);   // waited for, not found ready
    CHECK(pf.find(2, 21, b, err) == off::Prefetcher::State::Ready);   // and now it is there
    CHECK(pf.counters().served == 1);
}

// F. a token stream through ExpertHomes on a model whose next layer's routing follows this layer's input: how many file lookups the
// prefetch serves, against a predictor at chance
void prefetch_token_stream(const std::string& dir) {
    constexpr int kFExperts = 128, kFLayers = 3, kFCard = 8, kFTokens = 60;
    constexpr double kServeFloor = 0.30;   // of the file lookups, served from the read-ahead (the control sits near budget / file experts)
    Pack big;
    CHECK(make_pack(big, dir + "/predictor_test_pack_f.bin", kFLayers, kFExperts, 20000));
    const Synth m = make_synth(kFLayers, kFExperts, 128, 8, 31);
    const Synth other = make_synth(kFLayers, kFExperts, 128, 8, 777);
    double coverage[2] = {0, 0};
    for (int control = 0; control < 2; ++control) {
        off::Spec spec;
        spec.n_layers = kFLayers;
        spec.n_expert = kFExperts;
        spec.card_slots = kFCard;
        spec.homes = off::ExpertHomes::plan({kFExperts, kFCard, 16, -1});
        spec.expert_bytes = big.layout.bytes;
        off::ExpertHomes fh(spec);
        const off::Predictor pr(copy_of(control ? other : m), off::kPredictMaxK);
        off::Prefetcher pf(big.layout, 24);
        std::string err;
        CHECK(pf.open(big.path, big.fd, err));
        Lcg r{3};
        int64_t file_lookups = 0;
        for (int t = 0; t < kFTokens; ++t) {
            fh.begin_token();
            const auto x = make_inputs(m, kStreamCorrelation, 1, r);
            for (int l = 1; l < kFLayers; ++l) {
                pf.plan(fh, l, pr.predict(l, x[(size_t) l - 1].data(), 1));
                CHECK(drain(pf));
                const std::vector<int> truth = true_topk(m, l, x[(size_t) l].data());
                std::vector<int32_t> ids(truth.begin(), truth.end());
                off::Lookup lk;
                CHECK(fh.lookup(l, ids.data(), (int) ids.size(), lk));
                for (const off::Lookup::Hit& h : lk.hits) {
                    if (h.at.where != off::Where::File) continue;
                    ++file_lookups;
                    const uint8_t* b = nullptr;
                    if (pf.find(l, h.expert, b, err) == off::Prefetcher::State::Ready) {
                        CHECK_MSG(b != nullptr && big.matches(l, h.expert, b), "(%d, %d) served with another blob's bytes", l, h.expert);
                        pf.release(l, h.expert);
                    }
                }
                pf.resolve(l, ids.data(), (int) ids.size());
                fh.stamp(l, lk);
            }
        }
        const off::PrefetchCounters& c = pf.counters();
        coverage[control] = file_lookups > 0 ? (double) c.served / (double) file_lookups : 0.0;
        CHECK(c.served + c.missed + c.found_reading == file_lookups);
        for (const auto& rd : pf.reads()) CHECK(fh.where(rd.first, rd.second).where == off::Where::File);
        CHECK_MSG(c.issued <= (int64_t) kFTokens * (kFLayers - 1) * off::kPrefetchBudget, "issued %lld reads, past the budget", (long long) c.issued);
        std::printf("%s: file lookups %lld, served from the read-ahead %lld (%.2f), waited %lld, missed %lld; %s\n", control ? "control (chance predictor)" : "predictor",
                    (long long) file_lookups, (long long) c.served, coverage[control], (long long) c.found_reading, (long long) c.missed,
                    off::prefetch_report(c).c_str());
    }
    CHECK_MSG(coverage[0] >= kServeFloor, "the prefetch served %.2f of the file lookups, below the floor %.2f", coverage[0], kServeFloor);
    CHECK_MSG(coverage[1] < kServeFloor && coverage[0] > 2.0 * coverage[1], "the chance predictor served %.2f (floor %.2f, the predictor %.2f)", coverage[1], kServeFloor, coverage[0]);
    (void) platform::remove_file(big.path);
}

void test_prefetch(const std::string& dir) {
    Pack pk;
    CHECK(make_pack(pk, dir + "/predictor_test_pack.bin", kPLayers, kPExperts, 30000));
    off::ExpertHomes homes(homes_spec(pk));
    CHECK(homes.ok());
    // the homes this fixture has: experts 0-3 on the card, 4-11 in RAM, 12-31 in the file
    CHECK(homes.where(1, 2).where == off::Where::Card && homes.where(1, 6).where == off::Where::Ram && homes.where(1, 20).where == off::Where::File);
    prefetch_file_experts(pk, homes);
    prefetch_wrong_prediction(pk, homes);
    prefetch_cancellation(pk, homes);
    prefetch_waits_for_read(pk, homes);
    prefetch_token_stream(dir);
    (void) platform::remove_file(pk.path);
}

// ------------------------------------------------------------------------------------------------------------- bench

double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

void bench(const std::string& dir, const std::string& part) {
    constexpr int kLay = 2, kExp = 256;
    constexpr uint64_t kBlob = 1769488;   // an NVFP4 Qwen4 expert (1,769,472 bytes + the 16-byte tail)
    Pack pk;
    const auto t0 = std::chrono::steady_clock::now();
    if (!make_pack(pk, dir + "/predictor_bench_pack.bin", kLay, kExp, kBlob)) { std::fprintf(stderr, "cannot write the bench pack\n"); return; }
    uint64_t total = 0;
    for (uint64_t b : pk.layout.bytes) total += b;
    std::printf("bench pack: %d layers x %d experts, %.1f MiB, written in %.1f s\n", kLay, kExp, total / 1048576.0, seconds_since(t0));
    off::Prefetcher pf(pk.layout, 16);
    std::string err;
    if (!pf.open(pk.path, pk.fd, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return; }
    core::FileReads probe;   // only to ask whether the open went around the cache
    const int fd2 = platform::open_fd_utf8(pk.path);
    probe.open(pk.path, fd2, err);
    std::printf("FileReads: reads go around the file cache (O_DIRECT accepted): %s\n", probe.unbuffered() ? "yes" : "no, buffered");
    off::ExpertHomes homes([&] {
        off::Spec spec;
        spec.n_layers = kLay;
        spec.n_expert = kExp;
        spec.card_slots = 8;
        spec.homes = off::ExpertHomes::plan({kExp, 8, 0, -1});   // every expert but the card's in the file
        spec.expert_bytes = pk.layout.bytes;
        return spec;
    }());
    // the prefetch pipeline: plan 8 experts, start them in batches of kPrefetchBatch, settle; per-expert time and the rate, several rounds
    for (int round = 0; round < 3 && part != "buffered"; ++round) {
        std::vector<int> named;
        for (int i = 0; i < off::kPrefetchBudget; ++i) named.push_back(20 + round * 40 + i * 3);
        const auto t1 = std::chrono::steady_clock::now();
        const int planned = pf.plan(homes, round % kLay, ranked_of(named), off::kPrefetchBudget);
        const bool ok = drain(pf);
        const double sec = seconds_since(t1);
        std::printf("prefetch round %d: %d experts (%.1f MiB) in %.3f s = %.2f GiB/s, %.1f ms an expert%s\n", round, planned, planned * kBlob / 1048576.0, sec,
                    planned * (double) kBlob / sec / 1073741824.0, 1000.0 * sec / std::max(planned, 1), ok ? "" : " (a read failed)");
        for (int e : named) { const uint8_t* b = nullptr; if (pf.find(round % kLay, e, b, err) == off::Prefetcher::State::Ready) pf.release(round % kLay, e); }
    }
    // the buffered path for comparison: pread of the same blobs through the file cache, one thread
    if (part != "direct") {
        std::vector<uint8_t> buf(kBlob);
        const auto t1 = std::chrono::steady_clock::now();
        uint64_t bytes = 0;
        for (int i = 0; i < 64; ++i) {
            const size_t k = (size_t) (1 * kExp + 20 + i * 3);
            const int64_t n = platform::pread(pk.fd, buf.data(), pk.layout.bytes[k], pk.layout.offset[k]);
            bytes += n > 0 ? (uint64_t) n : 0;
        }
        const double sec = seconds_since(t1);
        std::printf("buffered pread, 64 experts one thread: %.2f GiB/s\n", bytes / sec / 1073741824.0);
    }
    (void) platform::remove_file(pk.path);
}

// an existing large file read as a pack of one layer of experts of an NVFP4 size at an unaligned start: the cold-read rates of the direct
// reader and of buffered pread over disjoint regions of it (what is already in the file cache is not told apart here: the caller reads the
// file system's own counters around each part). False with a reason when the file is too small for the experts the benchmark names: no read
// is planned and no home is laid out. Everything it says goes to `out` (stdout), so a caller can keep it.
int bench_file(const std::string& path, const std::string& part, std::FILE* out = stdout) {
    constexpr uint64_t kBlob = 1769488;
    constexpr int kRounds = 8;   // the rounds the benchmark runs
    // the experts the direct path names: 1 + round * 10 + i, for every round and the prefetch budget
    constexpr int kNamed = 1 + (kRounds - 1) * 10 + off::kPrefetchBudget - 1;
    const int fd = platform::open_fd_utf8(path);
    uint64_t size = 0;
    if (fd < 0 || !platform::fd_size(fd, size)) { std::fprintf(out, "cannot open %s\n", path.c_str()); return 1; }
    // the size before it is subtracted: a file shorter than the header's blob has no expert in it, and the subtraction would wrap
    if (size < 4096 + kBlob) {
        std::fprintf(out, "%s: %llu bytes: a benchmark file holds at least %llu\n", path.c_str(), (unsigned long long) size,
                     (unsigned long long) (4096 + kBlob));
        return 1;
    }
    const uint64_t blobs = (size - 4096) / kBlob;   // checked above, so the subtraction cannot wrap
    if (blobs <= (uint64_t) kNamed) {
        std::fprintf(out, "%s: %llu experts: the benchmark names the expert %d, so the file holds at least %d\n", path.c_str(),
                     (unsigned long long) blobs, kNamed, kNamed + 1);
        return 1;
    }
    const int n = (int) blobs;
    off::FileLayout lay;
    lay.n_layers = 1;
    lay.n_expert = n;
    for (int e = 0; e < n; ++e) { lay.offset.push_back(100 + (uint64_t) e * kBlob); lay.bytes.push_back(kBlob); }
    std::fprintf(out, "bench file: %s, %.1f MiB, %d blobs of %.2f MiB\n", path.c_str(), size / 1048576.0, n, kBlob / 1048576.0);
    const int half = n / 2;
    if (part != "buffered") {
        off::Prefetcher pf(lay, 16);
        std::string err;
        pf.open(path, fd, err);
        off::Spec spec;
        spec.n_layers = 1; spec.n_expert = n; spec.card_slots = 1;
        spec.homes = off::ExpertHomes::plan({n, 1, 0, -1});
        spec.expert_bytes = lay.bytes;
        off::ExpertHomes homes(spec);
        const auto t1 = std::chrono::steady_clock::now();
        int done = 0;
        for (int round = 0; round < 8; ++round) {
            std::vector<int> named;
            for (int i = 0; i < off::kPrefetchBudget; ++i) named.push_back(1 + round * 10 + i);
            done += pf.plan(homes, 0, ranked_of(named), off::kPrefetchBudget);
            drain(pf);
            for (int e : named) { const uint8_t* b = nullptr; if (pf.find(0, e, b, err) == off::Prefetcher::State::Ready) pf.release(0, e); }
        }
        const double sec = seconds_since(t1);
        std::fprintf(out, "direct (FileReads, O_DIRECT %s): %d experts (%.1f MiB) in %.3f s = %.2f GiB/s, %.1f ms an expert\n", pf.counters().issued > 0 ? "asked" : "-", done,
                     done * kBlob / 1048576.0, sec, done * (double) kBlob / sec / 1073741824.0, 1000.0 * sec / std::max(done, 1));
    }
    if (part != "direct") {
        std::vector<uint8_t> buf(kBlob);
        const auto t1 = std::chrono::steady_clock::now();
        uint64_t bytes = 0;
        int cnt = 0;
        for (int round = 0; round < 8; ++round)
            for (int i = 0; i < off::kPrefetchBudget; ++i) {
                const size_t e = (size_t) (half + 1 + round * 10 + i);
                if (e >= (size_t) n) continue;
                const int64_t got = platform::pread(fd, buf.data(), kBlob, lay.offset[e]);
                bytes += got > 0 ? (uint64_t) got : 0;
                ++cnt;
            }
        const double sec = seconds_since(t1);
        std::fprintf(out, "buffered pread, one thread: %d experts (%.1f MiB) in %.3f s = %.2f GiB/s\n", cnt, bytes / 1048576.0, sec, bytes / sec / 1073741824.0);
    }
    return 0;
}

// a file the benchmark cannot read is refused, and nothing is planned: an empty file and a file of one blob
void test_bench_file_refuses(const std::string& dir) {
    constexpr uint64_t kBlob = 1769488;
    const std::string empty = dir + "/predictor_bench_empty.bin";
    const std::string one = dir + "/predictor_bench_one.bin";
    const auto write = [&](const std::string& path, uint64_t bytes) {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        const std::vector<uint8_t> zeros((size_t) std::min<uint64_t>(bytes, 65536), 0);
        uint64_t left = bytes;
        while (left > 0) {
            const size_t n = (size_t) std::min<uint64_t>(left, zeros.size());
            if (std::fwrite(zeros.data(), 1, n, f) != n) { std::fclose(f); return false; }
            left -= n;
        }
        std::fclose(f);
        return true;
    };
    CHECK(write(empty, 0) && write(one, 4096 + kBlob));
    // what the benchmark said, and the status it gave
    const auto run = [&](const std::string& path) {
        const std::string log = path + ".out";
        std::FILE* f = std::fopen(log.c_str(), "w");
        std::pair<int, std::string> r(1, "the log could not be made");
        if (f != nullptr) {
            const int rc = bench_file(path, "both", f);
            std::fclose(f);
            std::ifstream in(log);
            r = {rc, std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>())};
            (void) platform::remove_file(log);
        }
        return r;
    };
    const auto e = run(empty);
    CHECK_MSG(e.first != 0, "an empty file: the benchmark returned %d", e.first);
    CHECK(e.second.find("bench file:") == std::string::npos);   // the benchmark did not run
    CHECK(e.second.find("at least") != std::string::npos);
    const auto o = run(one);
    CHECK_MSG(o.first != 0, "a file of one blob: the benchmark returned %d", o.first);
    CHECK(o.second.find("bench file:") == std::string::npos);
    CHECK(o.second.find("experts") != std::string::npos);
    (void) platform::remove_file(empty);
    (void) platform::remove_file(one);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const std::string dir = argc > 2 ? argv[2] : BASALT_TEST_TMPDIR;
    if (mode == "chance_gate") chance_gate();
    else if (mode == "score_bench") { score_bench(); return 0; }
    else if (mode == "bench_file" && argc > 2) { return bench_file(argv[2], argc > 3 ? argv[3] : "both"); }
    else if (mode == "bench") { bench(dir, argc > 3 ? argv[3] : "both"); return 0; }
    else if (mode.empty()) {
        test_scores();
        test_scorer_bits();
        test_hit_rate();
        test_prefetch(dir);
        test_bench_file_refuses(dir);
    } else {
        std::fprintf(stderr, "usage: predictor_test [chance_gate | bench <dir>]\n");
        return 2;
    }
    if (g_fail == 0) std::printf("predictor_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
