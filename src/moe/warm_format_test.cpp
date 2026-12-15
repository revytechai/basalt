// src/moe/warm_format_test.cpp - the selectable warm-tier formats (2823): names and refusals, row sizes, the FP8 E4M3
// scale code against an exhaustive oracle, every format held bit-exactly to a reference written from the spec, the
// clip search beating plain min/max, outliers kept exactly, damaged rows refused.
#include "moe/warm_format.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>
using namespace basalt::moe;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static void names() {
    WarmFormat f{};
    CHECK(parse_warm_format("q2a-g32-fp8", f) && f == WarmFormat::Q2aG32Fp8);
    CHECK(parse_warm_format("q2a-g32-fp8-o0.5", f) && f == WarmFormat::Q2aG32Fp8Outliers);
    CHECK(parse_warm_format("q3a-g32-fp8", f) && f == WarmFormat::Q3aG32Fp8);
    CHECK(parse_warm_format("none", f) && f == WarmFormat::None);
    CHECK(!parse_warm_format("q2", f));          // the rejected E8M0 2-bit tier is refused by name
    CHECK(!parse_warm_format("", f));
    CHECK(!parse_warm_format("Q2A-G32-FP8", f));
    CHECK(kDefaultWarmFormat == WarmFormat::Q2aG32Fp8);
    CHECK(std::strcmp(kWarmFormatKey, "moe.warm_format") == 0);
    static_assert(sizeof kAllWarmFormats / sizeof kAllWarmFormats[0] == 4);
    for (WarmFormat g : kAllWarmFormats) {
        CHECK(parse_warm_format(warm_format_name(g), f) && f == g);
    }
}
static void sizes() {
    // 4 B row scale, then per 32 weights: scale code, zero, codes; outliers: ceil(0.5% of cols) slots of 4 B
    CHECK(warm_row_bytes(WarmFormat::Q2aG32Fp8, 8192) == 4 + 256 * 10);
    CHECK(warm_row_bytes(WarmFormat::Q3aG32Fp8, 8192) == 4 + 256 * 14);
    CHECK(warm_row_bytes(WarmFormat::Q2aG32Fp8Outliers, 8192) == 4 + 256 * 10 + 2 + 41 * 4);
    CHECK(warm_row_bytes(WarmFormat::None, 8192) == 0);
    CHECK(warm_row_bytes(WarmFormat::Q2aG32Fp8, 33) == 0);     // cols must be a multiple of 32
    CHECK(warm_row_bytes(WarmFormat::Q2aG32Fp8, 0) == 0);
    CHECK(warm_group_bytes(WarmFormat::Q2aG32Fp8) == 10 && warm_group_bytes(WarmFormat::Q2aG32Fp8Outliers) == 10);
    CHECK(warm_group_bytes(WarmFormat::Q3aG32Fp8) == 14);
    CHECK(warm_group_bytes(WarmFormat::None) == 0);
    for (const auto& e : kWarmFormatBytes) {   // the table tools/convert/warm_format.py reads
        WarmFormat f{}; CHECK(parse_warm_format(e.name, f));
        CHECK(e.bytes_per_32 == warm_group_bytes(f));
    }
    for (int c : {32, 64, 200 * 32, 8192, 65504, 65536}) CHECK(warm_outlier_slots(c) == (int) std::ceil(c * kOutlierPermille / 1000.0));
    CHECK(warm_row_bytes(WarmFormat::Q2aG32Fp8Outliers, 65536) > 0 && warm_row_bytes(WarmFormat::Q2aG32Fp8Outliers, 65568) == 0);
    CHECK(warm_side_offset(WarmFormat::Q2aG32Fp8Outliers, 8192) + 2 + 41 * 4 == warm_row_bytes(WarmFormat::Q2aG32Fp8Outliers, 8192));
}
static void e4m3_oracle() {
    // every finite positive code decodes to the textbook E4M3 value, and encode picks the nearest code (ties to even)
    for (int c = 0; c < 127; ++c) {
        const int e = c >> 3, m = c & 7;
        const double want = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
        CHECK(e4m3_decode((uint8_t) c) == (float) want);
    }
    CHECK(e4m3_decode(0x7E) == 448.0f);
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(-12, 9.5);
    for (int i = 0; i < 20000; ++i) {
        const float x = (float) std::exp2(u(rng));
        int best = 0; double bd = 1e300;
        for (int c = 0; c < 127; ++c) { const double d = std::fabs((double) e4m3_decode((uint8_t) c) - x);
            if (d < bd || (d == bd && (c & 1) == 0)) { bd = d; best = c; } }
        CHECK(e4m3_encode(x) == best);
    }
    CHECK(e4m3_encode(1e9f) == 0x7E);
    CHECK(e4m3_encode(0.0f) == 0);
}
static double sse(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0; for (size_t i = 0; i < a.size(); ++i) { const double d = (double) a[i] - b[i]; s += d * d; } return s;
}
// the reference quantizer, written straight from the format spec: per group try each clip factor, keep the lowest SSE
static std::vector<float> reference(const std::vector<float>& x, int bits, const std::vector<uint8_t>& skip = {},
                                    std::vector<float> clips = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f}) {
    auto skipped = [&](int j) { return !skip.empty() && skip[(size_t) j]; };
    const int L = (1 << bits) - 1, n = (int) x.size();
    double super = 0;
    for (int g = 0; g < n; g += 32) {
        double mn = 0, mx = 0;
        for (int j = 0; j < 32; ++j) if (!skipped(g + j)) { mn = std::min(mn, (double) x[g + j]); mx = std::max(mx, (double) x[g + j]); }
        super = std::max(super, (mx - mn) / L);
    }
    const float sup = (float) super;
    std::vector<float> out((size_t) n, 0.0f);
    if (sup <= 0) return out;
    for (int g = 0; g < n; g += 32) {
        float mn = 0, mx = 0;
        for (int j = 0; j < 32; ++j) if (!skipped(g + j)) { mn = std::min(mn, x[g + j]); mx = std::max(mx, x[g + j]); }
        double best = 1e300; std::vector<float> keep(32);
        for (float a : clips) {
            const float lo = mn * a, hi = mx * a;
            const float s = (hi - lo) / L;
            const float sq = e4m3_decode(e4m3_encode(s / sup * 448.0f)) * sup / 448.0f;
            if (sq <= 0) continue;
            const float z = std::fmin(127.0f, std::fmax(-128.0f, std::nearbyint(-lo / sq)));
            std::vector<float> t(32); double e = 0;
            for (int j = 0; j < 32; ++j) {
                const float q = std::fmin((float) L, std::fmax(0.0f, std::nearbyint(x[g + j] / sq + z)));
                t[j] = (q - z) * sq;
                if (!skipped(g + j)) { const double d = (double) t[j] - x[g + j]; e += d * d; }
            }
            if (e < best) { best = e; keep = t; }
        }
        for (int j = 0; j < 32; ++j) out[g + j] = skipped(g + j) ? (float) (_Float16) x[g + j] : keep[j];
    }
    return out;
}
static std::vector<float> roundtrip(WarmFormat f, const std::vector<float>& x) {
    std::vector<uint8_t> row(warm_row_bytes(f, (int) x.size()));
    std::vector<float> y(x.size());
    CHECK(warm_quantize_row(f, x.data(), (int) x.size(), row.data()));
    CHECK(warm_dequant_row(f, row.data(), (int) x.size(), y.data()));
    return y;
}
static void oracle() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<float> x(256);
        for (auto& v : x) v = nd(rng);
        if (trial % 5 == 0) x[(size_t) (trial * 7 % 256)] *= 30.0f;    // a heavy weight in some rows
        CHECK(roundtrip(WarmFormat::Q2aG32Fp8, x) == reference(x, 2));
        CHECK(roundtrip(WarmFormat::Q3aG32Fp8, x) == reference(x, 3));
        // the outlier format: the row's largest ceil(0.5%) by magnitude (ties to the lower column) are left out
        std::vector<int> idx(x.size()); for (size_t j = 0; j < x.size(); ++j) idx[j] = (int) j;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { const float fa = std::fabs(x[a]), fb = std::fabs(x[b]); return fa != fb ? fa > fb : a < b; });
        std::vector<uint8_t> skip(x.size(), 0);
        for (int i = 0; i < warm_outlier_slots((int) x.size()); ++i) skip[(size_t) idx[(size_t) i]] = 1;
        CHECK(roundtrip(WarmFormat::Q2aG32Fp8Outliers, x) == reference(x, 2, skip));   // roundtrip also checks dequant accepts it
    }
    // fewer nonzero weights than outlier slots: only the nonzero ones are listed, the rest stay zero
    std::vector<float> sp(8192, 0.0f); sp[7] = 3.0f; sp[4000] = -2.0f;
    std::vector<uint8_t> row(warm_row_bytes(WarmFormat::Q2aG32Fp8Outliers, 8192));
    CHECK(warm_quantize_row(WarmFormat::Q2aG32Fp8Outliers, sp.data(), 8192, row.data()));
    uint16_t n = 0; std::memcpy(&n, row.data() + warm_side_offset(WarmFormat::Q2aG32Fp8Outliers, 8192), 2);
    CHECK(n == 2);
    CHECK(roundtrip(WarmFormat::Q2aG32Fp8Outliers, sp) == sp);
}
static void quality() {
    // Gaussian rows: the clip search beats plain min/max (the a = 1 candidate alone), 3-bit beats 2-bit, and outliers
    // bring the heaviest weights back exactly (to FP16)
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(8192);
    for (auto& v : x) v = nd(rng);
    x[100] = 40.0f; x[5000] = -35.0f;
    double ss = 0; for (float v : x) ss += (double) v * v;
    const double e2 = std::sqrt(sse(x, roundtrip(WarmFormat::Q2aG32Fp8, x)) / ss);
    const double e3 = std::sqrt(sse(x, roundtrip(WarmFormat::Q3aG32Fp8, x)) / ss);
    const auto yo = roundtrip(WarmFormat::Q2aG32Fp8Outliers, x);
    const double eo = std::sqrt(sse(x, yo) / ss);
    std::printf("rel L2: q2a %.4f, q2a+outliers %.4f, q3a %.4f\n", e2, eo, e3);
    CHECK(e3 < e2); CHECK(eo < e2);
    // the clip search beats plain min/max (the reference with only the a = 1 candidate)
    const double enc = std::sqrt(sse(x, reference(x, 2, {}, {1.0f})) / ss);
    std::printf("rel L2: q2a without clip search %.4f\n", enc);
    CHECK(e2 < enc);
    CHECK(yo[100] == 40.0f && yo[5000] == -35.0f);
    // an all-zero row stays zero; a constant row keeps its value within half a step
    std::vector<float> z(64, 0.0f); CHECK(roundtrip(WarmFormat::Q2aG32Fp8, z) == z);
    std::vector<float> c(64, 0.25f); auto yc = roundtrip(WarmFormat::Q2aG32Fp8, c);
    for (float v : yc) CHECK(std::fabs(v - 0.25f) < 0.25f / 6.0f + 1e-6f);
}
static void damaged() {
    // a damaged row is refused, never dequantized to garbage or infinity
    std::mt19937 rng(9); std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(256), y(256); for (auto& v : x) v = nd(rng);
    const WarmFormat q = WarmFormat::Q2aG32Fp8, o = WarmFormat::Q2aG32Fp8Outliers;
    std::vector<uint8_t> good(warm_row_bytes(q, 256)), gout(warm_row_bytes(o, 256));
    CHECK(warm_quantize_row(q, x.data(), 256, good.data()));
    CHECK(warm_quantize_row(o, x.data(), 256, gout.data()));
    auto bad_sup = [&](float v) { auto r = good; std::memcpy(r.data(), &v, 4); return !warm_dequant_row(q, r.data(), 256, y.data()); };
    CHECK(bad_sup(-1.0f)); CHECK(bad_sup(NAN)); CHECK(bad_sup(INFINITY)); CHECK(bad_sup(3e38f));   // 3e38 * 448 overflows
    for (uint8_t c : {(uint8_t) 0x7F, (uint8_t) 0x80}) { auto r = good; r[4] = c; CHECK(!warm_dequant_row(q, r.data(), 256, y.data())); }
    const size_t side = warm_side_offset(o, 256);
    { auto r = gout; const uint16_t n = (uint16_t) (warm_outlier_slots(256) + 1); std::memcpy(r.data() + side, &n, 2); CHECK(!warm_dequant_row(o, r.data(), 256, y.data())); }
    { auto r = gout; const uint16_t c = 256; std::memcpy(r.data() + side + 2, &c, 2); CHECK(!warm_dequant_row(o, r.data(), 256, y.data())); }
    for (uint16_t v : {(uint16_t) 0x7C00, (uint16_t) 0x7E00}) { auto r = gout; std::memcpy(r.data() + side + 4, &v, 2); CHECK(!warm_dequant_row(o, r.data(), 256, y.data())); }
    // an outlier past FP16's range is refused when quantizing (the caller keeps the hot format)
    auto big = x; big[10] = 1e6f; CHECK(!warm_quantize_row(o, big.data(), 256, gout.data()));
    // the side list stores 16-bit columns: 65536 columns fit (an outlier at column 65535 comes back exactly), more do not
    std::vector<float> wide(65536, 0.5f); wide[65535] = 9.0f; std::vector<uint8_t> wr(warm_row_bytes(o, 65536));
    std::vector<float> wy(65536);
    CHECK(warm_quantize_row(o, wide.data(), 65536, wr.data()) && warm_dequant_row(o, wr.data(), 65536, wy.data()) && wy[65535] == 9.0f);
    std::vector<float> wider(65568, 0.5f); std::vector<uint8_t> wr2(1 << 20);
    CHECK(!warm_quantize_row(o, wider.data(), 65568, wr2.data()));
    // a range too large for a finite step is refused when quantizing, so quantize never accepts what dequant refuses
    for (float h : {1e37f, 3e38f}) {
        std::vector<float> r(32, 0.0f); r[0] = h; r[1] = -h; std::vector<uint8_t> rb(warm_row_bytes(q, 32));
        CHECK(!warm_quantize_row(q, r.data(), 32, rb.data()));
    }
    // a group whose range is too small next to the row scale for any E4M3 step is refused, not flushed to zero
    {
        std::vector<float> r(64, 1e-4f); r[0] = 1000.0f; r[1] = -1000.0f; r[33] = 2e-4f; std::vector<uint8_t> rb(warm_row_bytes(q, 64));
        CHECK(!warm_quantize_row(q, r.data(), 64, rb.data()));
    }
    // the same damage is refused for the 3-bit format
    const WarmFormat t3 = WarmFormat::Q3aG32Fp8;
    std::vector<uint8_t> g3(warm_row_bytes(t3, 256));
    CHECK(warm_quantize_row(t3, x.data(), 256, g3.data()));
    for (float v : {-1.0f, NAN, 3e38f}) { auto r = g3; std::memcpy(r.data(), &v, 4); CHECK(!warm_dequant_row(t3, r.data(), 256, y.data())); }
    for (uint8_t c : {(uint8_t) 0x7F, (uint8_t) 0x80}) { auto r = g3; r[4 + 14] = c; CHECK(!warm_dequant_row(t3, r.data(), 256, y.data())); }
}
static void refusals() {
    std::vector<float> x(48, 1.0f), y(48);
    std::vector<uint8_t> row(4096);
    CHECK(!warm_quantize_row(WarmFormat::Q2aG32Fp8, x.data(), 48, row.data()));   // not a multiple of 32
    CHECK(!warm_quantize_row(WarmFormat::None, x.data(), 32, row.data()));
    CHECK(!warm_dequant_row(WarmFormat::None, row.data(), 32, y.data()));
    std::vector<float> bad(32, 0.0f); bad[3] = NAN;
    CHECK(!warm_quantize_row(WarmFormat::Q2aG32Fp8, bad.data(), 32, row.data()));   // NaN or Inf input is refused
    bad[3] = INFINITY;
    CHECK(!warm_quantize_row(WarmFormat::Q3aG32Fp8, bad.data(), 32, row.data()));
}
int main() {
    names(); sizes(); e4m3_oracle(); oracle(); quality(); damaged(); refusals();
    if (fails) { std::printf("%d failures\n", fails); return 1; }
    std::printf("warm_format_test: all passed\n");
    return 0;
}
