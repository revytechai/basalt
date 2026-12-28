// tests/backend/vulkan_stq_parity.cpp - the STQ-Trellis (PAIR1) routed experts on the Vulkan backend (pass T2c): stq_prep, stq_rows, stq_finish,
// stq_swiglu, and the expert end to end. The CPU kernels (stq_prep, stq_rows, exl3_finish, swiglu, stq_gu_rows, stq_down_rows) are the oracle;
// the test data is Sushi's tile fixture (stq_fixture_tiles.hpp), random trellises (any bit stream is a valid trellis) and the double-precision
// reference of tests/kernels/exl3_reference.hpp.
//
// Run by ctest as `vulkan_stq_parity <mode>`. An op the table leaves null is a FAIL named "not implemented", never a skip. Exact where the contract is
// exact: the rows, the activation scales and the finish are compared bit for bit and the test prints the first differing (token, row);
// the codes of the prep within kStqPrepCodeTol; the SwiGLU, whose exponential is the device's own, within kStqSwigluRelTol.
// Every mode has falsifiers: a reading that differs from the right one (a rotated codeword order, a block just under the zero rule, a missing
// scale) must give other bits on the constructed input, so a shader that read that way would fail the same comparison.
#include "vulkan_test.hpp"

#include "../kernels/exl3_reference.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "stq_fixture_tiles.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;
namespace cpu = basalt::kernels::cpu;

static constexpr int kStqPrepCodeTol = 1;    // |gpu - cpu| of a q15 code: the transform's float order may move a rounding tie by one
static constexpr double kStqSwigluSweepTol = 3e-7;             // 2.5 ulp: silu(g) with u = 1 against the double value over a dense sweep, a driver's own exp (the GB10's) being a few ulp off and this one not
static constexpr double kStqSwigluRelTol = 4e-6;               // |gpu - cpu| / max(|cpu|, 1e-6) of silu(g) * u: the device's exp against the CPU's
static constexpr double kStqRowsDequantRelTol = 2e-2;         // the rows against the float dequantiser: sum |diff| / sum |cpu| (the integer decode is the oracle)
static constexpr double kStqRotatedMinRel = 0.2;               // a rotated input order is at least this far from the CPU's rows
static constexpr double kStqExpertCpuRelTol = 1e-5;            // the expert's output against the CPU chain: sum |diff| / sum |cpu|
static constexpr double kStqExpertRelTol = 1e-3, kStqExpertRowTol = 1e-2;   // against the double reference, as the CPU kernel's own test
static constexpr int kStqMinRate = 24, kStqMaxRate = 64, kStqTypeBase = 192, kBlock = 128, kTileEdge = 16;
static constexpr int kCpuGroup = cpu::kExl3MaxTokens;
static constexpr int kA3bEmbd = 2048, kA3bFf = 512;           // Qwen4-35B-A3B's expert widths, beside Flash-Next's 2560 / 640
static constexpr double kJustUnder = 0.99, kJustOver = 1.01;   // either side of the 2^-100 zero rule

static int type_of(int n) { return kStqTypeBase + (n - kStqMinRate) / 2; }

static float ldexp_f(int e) { return std::ldexp(1.0f, e); }

// ------------------------------------------------------------------------------------------------------------------------ helpers

static Span upload_bytes(Device& d, const uint8_t* p, size_t n, Dtype dt = Dtype::U8) {
    Buffer b;
    Outcome o = d.alloc((n + 3) / 4 * 4, false, b);
    if (o.ok) o = d.upload(b, 0, p, n, d.queue());
    if (!o.ok) { std::printf("FAIL: upload_bytes: %s\n", o.why.c_str()); ++g_fail; }
    Span s;
    s.buf = b;
    s.count = dt == Dtype::F16 ? n / 2 : n;
    s.dtype = dt;
    return s;
}

static Span zeros_floats(Device& d, size_t n) { return upload_floats(d, std::vector<float>(n, -7.0f)); }
static Span zeros_ints(Device& d, size_t n) { return upload_ints(d, std::vector<int32_t>(n, -7)); }

/// f16 values as bytes (rounded to half first, so the CPU and the device read the same numbers)
static std::vector<uint8_t> f16_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) { const uint16_t h = to_half(v[i]); std::memcpy(b.data() + 2 * i, &h, 2); }
    return b;
}

static std::vector<float> signed_scales(size_t n, float lo, float hi, uint32_t seed) {
    std::vector<float> v = random_floats(n, lo, hi, seed);
    std::mt19937 rng(seed + 1);
    for (float& x : v) if (rng() & 1) x = -x;
    return v;
}

static std::vector<float> normal_inputs(int nt, int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) nt * n);
    for (float& v : x) v = nd(rng);
    for (int t = 0; t < nt; ++t) x[(size_t) t * n + 70] = 40.f + (float) t;   // a dominant component, as hidden states have
    return x;
}

static bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

/// The first (token, row) at which two [nt][n] outputs differ in bits, or -1.
static long first_diff(const std::vector<float>& a, const std::vector<float>& b) {
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], 4) != 0) return (long) i;
    return -1;
}

static std::vector<cpu::Exl3Act> cpu_prep(const std::vector<float>& x, int nt, int n, const std::vector<uint8_t>& suh) {
    std::vector<cpu::Exl3Act> a((size_t) nt);
    for (int t = 0; t < nt; ++t) cpu::stq_prep(cpu::Exl3Isa::scalar, x.data() + (size_t) t * n, suh.data(), n, a[(size_t) t]);
    return a;
}

/// The CPU rows for nt tokens, in groups of the CPU's widest (the rows of a token never depend on its group).
static std::vector<float> cpu_rows(int type, const uint8_t* w, int n_in, int n_out, const std::vector<cpu::Exl3Act>& a, int nt) {
    std::vector<float> out((size_t) nt * n_out);
    for (int t0 = 0; t0 < nt; t0 += kCpuGroup) {
        const int g = std::min(kCpuGroup, nt - t0);
        const cpu::Exl3Act* ap[kCpuGroup];
        float* op[kCpuGroup];
        for (int t = 0; t < g; ++t) { ap[t] = &a[(size_t) (t0 + t)]; op[t] = out.data() + (size_t) (t0 + t) * n_out; }
        cpu::stq_rows(cpu::Exl3Isa::scalar, type, w, n_in, ap, g, op, 0, n_out);
    }
    return out;
}

/// The PAIR1 rows written again from the codec's reference dequantiser (stq_dequant_inner: the matrix as exact multiples of 1/4096), summed in the
/// CPU kernel's lane order; the input a weight meets is rotated by `shift` within its tile: shift 0 is the CPU's rows, any other the falsifier.
static std::vector<float> host_rows(int type, const uint8_t* w, int n_in, int n_out, const std::vector<cpu::Exl3Act>& a, int nt, int shift) {
    std::vector<float> inner((size_t) n_in * n_out);
    cpu::stq_dequant_inner(type, w, n_in, n_out, inner.data());
    const int it = n_in / kTileEdge;
    std::vector<float> out((size_t) nt * n_out);
    for (int band = 0; band < n_out / kTileEdge; ++band) {
        std::vector<std::vector<float>> acc((size_t) nt, std::vector<float>(kTileEdge, 0.f));
        for (int b = 0; b < it / 8; ++b) {
            std::vector<float> blk((size_t) nt * kTileEdge * 4, 0.f);
            for (int kh = 0; kh < 4; ++kh) {
                std::vector<int32_t> qacc((size_t) nt * kTileEdge * 4, 0);
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const int kt = 8 * b + k;
                    for (int t = 0; t < nt; ++t) {
                        const int16_t* q = a[(size_t) t].qi + 16 * kt;
                        for (int o = 0; o < 16; ++o) {
                            const float* row = inner.data() + (size_t) (16 * band + o) * n_in + 16 * kt;
                            int32_t* l = &qacc[((size_t) t * 16 + o) * 4];
                            for (int i = 0; i < 16; ++i) {
                                // the lane of input i: inputs {0,1,4,5}, {2,3,6,7}, {8,9,12,13}, {10,11,14,15}
                                const int lane = (i / 8) * 2 + ((i / 2) % 2);
                                l[lane] += (int) std::lrint(row[i] * 4096.0f) * q[(i + shift) % 16];
                            }
                        }
                    }
                }
                for (size_t i = 0; i < blk.size(); ++i) blk[i] += (float) qacc[i];
            }
            for (int t = 0; t < nt; ++t) {
                const float d = a[(size_t) t].d[b] * (1.0f / 4096.0f);
                for (int o = 0; o < 16; ++o) {
                    const float* l = &blk[((size_t) t * 16 + o) * 4];
                    acc[(size_t) t][o] = std::fma((l[0] + l[2]) + (l[1] + l[3]), d, acc[(size_t) t][o]);
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            for (int o = 0; o < 16; ++o) out[(size_t) t * n_out + 16 * band + o] = acc[(size_t) t][o];
    }
    return out;
}

static double l1_rel(const std::vector<float>& a, const std::vector<float>& ref) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += std::fabs((double) a[i] - ref[i]); d += std::fabs((double) ref[i]); }
    return n / (d + 1e-30);
}

/// The device's op under test over the uploaded prep of `a`: returns the rows.
struct Uploaded { Span qi, d; };
static Uploaded upload_prep(Device& dev, const std::vector<cpu::Exl3Act>& a, int nt, int n) {
    std::vector<int32_t> qi((size_t) nt * n);
    std::vector<float> d((size_t) nt * (n / kBlock));
    for (int t = 0; t < nt; ++t) {
        for (int i = 0; i < n; ++i) qi[(size_t) t * n + i] = a[(size_t) t].qi[i];
        for (int b = 0; b < n / kBlock; ++b) d[(size_t) t * (n / kBlock) + b] = a[(size_t) t].d[b];
    }
    return {upload_ints(dev, qi), upload_floats(dev, d)};
}

// ------------------------------------------------------------------------------------------------------------------------ prep

/// One shape of the prep: the codes and the scales against the CPU's.
static void prep_shape(Device& dev, int n, int nt) {
    std::vector<float> suh = signed_scales(n, 0.004f, 0.02f, 5 + n);
    const std::vector<uint8_t> suh_b = f16_bytes(suh);
    const std::vector<float> x = normal_inputs(nt, n, 9 + nt);
    const std::vector<cpu::Exl3Act> want = cpu_prep(x, nt, n, suh_b);
    Span sx = upload_floats(dev, x), ssuh = upload_bytes(dev, suh_b.data(), suh_b.size(), Dtype::F16);
    Span sqi = zeros_ints(dev, (size_t) nt * n), sd = zeros_floats(dev, (size_t) nt * (n / kBlock));
    char label[64];
    std::snprintf(label, sizeof label, "stq_prep n=%d nt=%d", n, nt);
    const Outcome o = dev.ops().stq_prep(dev, dev.queue(), sx, ssuh, sqi, sd, n, nt);
    CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
    if (o.ok) {
        const std::vector<int32_t> qi = download_ints(dev, sqi);
        const std::vector<float> d = download_floats(dev, sd);
        int worst = 0;
        long bad_d = -1;
        for (int t = 0; t < nt; ++t) {
            for (int i = 0; i < n; ++i) worst = std::max(worst, std::abs(qi[(size_t) t * n + i] - (int) want[(size_t) t].qi[i]));
            for (int b = 0; b < n / kBlock; ++b)
                if (std::memcmp(&d[(size_t) t * (n / kBlock) + b], &want[(size_t) t].d[b], 4) != 0 && bad_d < 0) bad_d = (long) t * (n / kBlock) + b;
        }
        CHECK_MSG(worst <= kStqPrepCodeTol, "%s: worst code difference %d > %d", label, worst, kStqPrepCodeTol);
        CHECK_MSG(bad_d < 0, "%s: the scale d differs at (token %ld, block %ld)", label, bad_d < 0 ? 0 : bad_d / (n / kBlock), bad_d < 0 ? 0 : bad_d % (n / kBlock));
        std::printf("%s: worst code difference %d (tolerance %d), scales %s\n", label, worst, kStqPrepCodeTol, bad_d < 0 ? "bit-exact" : "DIFFER");
    }
    for (Span* t : {&sx, &ssuh, &sqi, &sd}) dev.free(t->buf);
}

// the zero rule: a block whose transformed amax is just under 2^-100 is all zeros, just over is not
static void prep_zero_rule(Device& dev) {
    const float scale = 1.0f / std::sqrt((float) kBlock);
    for (const bool under : {true, false}) {
        std::vector<float> x(kBlock, 0.f);
        x[3] = (float) ((under ? kJustUnder : kJustOver) * ldexp_f(-100) / scale);
        const std::vector<uint8_t> suh_b = f16_bytes(std::vector<float>(kBlock, 1.0f));
        Span sx = upload_floats(dev, x), ssuh = upload_bytes(dev, suh_b.data(), suh_b.size(), Dtype::F16);
        Span sqi = zeros_ints(dev, kBlock), sd = zeros_floats(dev, 1);
        CHECK(dev.ops().stq_prep(dev, dev.queue(), sx, ssuh, sqi, sd, kBlock, 1).ok);
        const std::vector<int32_t> qi = download_ints(dev, sqi);
        const float d = download_floats(dev, sd)[0];
        bool any = false;
        for (int32_t v : qi) any = any || v != 0;
        const std::vector<cpu::Exl3Act> ref = cpu_prep(x, 1, kBlock, suh_b);
        CHECK_MSG(any == !under && (d == 0.f) == under, "zero rule %s 2^-100: got codes %s, d %g", under ? "under" : "over", any ? "set" : "zero", d);
        CHECK_MSG(std::memcmp(&d, &ref[0].d[0], 4) == 0, "zero rule %s: d differs from the CPU's", under ? "under" : "over");
        for (Span* t : {&sx, &ssuh, &sqi, &sd}) dev.free(t->buf);
    }
}

// a missing suh scale gives other codes than the right ones: the falsifier of the f16 reads
static void prep_falsifier() {
    const int n = 256;
    const std::vector<float> x = normal_inputs(1, n, 77);
    std::vector<float> suh = signed_scales(n, 0.004f, 0.02f, 78);
    const std::vector<uint8_t> suh_b = f16_bytes(suh), ones_b = f16_bytes(std::vector<float>(n, 1.0f));
    const std::vector<cpu::Exl3Act> a = cpu_prep(x, 1, n, suh_b), b = cpu_prep(x, 1, n, ones_b);
    CHECK_MSG(std::memcmp(a[0].qi, b[0].qi, n * 2) != 0 && std::memcmp(a[0].d, b[0].d, 8) != 0, "suh scales are not told from ones on this input");
}

static int mode_prep(Device& dev) {
    if (!op_present(dev, dev.ops().stq_prep != nullptr, "stq_prep")) return 1;
    struct Shape { int n, nt; };
    for (const Shape s : {Shape{128, 1}, Shape{2048, 3}, Shape{2560, 16}, Shape{512, 8}}) prep_shape(dev, s.n, s.nt);
    prep_zero_rule(dev);
    prep_falsifier();
    return 0;
}

// ------------------------------------------------------------------------------------------------------------------------ rows

static std::vector<uint8_t> random_trellis(int type, int n_in, int n_out, uint32_t seed) {
    std::vector<uint8_t> w(cpu::stq_pair_matrix_bytes(type, n_in, n_out));
    std::mt19937 rng(seed);
    for (uint8_t& b : w) b = (uint8_t) rng();
    return w;
}

/// A matrix tiled from the fixture's three tiles of rate n, cycled over its (pair, tile) slots.
static std::vector<uint8_t> fixture_trellis(int n, int n_in, int n_out) {
    size_t at = 0;
    for (int r = kStqMinRate; r < n; r += 2) at += (size_t) 3 * r;
    const int type = type_of(n);
    std::vector<uint8_t> w(cpu::stq_pair_matrix_bytes(type, n_in, n_out));
    const size_t tile_bytes = (size_t) 2 * n;
    for (size_t slot = 0; slot * tile_bytes < w.size(); ++slot)
        for (int i = 0; i < n; ++i) {
            const uint16_t h = stq_fixture::kTiles[at + (slot % 3) * (size_t) n + (size_t) i];
            std::memcpy(w.data() + slot * tile_bytes + 2 * (size_t) i, &h, 2);
        }
    return w;
}

static int rows_case(Device& dev, const char* label, int n, const std::vector<uint8_t>& w, int n_in, int n_out, int nt, bool falsify) {
    const int type = type_of(n);
    const std::vector<float> suh = signed_scales(n_in, 0.004f, 0.02f, 3 + n);
    const std::vector<uint8_t> suh_b = f16_bytes(suh);
    const std::vector<float> x = normal_inputs(nt, n_in, 11 + n);
    const std::vector<cpu::Exl3Act> a = cpu_prep(x, nt, n_in, suh_b);   // the CPU's prep feeds both sides: the test isolates decode and dot
    const std::vector<float> want = cpu_rows(type, w.data(), n_in, n_out, a, nt);
    Uploaded up = upload_prep(dev, a, nt, n_in);
    Span sw = upload_bytes(dev, w.data(), w.size()), so = zeros_floats(dev, (size_t) nt * n_out);
    const Outcome o = dev.ops().stq_rows(dev, dev.queue(), StqRowsArgs{.type = type, .trellis = sw, .qi = up.qi, .d = up.d, .out = so, .n_in = n_in, .n_out = n_out, .nt = nt});
    CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
    int fails = 0;
    if (o.ok) {
        const std::vector<float> got = download_floats(dev, so);
        const long at = first_diff(got, want);
        CHECK_MSG(at < 0, "%s: first differing (token %ld, row %ld): gpu %.9g cpu %.9g", label, at < 0 ? 0 : at / n_out, at < 0 ? 0 : at % n_out,
                  at < 0 ? 0.0 : got[(size_t) at], at < 0 ? 0.0 : want[(size_t) at]);
        fails += at >= 0;
        // an independent reading of the matrix: the reference dequantiser's floats (not the integer decode the kernels share) give the same rows
        // within kStqRowsDequantRelTol, and the same with the inputs of a tile rotated by one do not
        const double mine = l1_rel(host_rows(type, w.data(), n_in, n_out, a, nt, 0), want);
        CHECK_MSG(mine <= kStqRowsDequantRelTol, "%s: the rows against the reference dequantiser: rel %.3g > %.3g", label, mine, kStqRowsDequantRelTol);
        if (falsify) {
            const double rotated = l1_rel(host_rows(type, w.data(), n_in, n_out, a, nt, 1), want);
            CHECK_MSG(rotated > kStqRotatedMinRel, "%s: a rotated input order is not told from the right one (rel %.3g)", label, rotated);
        }
    }
    for (Span* t : {&sw, &so, &up.qi, &up.d}) dev.free(t->buf);
    return fails;
}

static int mode_rows(Device& dev) {
    if (!op_present(dev, dev.ops().stq_rows != nullptr, "stq_rows")) return 1;
    int cases = 0;
    for (int n = kStqMinRate; n <= kStqMaxRate; n += 2) {
        char label[96];
        std::snprintf(label, sizeof label, "stq_rows n=%d random 256x64 nt=3", n);
        rows_case(dev, label, n, random_trellis(type_of(n), 256, 64, 100 + n), 256, 64, 3, true);
        std::snprintf(label, sizeof label, "stq_rows n=%d fixture tiles 128x32 nt=2", n);
        rows_case(dev, label, n, fixture_trellis(n, 128, 32), 128, 32, 2, true);
        cases += 2;
    }
    // group sizes 1 .. 16 and a wider matrix (the A3B gate: 2048 inputs, 512 rows), at the rate of the pack's middle
    for (const int nt : {1, 2, 5, 8, 9, 16}) {
        char label[96];
        std::snprintf(label, sizeof label, "stq_rows n=40 A3B gate %dx%d nt=%d", kA3bEmbd, kA3bFf, nt);
        rows_case(dev, label, 40, random_trellis(type_of(40), kA3bEmbd, kA3bFf, 7), kA3bEmbd, kA3bFf, nt, false);
        ++cases;
    }
    std::printf("stq_rows: %d cases, each bit-exact against the CPU\n", cases);
    return 0;
}

// ------------------------------------------------------------------------------------------------------------------------ finish, swiglu

static int mode_finish(Device& dev) {
    if (!op_present(dev, dev.ops().stq_finish != nullptr, "stq_finish")) return 1;
    struct Shape { int n, nt; };
    for (const Shape s : {Shape{128, 1}, Shape{640, 3}, Shape{2048, 16}}) {
        const std::vector<float> svh = signed_scales(s.n, 0.6f, 1.6f, 21 + s.n);
        const std::vector<uint8_t> svh_b = f16_bytes(svh);
        std::vector<float> v = random_floats((size_t) s.nt * s.n, -3.f, 3.f, 22 + s.nt), want = v;
        for (int t = 0; t < s.nt; ++t) cpu::exl3_finish(cpu::Exl3Isa::scalar, want.data() + (size_t) t * s.n, svh_b.data(), 0, s.n);
        Span sv = upload_floats(dev, v), ssvh = upload_bytes(dev, svh_b.data(), svh_b.size(), Dtype::F16);
        char label[64];
        std::snprintf(label, sizeof label, "stq_finish n=%d nt=%d", s.n, s.nt);
        const Outcome o = dev.ops().stq_finish(dev, dev.queue(), sv, ssvh, s.n, s.nt);
        CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
        if (o.ok) {
            const std::vector<float> got = download_floats(dev, sv);
            const long at = first_diff(got, want);
            CHECK_MSG(at < 0, "%s: first differing (token %ld, row %ld): gpu %.9g cpu %.9g", label, at < 0 ? 0 : at / s.n, at < 0 ? 0 : at % s.n,
                      at < 0 ? 0.0 : got[(size_t) at], at < 0 ? 0.0 : want[(size_t) at]);
            // falsifiers: the svh scale left out, and the transform left out, are other bits
            std::vector<float> noscale = v, nohad = v;
            const std::vector<uint8_t> ones = f16_bytes(std::vector<float>(s.n, 1.0f));
            cpu::exl3_finish(cpu::Exl3Isa::scalar, noscale.data(), ones.data(), 0, s.n);
            for (int r = 0; r < s.n; ++r) nohad[(size_t) r] *= from_half(to_half(svh[(size_t) r]));
            CHECK_MSG(std::memcmp(got.data(), noscale.data(), (size_t) s.n * 4) != 0, "%s: a finish without svh is not told apart", label);
            CHECK_MSG(std::memcmp(got.data(), nohad.data(), (size_t) s.n * 4) != 0, "%s: a finish without the transform is not told apart", label);
            std::printf("%s: bit-exact\n", label);
        }
        for (Span* t : {&sv, &ssvh}) dev.free(t->buf);
    }
    return 0;
}

/// stq_swiglu over `g` (u = 1) on the real op, or on the negative control (BenchStqSwigluFold: the same shader with the ln2 reduction as a folding driver evaluates it).
/// Returns false when the dispatch failed (a FAIL is printed); `got` has the outputs.
static bool run_swiglu(VulkanDevice& dev, bool fold, const std::vector<float>& g, std::vector<float>& got) {
    const int count = (int) g.size();
    Span sg = upload_floats(dev, g), su = upload_floats(dev, std::vector<float>((size_t) count, 1.0f)), so = zeros_floats(dev, count);
    Outcome o;
    if (!fold) o = dev.ops().stq_swiglu(dev, dev.queue(), sg, su, so, count, 0.0f);
    else {
        Binding b[3];
        o = dev.binding_of(sg.buf, b[0]);
        if (o.ok) o = dev.binding_of(su.buf, b[1]);
        if (o.ok) o = dev.binding_of(so.buf, b[2]);
        const uint32_t push[5] = {(uint32_t) count, 0u, 0u, 0u, 0u};   // count, the three offsets, limit 0.0f (all bits zero)
        if (o.ok) o = dev.dispatch(static_cast<VulkanQueue&>(dev.queue()), ShaderId::BenchStqSwigluFold, b, 3, push, sizeof push, (uint32_t) ((count + 255) / 256), 1);
    }
    CHECK_MSG(o.ok, "stq_swiglu%s sweep: %s", fold ? " (fold control)" : "", o.why.c_str());
    if (o.ok) got = download_floats(dev, so);
    for (Span* t : {&sg, &su, &so}) dev.free(t->buf);
    return o.ok;
}

/// The worst relative error of `got` against the double value of g / (1 + exp(-g)), and where.
static double swiglu_worst(const std::vector<float>& g, const std::vector<float>& got, double* at) {
    double worst = 0;
    for (size_t i = 0; i < g.size(); ++i) {
        const double x = (double) g[i], want = x / (1.0 + std::exp(-x));
        if (std::fabs(want) > 1e-37 && std::fabs((double) got[i] - want) / std::fabs(want) > worst) { worst = std::fabs((double) got[i] - want) / std::fabs(want); *at = x; }
    }
    return worst;
}

/// g at the points where k = roundEven(-g * log2 e) of exp_acc changes (-g = (n + 1/2) ln2, n = -126 .. 126), the float on each side and the one just beyond (inside -87 <= -g <= 88, the range
/// exp_acc covers), the two ends of that range (g = -88 is k = 127, g = 87 is k = -126) and -20, 20 (g = -87 and 88 are the next values in).
static std::vector<float> swiglu_k_points() {
    std::vector<float> g = {-88.0f, 87.0f, -87.0f, 88.0f, -20.0f, 20.0f};
    for (int n = -126; n <= 126; ++n) {
        const float x = (float) (((double) n + 0.5) * 0.69314718055994531);
        for (const float v : {std::nextafter(std::nextafter(x, 0.0f), 0.0f), std::nextafter(x, 0.0f), x, std::nextafter(x, 1e30f), std::nextafter(std::nextafter(x, 1e30f), 1e30f)}) {
            if (v >= -87.0f && v <= 88.0f) g.push_back(-v);
        }
    }
    return g;
}

static int mode_swiglu(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().stq_swiglu != nullptr, "stq_swiglu")) return 1;
    {   // the device's SwiGLU is exact enough that it does not move an integer code of the next rounding: against the double value, a dense sweep, u = 1
        const int count = 40001;
        std::vector<float> g((size_t) count);
        for (int i = 0; i < count; ++i) g[(size_t) i] = -20.0f + 40.0f * (float) i / (float) (count - 1);
        std::vector<float> got, fold;
        if (run_swiglu(dev, false, g, got)) {
            double at = 0;
            const double worst = swiglu_worst(g, got, &at);
            std::printf("stq_swiglu sweep of g in [-20, 20] (u = 1): worst relative error against the double value %.3g at g = %.4f (limit %.3g, %.2f ulp)\n", worst, at, kStqSwigluSweepTol, worst / 1.1920929e-7);
            CHECK_MSG(worst <= kStqSwigluSweepTol, "the device's silu is %.3g off the double value (limit %.3g)", worst, kStqSwigluSweepTol);
        }
        // the negative control: the same sweep through the shader whose reduction is the folded form. It must be over the limit on every driver, or the sweep could not have told the fold from the exact steps.
        if (run_swiglu(dev, true, g, fold)) {
            double at = 0;
            const double worst = swiglu_worst(g, fold, &at);
            std::printf("stq_swiglu fold control, same sweep: worst relative error %.3g at g = %.4f (%.2f ulp; it must be over the limit %.3g)\n", worst, at, worst / 1.1920929e-7, kStqSwigluSweepTol);
            CHECK_MSG(worst > kStqSwigluSweepTol, "the folded reduction is %.3g off, within the limit %.3g: the sweep does not tell it from the exact steps", worst, kStqSwigluSweepTol);
        }
    }
    {   // the ends of the range of k and the points where k changes
        const std::vector<float> g = swiglu_k_points();
        std::vector<float> got;
        if (run_swiglu(dev, false, g, got)) {
            double at = 0;
            const double worst = swiglu_worst(g, got, &at);
            std::printf("stq_swiglu at %zu points (g = -88, -87, 87, 88, -20, 20 and both sides of every change of k): worst relative error %.3g at g = %.6f (limit %.3g)\n", g.size(), worst, at, kStqSwigluSweepTol);
            CHECK_MSG(worst <= kStqSwigluSweepTol, "the device's silu at the ends and the changes of k is %.3g off the double value at g = %.6f (limit %.3g)", worst, at, kStqSwigluSweepTol);
        }
    }
    for (const float limit : {0.0f, 7.0f}) {
        const int count = 5000;
        std::vector<float> g = random_floats(count, -12.f, 12.f, 31), u = random_floats(count, -12.f, 12.f, 32), want((size_t) count);
        const cpu::SwiGlu glu{limit, 0.f, 0.f, false};
        for (int i = 0; i < count; ++i) want[(size_t) i] = cpu::swiglu(glu, g[(size_t) i], u[(size_t) i]);
        Span sg = upload_floats(dev, g), su = upload_floats(dev, u), so = zeros_floats(dev, count);
        const Outcome o = dev.ops().stq_swiglu(dev, dev.queue(), sg, su, so, count, limit);
        CHECK_MSG(o.ok, "stq_swiglu limit %g: %s", limit, o.why.c_str());
        if (o.ok) {
            const std::vector<float> got = download_floats(dev, so);
            double worst = 0;
            for (int i = 0; i < count; ++i) worst = std::max(worst, std::fabs((double) got[(size_t) i] - want[(size_t) i]) / std::max(std::fabs((double) want[(size_t) i]), 1e-6));
            CHECK_MSG(worst <= kStqSwigluRelTol, "stq_swiglu limit %g: worst rel %.3g > %.3g", limit, worst, kStqSwigluRelTol);
            std::printf("stq_swiglu limit %g: worst rel %.3g (tolerance %.3g)\n", limit, worst, kStqSwigluRelTol);
            if (limit > 0.f) {   // the limit bites: without it other values come out
                const cpu::SwiGlu none{0.f, 0.f, 0.f, false};
                bool differs = false;
                for (int i = 0; i < count && !differs; ++i) differs = std::fabs(cpu::swiglu(none, g[(size_t) i], u[(size_t) i]) - want[(size_t) i]) > 1e-3;
                CHECK_MSG(differs, "the limit is not told apart on this input");
            }
        }
        // in place over the gate
        const Outcome ip = dev.ops().stq_swiglu(dev, dev.queue(), sg, su, sg, count, limit);
        CHECK(ip.ok);
        if (ip.ok) CHECK(first_diff(download_floats(dev, sg), download_floats(dev, so)) < 0);
        for (Span* t : {&sg, &su, &so}) dev.free(t->buf);
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------------------------------ the expert

/// A blob [gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d] of the A3B widths at a rate.
struct Blob { std::vector<uint8_t> bytes; size_t m_gu, m_d, vec; };
static Blob make_blob(int type, uint32_t seed) {
    Blob b;
    b.m_gu = cpu::stq_pair_matrix_bytes(type, kA3bEmbd, kA3bFf);
    b.m_d = cpu::stq_pair_matrix_bytes(type, kA3bFf, kA3bEmbd);
    b.vec = 2 * (size_t) (2 * kA3bEmbd + 2 * kA3bFf + kA3bFf + kA3bEmbd);
    b.bytes.resize(2 * b.m_gu + b.m_d + b.vec);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < 2 * b.m_gu + b.m_d; ++i) b.bytes[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    uint8_t* v = b.bytes.data() + 2 * b.m_gu + b.m_d;
    const int n[6] = {kA3bEmbd, kA3bFf, kA3bEmbd, kA3bFf, kA3bFf, kA3bEmbd};
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < n[m]; ++i, v += 2) exl3_reference::put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
    return b;
}

/// The device's expert over the blob: prep, rows, finish, SwiGLU, prep, rows, finish, as the ops compose.
/// What one expert's chain needs: the blob, its shape, the type, the input and the results.
struct GpuExpert {
    Device& dev;
    const Span& blob;
    const Blob& b;
    int type;
    const std::vector<float>& x;
    int nt;
    float limit;
    std::vector<float>& h_out;
    std::vector<float>& y_out;
};

/// The chain of one expert on the device: the prep, the rows, the finish and the SwiGLU of the gate and the up, then the down's.
static bool gpu_expert(const GpuExpert& e) {
    const OpTable& ops = e.dev.ops();
    auto sub = [&](size_t byte_off, size_t bytes, Dtype dt) { Span s = e.blob; s.dtype = dt; s.offset = dt == Dtype::F16 ? byte_off / 2 : byte_off; s.count = dt == Dtype::F16 ? bytes / 2 : bytes; return s; };
    const size_t vb = 2 * e.b.m_gu + e.b.m_d, H = kA3bEmbd, F = kA3bFf;
    Span suh_g = sub(vb, 2 * H, Dtype::F16), svh_g = sub(vb + 2 * H, 2 * F, Dtype::F16), suh_u = sub(vb + 2 * (H + F), 2 * H, Dtype::F16),
         svh_u = sub(vb + 2 * (2 * H + F), 2 * F, Dtype::F16), suh_d = sub(vb + 4 * (H + F), 2 * F, Dtype::F16), svh_d = sub(vb + 4 * (H + F) + 2 * F, 2 * H, Dtype::F16);
    Span sx = upload_floats(e.dev, e.x);
    Span qg = zeros_ints(e.dev, (size_t) e.nt * H), dg = zeros_floats(e.dev, (size_t) e.nt * H / kBlock), qu = zeros_ints(e.dev, (size_t) e.nt * H), du = zeros_floats(e.dev, (size_t) e.nt * H / kBlock);
    Span g = zeros_floats(e.dev, (size_t) e.nt * F), u = zeros_floats(e.dev, (size_t) e.nt * F), hh = zeros_floats(e.dev, (size_t) e.nt * F);
    Span qd = zeros_ints(e.dev, (size_t) e.nt * F), dd = zeros_floats(e.dev, (size_t) e.nt * F / kBlock), y = zeros_floats(e.dev, (size_t) e.nt * H);
    Queue& q = e.dev.queue();
    bool ok = ops.stq_prep(e.dev, q, sx, suh_g, qg, dg, (int) H, e.nt).ok && ops.stq_prep(e.dev, q, sx, suh_u, qu, du, (int) H, e.nt).ok &&
              ops.stq_rows(e.dev, q, StqRowsArgs{.type = e.type, .trellis = sub(0, e.b.m_gu, Dtype::U8), .qi = qg, .d = dg, .out = g, .n_in = (int) H, .n_out = (int) F, .nt = e.nt}).ok &&
              ops.stq_rows(e.dev, q, StqRowsArgs{.type = e.type, .trellis = sub(e.b.m_gu, e.b.m_gu, Dtype::U8), .qi = qu, .d = du, .out = u, .n_in = (int) H, .n_out = (int) F, .nt = e.nt}).ok &&
              ops.stq_finish(e.dev, q, g, svh_g, (int) F, e.nt).ok && ops.stq_finish(e.dev, q, u, svh_u, (int) F, e.nt).ok &&
              ops.stq_swiglu(e.dev, q, g, u, hh, (int) (F * e.nt), e.limit).ok && ops.stq_prep(e.dev, q, hh, suh_d, qd, dd, (int) F, e.nt).ok &&
              ops.stq_rows(e.dev, q, StqRowsArgs{.type = e.type, .trellis = sub(2 * e.b.m_gu, e.b.m_d, Dtype::U8), .qi = qd, .d = dd, .out = y, .n_in = (int) F, .n_out = (int) H, .nt = e.nt}).ok && ops.stq_finish(e.dev, q, y, svh_d, (int) H, e.nt).ok;
    if (ok) { e.h_out = download_floats(e.dev, hh); e.y_out = download_floats(e.dev, y); }
    for (Span* t : {&sx, &qg, &dg, &qu, &du, &g, &u, &hh, &qd, &dd, &y}) e.dev.free(t->buf);
    return ok;
}

/// One rate of the experts: the CPU chain, the double reference and the device's chain.
static void expert_case(Device& dev, int n) {
    const int type = type_of(n);
    const Blob b = make_blob(type, 300 + n);
    cpu::NativeFmt f;
    std::string err;
    const float limit = n == 40 ? 7.0f : 0.0f;
    if (!cpu::native_fmt(type, type, kA3bEmbd, kA3bFf, f, err, limit)) { CHECK_MSG(false, "native_fmt n=%d: %s", n, err.c_str()); return; }
    CHECK(f.bytes == b.bytes.size());
    const int nt = 4;
    const std::vector<float> x = normal_inputs(nt, kA3bEmbd, 400 + n);
    // the CPU chain on this host: gate/up/SwiGLU rows, then the down rows
    std::vector<float> ff((size_t) nt * kA3bFf), want((size_t) nt * kA3bEmbd);
    std::vector<const float*> xp((size_t) nt);
    std::vector<float*> fp((size_t) nt), op((size_t) nt);
    std::vector<const float*> hp((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        xp[(size_t) t] = x.data() + (size_t) t * kA3bEmbd;
        fp[(size_t) t] = ff.data() + (size_t) t * kA3bFf;
        hp[(size_t) t] = fp[(size_t) t];
        op[(size_t) t] = want.data() + (size_t) t * kA3bEmbd;
    }
    cpu::stq_gu_rows(cpu::Exl3Isa::scalar, f, b.bytes.data(), xp.data(), nt, fp.data(), 0, kA3bFf);
    cpu::stq_down_rows(cpu::Exl3Isa::scalar, f, b.bytes.data(), hp.data(), nt, op.data(), 0, kA3bEmbd);
    // the double reference
    std::vector<float> g((size_t) kA3bEmbd * kA3bFf), u(g.size()), d(g.size());
    const struct { size_t at; int n_in, n_out; std::vector<float>& out; } parts[] = {{0, kA3bEmbd, kA3bFf, g}, {b.m_gu, kA3bEmbd, kA3bFf, u}, {2 * b.m_gu, kA3bFf, kA3bEmbd, d}};
    for (const auto& m : parts) cpu::stq_dequant_inner(type, b.bytes.data() + m.at, m.n_in, m.n_out, m.out.data());
    const uint8_t* v = b.bytes.data() + 2 * b.m_gu + b.m_d;
    std::vector<double> ref((size_t) nt * kA3bEmbd);
    for (int t = 0; t < nt; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * kA3bEmbd, x.begin() + (size_t) (t + 1) * kA3bEmbd), gg(kA3bFf), uu(kA3bFf), hh(kA3bFf);
        // gate, then up: each its matrix, its input signs and its output signs, one after another behind the blob
        const struct { const std::vector<float>& m; std::vector<double>& y; } halves[] = {{g, gg}, {u, uu}};
        for (size_t part = 0; part < 2; ++part) {
            const uint8_t* signs = v + part * 2 * (kA3bEmbd + kA3bFf);
            exl3_reference::matrix_d(halves[part].m, signs, signs + 2 * kA3bEmbd, kA3bEmbd, kA3bFf, xd.data(), halves[part].y.data());
        }
        for (int r = 0; r < kA3bFf; ++r) {
            double gv = gg[(size_t) r], uv = uu[(size_t) r];
            if (limit > 0.f) { gv = std::min(gv, (double) limit); uv = std::max(std::min(uv, (double) limit), -(double) limit); }
            hh[(size_t) r] = gv / (1.0 + std::exp(-gv)) * uv;
        }
        exl3_reference::matrix_d(d, v + 4 * (kA3bEmbd + kA3bFf), v + 4 * (kA3bEmbd + kA3bFf) + 2 * kA3bFf, kA3bFf, kA3bEmbd, hh.data(), ref.data() + (size_t) t * kA3bEmbd);
    }
    Span blob = upload_bytes(dev, b.bytes.data(), b.bytes.size());
    std::vector<float> h, y;
    const bool ran = gpu_expert(GpuExpert{dev, blob, b, type, x, nt, limit, h, y});
    CHECK_MSG(ran, "n=%d: an op of the chain refused", n);
    if (ran) {
        double num = 0, den = 0, num_ref = 0, den_ref = 0, row = 0;
        for (size_t i = 0; i < y.size(); ++i) { num += std::fabs((double) y[i] - want[i]); den += std::fabs((double) want[i]); num_ref += std::fabs((double) y[i] - ref[i]); den_ref += std::fabs(ref[i]); }
        for (int t = 0; t < nt; ++t) {
            double mean = 0;
            for (int i = 0; i < kA3bEmbd; ++i) mean += std::fabs(ref[(size_t) t * kA3bEmbd + i]) / kA3bEmbd;
            for (int i = 0; i < kA3bEmbd; ++i) {
                const size_t k = (size_t) t * kA3bEmbd + i;
                row = std::max(row, std::fabs((double) y[k] - ref[k]) / std::fmax(std::fabs(ref[k]), mean + 1e-30));
            }
        }
        const double rel_cpu = num / (den + 1e-30), rel_ref = num_ref / (den_ref + 1e-30);
        CHECK_MSG(rel_cpu <= kStqExpertCpuRelTol, "n=%d: against the CPU chain rel %.3g > %.3g", n, rel_cpu, kStqExpertCpuRelTol);
        CHECK_MSG(rel_ref < kStqExpertRelTol && row < kStqExpertRowTol, "n=%d: against the double reference rel %.3g row %.3g", n, rel_ref, row);
        std::printf("stq expert n=%d limit %g: vs CPU chain rel %.3g (tolerance %.3g); vs double reference rel %.3g row %.3g (tolerances %.3g %.3g)\n", n,
                limit, rel_cpu, kStqExpertCpuRelTol, rel_ref, row, kStqExpertRelTol, kStqExpertRowTol);
        // every token position of every group size is bit-identical to the token alone
        for (const int g_nt : {1, 3, kStqMaxTokens}) {
            std::vector<float> xs((size_t) g_nt * kA3bEmbd);
            for (int t = 0; t < g_nt; ++t) std::memcpy(xs.data() + (size_t) t * kA3bEmbd, x.data() + (size_t) (g_nt - 1 - t) % nt * kA3bEmbd, kA3bEmbd * sizeof(float));
            std::vector<float> hg, yg;
            if (!gpu_expert(GpuExpert{dev, blob, b, type, xs, g_nt, limit, hg, yg})) { CHECK_MSG(false, "n=%d nt=%d: refused", n, g_nt); return; }
            for (int t = 0; t < g_nt; ++t) {
                std::vector<float> xa(xs.begin() + (size_t) t * kA3bEmbd, xs.begin() + (size_t) (t + 1) * kA3bEmbd), ha, ya;
                if (!gpu_expert(GpuExpert{dev, blob, b, type, xa, 1, limit, ha, ya})) return;
                CHECK_MSG(same_bits(yg.data() + (size_t) t * kA3bEmbd, ya.data(), kA3bEmbd), "n=%d: token %d of %d differs from the token alone", n, t, g_nt);
            }
        }
    }
    dev.free(blob.buf);
}

static int mode_expert(Device& dev) {
    for (const char* name : {"stq_prep", "stq_rows", "stq_finish", "stq_swiglu"}) {
        const OpTable& t = dev.ops();
        const bool present = !std::strcmp(name, "stq_prep") ? t.stq_prep != nullptr : !std::strcmp(name, "stq_rows") ? t.stq_rows != nullptr
                           : !std::strcmp(name, "stq_finish") ? t.stq_finish != nullptr : t.stq_swiglu != nullptr;
        if (!op_present(dev, present, name)) return 1;
    }
    for (const int n : {28, 40, 56}) expert_case(dev, n);
    return 0;
}

// ------------------------------------------------------------------------------------------------------------------------ refusals

static int mode_refusals(Device& dev) {
    const OpTable& t = dev.ops();
    if (!op_present(dev, t.stq_prep && t.stq_rows && t.stq_finish && t.stq_swiglu, "the stq ops")) return 1;
    std::vector<uint8_t> h(1024 * 2, 0), trell(4096, 0);
    Span x = zeros_floats(dev, 4096), hs = upload_bytes(dev, h.data(), h.size(), Dtype::F16), qi = zeros_ints(dev, 4096), d = zeros_floats(dev, 64),
         w = upload_bytes(dev, trell.data(), trell.size()), out = zeros_floats(dev, 4096);
    Queue& q = dev.queue();
    auto refused = [&](const Outcome& o, const char* part) { CHECK_MSG(!o.ok && has(o.why, part), "expected a refusal naming \"%s\", got ok=%d \"%s\"", part, (int) o.ok, o.why.c_str()); };
    refused(t.stq_prep(dev, q, x, hs, qi, d, 100, 1), "128");                              // not whole blocks
    refused(t.stq_prep(dev, q, x, hs, qi, d, 128, 0), "tokens");                           // no tokens
    refused(t.stq_prep(dev, q, x, hs, qi, d, 128, kStqMaxTokens + 1), "tokens");           // too many
    refused(t.stq_prep(dev, q, x, hs, qi, d, 1024, 5), "x");                               // x holds 4096, needs 5120
    Span f16x = x;
    f16x.dtype = Dtype::F16;
    refused(t.stq_prep(dev, q, f16x, hs, qi, d, 128, 1), "x");                             // x is not f32
    refused(t.stq_prep(dev, q, x, x, qi, d, 128, 1), "suh");                               // suh is not f16
    refused(t.stq_prep(dev, q, x, hs, x, d, 128, 1), "qi");                                // qi is not i32
    refused(t.stq_rows(dev, q, StqRowsArgs{.type = kStqTypeBase - 1, .trellis = w, .qi = qi, .d = d, .out = out, .n_in = 128, .n_out = 16, .nt = 1}), "type");      // below the first rate
    for (int type = 213; type <= 227; ++type)                                              // above the last: the engine's own kernels read these
        refused(t.stq_rows(dev, q, StqRowsArgs{.type = type, .trellis = w, .qi = qi, .d = d, .out = out, .n_in = 128, .n_out = 16, .nt = 1}), ("type " + std::to_string(type)).c_str());
    refused(t.stq_rows(dev, q, StqRowsArgs{.type = kStqTypeBase, .trellis = w, .qi = qi, .d = d, .out = out, .n_in = 100, .n_out = 16, .nt = 1}), "128");           // n_in
    refused(t.stq_rows(dev, q, StqRowsArgs{.type = kStqTypeBase, .trellis = w, .qi = qi, .d = d, .out = out, .n_in = 128, .n_out = 20, .nt = 1}), "16");            // n_out
    refused(t.stq_rows(dev, q, StqRowsArgs{.type = kStqTypeBase, .trellis = w, .qi = qi, .d = d, .out = out, .n_in = 128, .n_out = 16, .nt = 0}), "tokens");
    refused(t.stq_rows(dev, q, StqRowsArgs{.type = type_of(64), .trellis = w, .qi = qi, .d = d, .out = out, .n_in = 128, .n_out = 16 * 64, .nt = 1}), "trellis");   // the matrix is 65536 bytes, the span holds 4096
    Span w3 = w;
    w3.offset = 3;
    refused(t.stq_rows(dev, q, StqRowsArgs{.type = kStqTypeBase, .trellis = w3, .qi = qi, .d = d, .out = out, .n_in = 128, .n_out = 16, .nt = 1}), "trellis");      // a trellis starts on a word
    refused(t.stq_finish(dev, q, x, hs, 64, 1), "128");
    refused(t.stq_finish(dev, q, x, hs, 256, kStqMaxTokens + 1), "tokens");
    refused(t.stq_finish(dev, q, x, hs, 1024, 5), "v");
    refused(t.stq_swiglu(dev, q, x, x, x, -1, 0.f), "count");
    refused(t.stq_swiglu(dev, q, x, x, x, 16, -1.0f), "limit");
    refused(t.stq_swiglu(dev, q, x, x, x, 16, std::nanf("")), "limit");
    refused(t.stq_swiglu(dev, q, x, x, x, 8192, 0.f), "gate");
    for (Span* s : {&x, &hs, &qi, &d, &w, &out}) dev.free(s->buf);
    return 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s, subgroup size %u (a CI stand-in when it is lavapipe: these are correctness runs, not performance)\n", dev.desc().name.c_str(),
                dev.desc().caps.subgroup_size);
    if (mode == "prep") mode_prep(dev);
    else if (mode == "rows") { skip_without_fused_fma(dev); mode_rows(dev); }
    else if (mode == "finish") mode_finish(dev);
    else if (mode == "swiglu") mode_swiglu(dev);
    else if (mode == "expert") mode_expert(dev);
    else if (mode == "refusals") mode_refusals(dev);
    else { std::printf("usage: vulkan_stq_parity prep | rows | finish | swiglu | expert | refusals\n"); return 2; }
    return finish("vulkan_stq_parity");
}
