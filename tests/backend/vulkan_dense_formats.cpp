// tests/backend/vulkan_dense_formats.cpp - the dense formats of Qwen4-class packs on the Vulkan backend (T2b) and the activation rounding
// the routed expert rows read: quantize_q8_0, matvec_i8_rows, matvec_fp8_rows, matvec_bf16, head_i8_w8a8, iq4nl_dequant_rows.
//
// Run by ctest as `vulkan_dense_formats <op>`. An op the table leaves null is a FAIL named "not implemented", never a skip.
// Where the contract is exact the test asserts exact bits (the Q8_0 blocks against the engine's CPU quantizer, the int8 head against a host
// int32 reference, the IQ4_NL rows against ggml's dequantiser); where the device sums in f32 in another order the bound is a named
// relative tolerance. Each op has falsifiers: a wrong reading (the neighbouring row's scale, a missing sign, the other nibble order, an
// activation scale one ulp off, the other rounding of a tie) must give other bits than the right one on the constructed input, so
// a shader that read that way would fail the same comparison.
#include "vulkan_test_util.hpp"

#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace vkt;

static constexpr double kDenseRelTol = 2e-5;   // |got - ref| / (sum |terms|): f32 accumulation in the device's order against double

// ---------------------------------------------------------------------------------------------------------------- helpers

static Span upload_padded_bytes(Device& d, const std::vector<uint8_t>& v, size_t pad_to = 0, uint8_t fill = 0xAB) {
    std::vector<uint8_t> padded;
    if (v.size() < pad_to) { padded = v; padded.resize(pad_to, fill); }
    Span s = upload_bytes(d, padded.empty() ? v : padded);   // no copy of a large table unless it is padded
    s.count = v.size();
    return s;
}

static std::vector<uint8_t> download_bytes(Device& d, const Buffer& b, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    Outcome o = d.sync();
    if (o.ok) o = d.download(b, 0, v.data(), bytes, d.queue());
    if (!o.ok) { std::printf("FAIL: download_bytes: %s\n", o.why.c_str()); ++g_fail; }
    return v;
}



static float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// E4M3 as the shaders and ggml decode it (the NaN code reads as 0), written with ldexp: independent of the shader's bit arithmetic
static double e4m3_ref(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return 0.0;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (c & 0x80) ? -v : v;
}

#if BASALT_MOE_ORACLE   // the engine's CPU quantizer is the oracle, so it needs kernels_cpu (cmake/kernels_cpu_host.cmake on a host-only build)
// ------------------------------------------------------------------------------------------------------------- quantize_q8_0

struct Q8Out { std::vector<uint8_t> bytes; std::vector<float> rounded; };

// the engine's activation quantizer on this host (the CPU build's own: ggml's from_float of this architecture, which rounds a tie to even
// as the x86 build's does) over rows of n, and the f32 values a Q8_0 dot reads back
static Q8Out q8_reference(const std::vector<float>& x, int rows, int n) {
    Q8Out o;
    const size_t blocks = (size_t) rows * n / 32;
    o.bytes.resize(blocks * 34);
    o.rounded.resize(x.size());
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x.data(), o.bytes.data(), (int64_t) x.size());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(o.bytes.data(), o.rounded.data(), (int64_t) x.size());
    return o;
}

// the same quantiser with one thing changed, to show the constructed input tells it from the right one: `half_even` false is ggml's scalar
// reference rule (halves away from zero, which the optimised quantizers of both architectures do not follow)
static std::vector<uint8_t> q8_wrong(const std::vector<float>& x, bool half_even, bool amax_ulp) {
    std::vector<uint8_t> out(x.size() / 32 * 34);
    for (size_t b = 0; b < x.size() / 32; ++b) {
        float amax = 0;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b * 32 + j]));
        if (amax_ulp) amax = std::nextafter(amax, std::numeric_limits<float>::infinity());
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = to_half(d);
        std::memcpy(&out[b * 34], &dh, 2);
        for (int j = 0; j < 32; ++j) {
            const float t = x[b * 32 + j] * id;
            out[b * 34 + 2 + j] = (uint8_t) (int8_t) (half_even ? std::nearbyint(t) : std::round(t));
        }
    }
    return out;
}

/// The constructed input: a zero block, a tiny and a huge block, and a block whose values sit on exact ties.
static std::vector<float> quantize_input(int rows, int n) {
    std::vector<float> x = random_floats((size_t) rows * n, -3.0f, 3.0f, 40 + n);
    // a zero block (d = 0), a tiny and a huge block, and a block whose values sit on exact ties: amax = 127 * 2^-3 makes d = 2^-3
    // exactly, so (m + 0.5) * d / d is exactly m + 0.5, where ggml's rounding goes away from zero
    // a zero block (d = 0), a tiny and a huge block, and a block whose values sit on exact ties: amax = 127 * 2^-3 makes d = 2^-3
    // exactly, so (m + 0.5) * d / d is exactly m + 0.5, where ggml's rounding goes away from zero
    for (int j = 0; j < 32; ++j) x[j] = 0.0f;
    for (int j = 0; j < 32 && 64 <= (int) x.size(); ++j) x[32 + j] = (j % 2 ? -1.0f : 1.0f) * 1e-20f * (float) (j + 1);
    for (int j = 0; j < 32 && 96 <= (int) x.size(); ++j) x[64 + j] = (j % 2 ? -1.0f : 1.0f) * 1e4f * (float) (j + 1);
    if (n >= 128) {
        for (int j = 0; j < 32; ++j) x[96 + j] = ((float) (j * 4 % 126) + 0.5f) * 0.125f * (j % 3 == 0 ? -1.0f : 1.0f);
        x[96 + 5] = 127.0f * 0.125f;
    }
    return x;
}

/// The quantizer with each output alone: the codes, then the rounded values.
static void quantize_each_output(Device& dev, Span& sx, Span& sr, const std::vector<float>& x, int rows, int n, size_t qbytes,
                                const Q8Out& ref) {
    {
        Span none = sr;
        none.count = 0;
        Span sr2 = scratch_floats(dev, x.size());
        Span sq2 = upload_bytes(dev, std::vector<uint8_t>(qbytes, 0x22));
        Span q82 = sq2;
        q82.dtype = Dtype::Q8_0;
        q82.count = (uint64_t) rows * n;
        Span nq = q82;
        nq.count = 0;
        CHECK(dev.ops().quantize_q8_0(dev, dev.queue(), sx, q82, none, rows, n).ok);
        CHECK(dev.ops().quantize_q8_0(dev, dev.queue(), sx, nq, sr2, rows, n).ok);
        CHECK(download_bytes(dev, sq2.buf, qbytes) == ref.bytes);
        CHECK(same_bits(download_floats(dev, sr2).data(), ref.rounded.data(), x.size()));
        for (Span* t : {&sr2, &sq2}) dev.free(t->buf);
    }
}

/// The falsifiers: the other tie rule and an amax one ulp high give other bytes on the constructed blocks.
static void quantize_falsifiers(const std::vector<float>& x, int rows, int n, const Q8Out& ref, const char* label) {
    if (n >= 128 && rows >= 3) {
        const std::vector<uint8_t> away = q8_wrong(x, false, false), ulp = q8_wrong(x, true, true);
        CHECK_MSG(away != ref.bytes, "%s: rounding halves away from zero is not told from the engine's on this input", label);
        CHECK_MSG(ulp != ref.bytes, "%s: an amax one ulp high is not told from the engine's on this input", label);
        CHECK(q8_wrong(x, true, false) == ref.bytes);   // the stand-in with nothing changed is the engine's
    }
}

static void quantize_shape(Device& dev, int rows, int n) {
    const std::vector<float> x = quantize_input(rows, n);
    const Q8Out ref = q8_reference(x, rows, n);
    const size_t blocks = (size_t) rows * n / 32, qbytes = blocks * 34;
    char label[64];
    std::snprintf(label, sizeof label, "quantize_q8_0 rows=%d n=%d", rows, n);
    // the Q8_0 span sits inside a larger buffer: the bytes past it must stay as they were (an odd block count ends mid-word)
    bool ok = true;
    Span sx = upload_floats(dev, x, &ok), sr = scratch_floats(dev, x.size());
    Span sq = upload_padded_bytes(dev, std::vector<uint8_t>(qbytes, 0x11), qbytes + 64);
    Span q8 = sq;
    q8.dtype = Dtype::Q8_0;
    q8.count = (uint64_t) rows * n;
    Outcome o = dev.ops().quantize_q8_0(dev, dev.queue(), sx, q8, sr, rows, n);
    CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
    if (o.ok) {
        const std::vector<uint8_t> got = download_bytes(dev, sq.buf, qbytes + 64);
        const size_t bad = (size_t) (std::mismatch(got.begin(), got.begin() + (std::ptrdiff_t) qbytes, ref.bytes.begin()).first - got.begin());
        CHECK_MSG(bad == qbytes, "%s: the Q8_0 bytes differ from the engine's CPU quantizer, first at byte %zu", label, bad);
        bool tail_ok = true;
        for (size_t i = qbytes; i < qbytes + 64; ++i) tail_ok = tail_ok && got[i] == 0xAB;
        CHECK_MSG(tail_ok, "%s: bytes past the span were written", label);
        const std::vector<float> r = download_floats(dev, sr);
        size_t first = 0;
        while (first < r.size() && same_bits(&r[first], &ref.rounded[first], 1)) ++first;
        CHECK_MSG(first == r.size(), "%s: the rounded f32 values differ from d * q, first at %zu (got %g, want %g)", label, first, first < r.size() ? r[first] : 0.0f,
              first < r.size() ? ref.rounded[first] : 0.0f);
        std::printf("%s: bytes and rounded values identical to the engine's CPU quantizer\n", label);
    }
    quantize_each_output(dev, sx, sr, x, rows, n, qbytes, ref);
    quantize_falsifiers(x, rows, n, ref, label);
    for (Span* t : {&sx, &sr, &sq}) dev.free(t->buf);
}

// the refusals of the quantizer: no output asked for, and a width that is not a multiple of 32
static void quantize_refusals(Device& dev) {
    Span x = scratch_floats(dev, 64);
    Span none = x;
    none.count = 0;
    expect_refusal(dev.ops().quantize_q8_0(dev, dev.queue(), x, none, none, 1, 64), "output");
    expect_refusal(dev.ops().quantize_q8_0(dev, dev.queue(), x, none, x, 1, 40), "32");
    dev.free(x.buf);
}

static int mode_quantize(Device& dev) {
    if (!op_present(dev, dev.ops().quantize_q8_0 != nullptr, "quantize_q8_0")) return 1;
    struct Shape { int rows, n; };
    for (const Shape s : {Shape{7, 2048}, Shape{3, 96}, Shape{1, 32}, Shape{4, 512}}) quantize_shape(dev, s.rows, s.n);
    quantize_refusals(dev);
    return 0;
}

#endif   // BASALT_MOE_ORACLE

// ---------------------------------------------------------------------------------------------- the row-scaled matvecs

// y[r] against sum_k w(r, k) * x[k] * scale(r) in double; `mag` the sum of the absolute terms
static double worst_rel(const std::vector<float>& got, int rows, const std::vector<double>& ref, const std::vector<double>& mag) {
    double worst = 0;
    for (int r = 0; r < rows; ++r) worst = std::max(worst, std::fabs((double) got[r] - ref[r]) / std::max(mag[r], 1e-30));
    return worst;
}

template <typename W, typename S>
static void ref_rows(int rows, int K, const std::vector<float>& x, W weight, S scale, std::vector<double>& ref, std::vector<double>& mag) {
    ref.assign(rows, 0.0);
    mag.assign(rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double a = 0, m = 0;
        for (int k = 0; k < K; ++k) { const double t = weight(r, k) * (double) x[k]; a += t; m += std::fabs(t); }
        ref[r] = a * scale(r);
        mag[r] = m * std::fabs(scale(r));
    }
}

// the top half of the float's bits: its bf16 rounded toward zero
static uint16_t bf16_truncated(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) (u >> 16);
}

// the rows and the width of a matvec case
struct RowsK { int rows, K; };

// the worst relative error of the rows of a matvec against the dot product in double: `weight(r, k)` is row r's weight at k, `scale(r)` the row's scale
template <class W, class S>
static double worst_rows(const std::vector<float>& got, int rows, int K, const std::vector<float>& x, W weight, S scale) {
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        double a = 0, m = 0;
        for (int k = 0; k < K; ++k) { const double t = weight(r, k) * x[k]; a += t; m += std::fabs(t); }
        worst = std::max(worst, std::fabs((double) got[r] - a * scale(r)) / std::max(m * scale(r), 1e-30));
    }
    return worst;
}

// the cases of a matvec mode: its op must exist, and each case gets a generator seeded by its width; `body(s, rng)` runs it
template <class Body>
static int for_each_case(Device& dev, bool present, const char* op, std::initializer_list<RowsK> shapes, int seed, Body body) {
    if (!op_present(dev, present, op)) return 1;
    for (const RowsK& s : shapes) {
        std::mt19937 rng(seed + s.K);
        body(s, rng);
    }
    return 0;
}

// the output of a matvec of the case `op rows K`, reported: a failure of the op, else its worst relative error against the reference that `reference(ref, mag)` computes
struct RowsReport {
    char label[64];
    std::vector<float> got;
    std::vector<double> mag;
    bool ok = false;
};

template <class W, class S, class Run>
static RowsReport report_matvec(Device& dev, const char* op, const RowsK& s, const Span& sy, const std::vector<float>& x, W weight, S scale, Run run) {
    const Outcome o = run();
    RowsReport r;
    std::snprintf(r.label, sizeof r.label, "%s rows=%d K=%d", op, s.rows, s.K);
    CHECK_MSG(o.ok, "%s: %s", r.label, o.why.c_str());
    r.ok = o.ok;
    if (!o.ok) return r;
    r.got = download_floats(dev, sy);
    std::vector<double> ref;
    ref_rows(s.rows, s.K, x, weight, scale, ref, r.mag);
    const double worst = worst_rel(r.got, s.rows, ref, r.mag);
    CHECK_MSG(worst <= kDenseRelTol, "%s: worst rel %.3g > %.3g", r.label, worst, kDenseRelTol);
    std::printf("%s: worst rel %.3g (tolerance %.3g)\n", r.label, worst, kDenseRelTol);
    return r;
}

// the output of a matvec over a windowed matrix: a failure of the op, else its worst relative error against the dot products in double
/// What a windowed matvec is compared with: the op's outcome, its result and the rows it should have.
struct Windowed {
    Device& dev;
    const char* op = "";
    int rows = 0, K = 0;
    Outcome o;
    Span sy;
    const std::vector<float>& x;
};

// the output of a matvec over a windowed matrix: a failure of the op, else its worst relative error against the dot products in double
template <class W, class S>
static void report_windowed(const Windowed& w, W weight, S scale) {
    CHECK_MSG(w.o.ok, "windowed %s: %s", w.op, w.o.why.c_str());
    if (!w.o.ok) return;
    const double worst = worst_rows(download_floats(w.dev, w.sy), w.rows, w.K, w.x, weight, scale);
    CHECK_MSG(worst <= kDenseRelTol, "windowed %s: worst rel %.3g > %.3g", w.op, worst, kDenseRelTol);
    std::printf("%s over %d rows: worst rel %.3g\n", w.op, w.rows, worst);
}

static int mode_i8(Device& dev) {
    if (const int rc = for_each_case(dev, dev.ops().matvec_i8_rows != nullptr, "matvec_i8_rows", {RowsK{512, 2048}, RowsK{37, 100}, RowsK{2048, 512}}, 11, [&](const RowsK& s, std::mt19937& rng) {
        std::vector<uint8_t> w((size_t) s.rows * s.K + (size_t) s.rows * 4);
        std::vector<int8_t> codes((size_t) s.rows * s.K);
        for (int8_t& c : codes) c = (int8_t) ((int) (rng() % 256) - 128);   // every code, -128 too
        std::memcpy(w.data(), codes.data(), codes.size());
        std::vector<float> scales(s.rows);
        std::uniform_real_distribution<float> ud(0.001f, 0.05f);
        for (float& v : scales) v = ud(rng);
        std::memcpy(w.data() + codes.size(), scales.data(), scales.size() * 4);
        const std::vector<float> x = random_floats(s.K, -2.0f, 2.0f, 12);
        Span sw = upload_bytes(dev, w), sx = upload_floats(dev, x), sy = scratch_floats(dev, s.rows);
        const RowsReport rep = report_matvec(dev, "matvec_i8_rows", s, sy, x, [&](int r, int k) { return (double) codes[(size_t) r * s.K + k]; }, [&](int r) { return (double) scales[r]; }, [&] { return dev.ops().matvec_i8_rows(dev, dev.queue(), sw, sx, sy, s.rows, s.K); });
        if (rep.ok) {
            const std::vector<float>& got = rep.got;
            const std::vector<double>& mag = rep.mag;
            const char* label = rep.label;
            // falsifiers: the neighbouring row's scale, and the codes read unsigned, are far outside the bound
            std::vector<double> r2, m2, r3, m3;
            ref_rows(s.rows, s.K, x, [&](int r, int k) { return (double) codes[(size_t) r * s.K + k]; }, [&](int r) { return (double) scales[(r + 1) % s.rows]; }, r2, m2);
            ref_rows(s.rows, s.K, x, [&](int r, int k) { return (double) (uint8_t) codes[(size_t) r * s.K + k]; }, [&](int r) { return (double) scales[r]; }, r3, m3);
            CHECK_MSG(worst_rel(got, s.rows, r2, mag) > 100 * kDenseRelTol, "%s: a neighbour's scale is not told apart", label);
            CHECK_MSG(worst_rel(got, s.rows, r3, mag) > 100 * kDenseRelTol, "%s: unsigned codes are not told apart", label);
        }
        for (Span* t : {&sw, &sx, &sy}) dev.free(t->buf);
    })) return rc;
    {   // refusals
        Span x = scratch_floats(dev, 64);
        Span w = upload_bytes(dev, std::vector<uint8_t>(64 * 4 + 64 * 4));
        expect_refusal(dev.ops().matvec_i8_rows(dev, dev.queue(), w, x, x, 64, 6), "K");
        expect_refusal(dev.ops().matvec_i8_rows(dev, dev.queue(), w, x, x, 64, 8), "w");   // codes 512 bytes + scales 256: the span holds 512
        dev.free(x.buf);
        dev.free(w.buf);
    }
    return 0;
}

static int mode_fp8(Device& dev) {
    return for_each_case(dev, dev.ops().matvec_fp8_rows != nullptr, "matvec_fp8_rows", {RowsK{256, 2048}, RowsK{64, 8192}, RowsK{33, 100}}, 21, [&](const RowsK& s, std::mt19937& rng) {
        std::vector<uint8_t> codes((size_t) s.rows * s.K);
        for (uint8_t& c : codes) {
            c = (uint8_t) rng();
            if (rng() % 64 == 0) c = "\x00\x7f\xff\x80\x01\x77"[rng() % 6];   // zero, the NaN codes, the smallest subnormal, near the largest
        }
        std::vector<uint16_t> scales(s.rows);
        std::vector<float> scale_f(s.rows);
        for (int r = 0; r < s.rows; ++r) {   // BF16 row scales: the top half of an f32 around 1e-2, some negative
            const float v = (r % 5 == 0 ? -1.0f : 1.0f) * (0.002f + 0.0001f * (float) (r % 37));
            scales[r] = bf16_truncated(v);
            scale_f[r] = bf16_to_f32(scales[r]);
        }
        const std::vector<float> x = random_floats(s.K, -2.0f, 2.0f, 13);
        Span sc = upload_bytes(dev, codes), sx = upload_floats(dev, x), sy = scratch_floats(dev, s.rows);
        std::vector<uint8_t> sbytes(scales.size() * 2);
        std::memcpy(sbytes.data(), scales.data(), sbytes.size());
        Span ss = upload_bytes(dev, sbytes);
        ss.dtype = Dtype::BF16;
        ss.count = scales.size();
        const RowsReport rep = report_matvec(dev, "matvec_fp8_rows", s, sy, x, [&](int r, int k) { return e4m3_ref(codes[(size_t) r * s.K + k]); }, [&](int r) { return (double) scale_f[r]; }, [&] { return dev.ops().matvec_fp8_rows(dev, dev.queue(), sc, ss, sx, sy, s.rows, s.K); });
        if (rep.ok) {
            const std::vector<float>& got = rep.got;
            const std::vector<double>& mag = rep.mag;
            const char* label = rep.label;
            std::vector<double> r2, m2;
            // falsifiers: the neighbouring row's scale; the sign bit ignored
            ref_rows(s.rows, s.K, x, [&](int r, int k) { return e4m3_ref(codes[(size_t) r * s.K + k]); }, [&](int r) { return (double) scale_f[(r ^ 1) < s.rows ? (r ^ 1) : r]; }, r2, m2);
            CHECK_MSG(worst_rel(got, s.rows, r2, mag) > 100 * kDenseRelTol, "%s: a neighbour's scale is not told apart", label);
            ref_rows(s.rows, s.K, x, [&](int r, int k) { return std::fabs(e4m3_ref(codes[(size_t) r * s.K + k])); }, [&](int r) { return (double) scale_f[r]; }, r2, m2);
            CHECK_MSG(worst_rel(got, s.rows, r2, mag) > 100 * kDenseRelTol, "%s: an ignored sign is not told apart", label);
        }
        for (Span* t : {&sc, &sx, &sy, &ss}) dev.free(t->buf);
    });
}

static int mode_bf16(Device& dev) {
    return for_each_case(dev, dev.ops().matvec_bf16 != nullptr, "matvec_bf16", {RowsK{128, 2048}, RowsK{33, 1001}, RowsK{4096, 64}}, 31, [&](const RowsK& s, std::mt19937& rng) {
        std::vector<uint16_t> h((size_t) s.rows * s.K);
        std::vector<float> wf(h.size());
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < h.size(); ++i) {
            const float v = nd(rng);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            h[i] = (uint16_t) (u >> 16);   // truncation: whatever 16 bits, the op widens them
            wf[i] = bf16_to_f32(h[i]);
        }
        std::vector<uint8_t> bytes(h.size() * 2);
        std::memcpy(bytes.data(), h.data(), bytes.size());
        const std::vector<float> x = random_floats(s.K, -2.0f, 2.0f, 14);
        Span sw = upload_bytes(dev, bytes);
        sw.dtype = Dtype::BF16;
        sw.count = h.size();
        Span sx = upload_floats(dev, x), sy = scratch_floats(dev, s.rows);
        const RowsReport rep = report_matvec(dev, "matvec_bf16", s, sy, x, [&](int r, int k) { return (double) wf[(size_t) r * s.K + k]; }, [](int) { return 1.0; }, [&] { return dev.ops().matvec_bf16(dev, dev.queue(), sw, sx, sy, s.rows, s.K); });
        if (rep.ok) {
            const std::vector<float>& got = rep.got;
            const std::vector<double>& mag = rep.mag;
            const char* label = rep.label;
            std::vector<double> r2, m2;
            // falsifier: the two halves of each word swapped
            ref_rows(s.rows, s.K, x, [&](int r, int k) { const size_t e = (size_t) r * s.K + k; return (double) wf[(e ^ 1) < wf.size() ? (e ^ 1) : e]; }, [](int) { return 1.0; }, r2, m2);
            CHECK_MSG(worst_rel(got, s.rows, r2, mag) > 100 * kDenseRelTol, "%s: swapped halves are not told apart", label);
        }
        for (Span* t : {&sw, &sx, &sy}) dev.free(t->buf);
    });
}

// ------------------------------------------------------------------------------------------------------------------ head

// the int8 head's arithmetic on the host: one scale a column, rint to nearest even, an exact int32 sum, then (float) acc * s * row scale
struct HeadVariant { bool away = false; bool scale_ulp = false; bool other_order = false; };

static std::vector<float> head_reference(const std::vector<int8_t>& codes, const std::vector<float>& sw, const std::vector<float>& x, int rows, int n_in, int ncols,
                                         HeadVariant v = {}) {
    std::vector<float> y((size_t) ncols * rows);
    for (int t = 0; t < ncols; ++t) {
        const float* xr = &x[(size_t) t * n_in];
        float amax = 0.0f;
        for (int k = 0; k < n_in; ++k) amax = std::fmax(amax, std::fabs(xr[k]));
        const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
        const float s_used = v.scale_ulp ? std::nextafter(s, std::numeric_limits<float>::infinity()) : s;
        std::vector<int> q(n_in);
        for (int k = 0; k < n_in; ++k) {
            const float tq = xr[k] * inv;
            q[k] = std::max(-127, std::min(127, (int) (v.away ? std::round(tq) : std::nearbyint(tq))));
        }
        for (int r = 0; r < rows; ++r) {
            int32_t acc = 0;
            for (int k = 0; k < n_in; ++k) acc += q[k] * (int) codes[(size_t) r * n_in + k];
            const float a = (float) acc;
            y[(size_t) t * rows + r] = v.other_order ? a * (s_used * sw[r]) : (a * s_used) * sw[r];
        }
    }
    return y;
}

// matvec_tokens: every token's rows are the single-row op's, bit for bit (all three formats, 1, 3 and 16 tokens; the weights are read once for the tokens, not once a token)
/// The weights of the tokens' matvecs: the three formats' planes and their scales.
struct TokenWeights {
    Span s8, sc, ssb, swb;
};

/// The planes of the three formats and their scales.
static TokenWeights token_weights(Device& dev, const RowsK& s, std::mt19937& rng) {
    // the i8 plane: codes then f32 scales
    std::vector<uint8_t> w8((size_t) s.rows * s.K + (size_t) s.rows * 4);
    for (size_t i = 0; i < (size_t) s.rows * s.K; ++i) w8[i] = (uint8_t) rng();
    std::vector<float> sc8(s.rows);
    for (float& v : sc8) v = 0.001f + 0.0001f * (float) (rng() % 100);
    std::memcpy(w8.data() + (size_t) s.rows * s.K, sc8.data(), sc8.size() * 4);
    // fp8 codes and bf16 row scales
    std::vector<uint8_t> c8((size_t) s.rows * s.K);
    for (uint8_t& c : c8) c = (uint8_t) rng();
    std::vector<uint16_t> sb(s.rows);
    for (int r = 0; r < s.rows; ++r) { const float v = 0.002f + 0.0001f * (float) (r % 37); sb[r] = bf16_truncated(v); }
    std::vector<uint8_t> sbytes(sb.size() * 2);
    std::memcpy(sbytes.data(), sb.data(), sbytes.size());
    // bf16 rows
    std::vector<uint16_t> wb((size_t) s.rows * s.K);
    for (uint16_t& h : wb) { const float v = (float) ((int) (rng() % 2000) - 1000) / 700.0f; h = bf16_truncated(v); }
    std::vector<uint8_t> wbytes(wb.size() * 2);
    std::memcpy(wbytes.data(), wb.data(), wbytes.size());
    Span s8 = upload_bytes(dev, w8), sc = upload_bytes(dev, c8), ssb = upload_bytes(dev, sbytes), swb = upload_bytes(dev, wbytes);
    ssb.dtype = Dtype::BF16; ssb.count = sb.size();
    swb.dtype = Dtype::BF16; swb.count = wb.size();
    return TokenWeights{s8, sc, ssb, swb};
}

/// One format of the tokens' matvec: every token's rows are the single-row op's, bit for bit.
static void tokens_kind(Device& dev, const OpTable& t, const RowsK& s, const std::vector<float>& x, int T, MatvecKind kind,
                      const TokenWeights& tw) {
    const char* name = kind == MatvecKind::I8 ? "i8" : kind == MatvecKind::Fp8 ? "fp8" : "bf16";
    const Span w = kind == MatvecKind::I8 ? tw.s8 : kind == MatvecKind::Fp8 ? tw.sc : tw.swb;
    Span sx = upload_floats(dev, x), sy = scratch_floats(dev, (size_t) s.rows * T);
    const Outcome o = t.matvec_tokens(dev, dev.queue(), MatvecTokensArgs{.kind = kind, .w = w, .scales = kind == MatvecKind::Fp8 ? tw.ssb : Span{}, .x = sx, .y = sy, .rows = s.rows, .K = s.K, .tokens = T});
    CHECK_MSG(o.ok, "matvec_tokens %s rows=%d K=%d T=%d: %s", name, s.rows, s.K, T, o.why.c_str());
    if (!o.ok) { for (Span* z : {&sx, &sy}) dev.free(z->buf); return; }
    const std::vector<float> got = download_floats(dev, sy);
    int differ = 0;
    for (int tk = 0; tk < T; ++tk) {
        Span x1 = upload_floats(dev, std::vector<float>(x.begin() + (long) tk * s.K, x.begin() + (long) (tk + 1) * s.K)), y1 = scratch_floats(dev, s.rows);
        const Outcome o1 = kind == MatvecKind::I8 ? t.matvec_i8_rows(dev, dev.queue(), w, x1, y1, s.rows, s.K)
                           : kind == MatvecKind::Fp8 ? t.matvec_fp8_rows(dev, dev.queue(), w, tw.ssb, x1, y1, s.rows, s.K) : t.matvec_bf16(dev, dev.queue(), w, x1, y1, s.rows, s.K);
        CHECK_MSG(o1.ok, "single-row %s: %s", name, o1.why.c_str());
        const std::vector<float> one = download_floats(dev, y1);
        differ += same_bits(one.data(), got.data() + (size_t) tk * s.rows, (size_t) s.rows) ? 0 : 1;
        for (Span* z : {&x1, &y1}) dev.free(z->buf);
    }
    std::printf("matvec_tokens %s rows=%d K=%d T=%d: %d of %d tokens differ from the single-row op's bits\n", name, s.rows, s.K, T, differ, T);
    CHECK(differ == 0);
    if (T > 1) CHECK_MSG(!same_bits(got.data(), got.data() + s.rows, (size_t) s.rows), "matvec_tokens %s: two different tokens gave one row", name);
    for (Span* z : {&sx, &sy}) dev.free(z->buf);
}

static void tokens_case(Device& dev, const RowsK& s) {
    const OpTable& t = dev.ops();
    std::mt19937 rng(41 + s.K);
    TokenWeights tw = token_weights(dev, s, rng);
    for (const int T : {1, 3, 16}) {
        const std::vector<float> x = random_floats((size_t) s.K * T, -2.0f, 2.0f, 50 + T);
        for (const MatvecKind kind : {MatvecKind::I8, MatvecKind::Fp8, MatvecKind::Bf16}) tokens_kind(dev, t, s, x, T, kind, tw);
    }
    {   // refusals
        Span x = scratch_floats(dev, (size_t) s.K * 2), y = scratch_floats(dev, (size_t) s.rows);   // y holds one token's rows, two are asked for
        CHECK(!t.matvec_tokens(dev, dev.queue(), MatvecTokensArgs{.kind = MatvecKind::Bf16, .w = tw.swb, .scales = Span{}, .x = x, .y = y, .rows = s.rows, .K = s.K, .tokens = 2}).ok);
        CHECK(!t.matvec_tokens(dev, dev.queue(), MatvecTokensArgs{.kind = MatvecKind::Bf16, .w = tw.swb, .scales = Span{}, .x = x, .y = y, .rows = s.rows, .K = s.K, .tokens = 0}).ok);
        for (Span* z : {&x, &y}) dev.free(z->buf);
    }
    for (Span* z : {&tw.s8, &tw.sc, &tw.ssb, &tw.swb}) dev.free(z->buf);
}

static int mode_tokens(Device& dev) {
    if (!op_present(dev, dev.ops().matvec_tokens != nullptr, "matvec_tokens")) return 1;
    for (const RowsK s : {RowsK{96, 512}, RowsK{33, 100}}) tokens_case(dev, s);
    return 0;
}

static void head_case(Device& dev, int rows, int n_in, int ncols) {
    std::mt19937 rng(51 + rows);
    std::vector<int8_t> codes((size_t) rows * n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int r = 0; r < rows; ++r) {
        const float spread = (0.25f + (float) (r % 7)) * 15.0f;
        for (int k = 0; k < n_in; ++k) codes[(size_t) r * n_in + k] = (int8_t) std::max(-127, std::min(127, (int) std::lrint(nd(rng) * spread)));
        if (r % 97 == 0) codes[(size_t) r * n_in + (r * 7) % n_in] = (r & 1) ? 127 : -127;
    }
    std::vector<float> sw(rows);
    std::uniform_real_distribution<float> ud(0.25f, 2.0f);
    for (float& v : sw) v = ud(rng) / 127.0f;
    std::vector<float> x = random_floats((size_t) ncols * n_in, -4.0f, 4.0f, 15);
    // column 0: values on exact ties of the rounding (amax = 127 * 2^-3, so s = 2^-3 and x / s is m + 0.5) for the falsifiers
    if (n_in >= 256) {
        for (int k = 0; k < n_in; ++k) x[k] = ((float) (k % 120) + 0.5f) * 0.125f * (k % 3 == 0 ? -1.0f : 1.0f);
        x[7] = 127.0f * 0.125f;
    }
    // the last column of a multi-column call is all zeros: a zero scale, and every logit +-0
    if (ncols >= 3) std::fill(x.begin() + (size_t) (ncols - 1) * n_in, x.end(), 0.0f);
    std::vector<uint8_t> w(codes.size() + (size_t) rows * 4);
    std::memcpy(w.data(), codes.data(), codes.size());
    std::memcpy(w.data() + codes.size(), sw.data(), (size_t) rows * 4);
    Span sW = upload_bytes(dev, w), sx = upload_floats(dev, x), sy = scratch_floats(dev, (size_t) ncols * rows);
    char label[80];
    std::snprintf(label, sizeof label, "head_i8_w8a8 rows=%d n_in=%d ncols=%d", rows, n_in, ncols);
    const Outcome o = dev.ops().head_i8_w8a8(dev, dev.queue(), sW, sx, sy, rows, n_in, ncols);
    CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
    if (o.ok) {
        const std::vector<float> got = download_floats(dev, sy);
        const std::vector<float> ref = head_reference(codes, sw, x, rows, n_in, ncols);
        size_t bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) bad += !same_bits(&got[i], &ref[i], 1);
        CHECK_MSG(bad == 0, "%s: %zu of %zu logits differ from the host int32 reference bit for bit", label, bad, ref.size());
        std::printf("%s: %zu logits bit-exact against the host int32 reference\n", label, ref.size());
        if (n_in >= 256 && ncols >= 1) {   // the falsifiers on column 0, the constructed ties
            size_t ulp = 0, away = 0, order = 0;
            const std::vector<float> a = head_reference(codes, sw, x, rows, n_in, ncols, {false, true, false}),
                                 b = head_reference(codes, sw, x, rows, n_in, ncols, {true, false, false}),
                                 c = head_reference(codes, sw, x, rows, n_in, ncols, {false, false, true});
            for (int r = 0; r < rows; ++r) {   // column 0 is the constructed ties (its scale is a power of two, so the product order cannot show there)
                ulp += !same_bits(&a[r], &ref[r], 1);
                away += !same_bits(&b[r], &ref[r], 1);
            }
            for (size_t i = (size_t) rows; i < ref.size(); ++i) order += !same_bits(&c[i], &ref[i], 1);   // the random columns
            CHECK_MSG(ulp > 0 && away > 0 && (ncols < 2 || order > 0), "%s: a falsifier is not told apart (scale one ulp %zu, the other tie rule %zu, the other product order %zu)", label, ulp, away, order);
            std::printf("%s: other readings differ: scale one ulp off %zu and tie away from zero %zu of %d logits of column 0, other product order %zu of the other columns\n", label, ulp, away, rows, order);
        }
    }
    for (Span* t : {&sW, &sx, &sy}) dev.free(t->buf);
}

static int mode_head(Device& dev) {
    if (!op_present(dev, dev.ops().head_i8_w8a8 != nullptr, "head_i8_w8a8")) return 1;
    struct Shape { int rows, n_in, ncols; };
    for (const Shape s : {Shape{1000, 2048, 1}, Shape{257, 2048, 3}, Shape{64, 2048, 8}, Shape{50, 100, 2}}) head_case(dev, s.rows, s.n_in, s.ncols);
    return 0;
}

// -------------------------------------------------------------------------------------------------------------- iq4_nl

static int mode_iq4nl(Device& dev) {
    if (!op_present(dev, dev.ops().iq4nl_dequant_rows != nullptr, "iq4nl_dequant_rows")) return 1;
    static const int kCodebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (const int dim : {160, 128, 32}) {
        const int rows = 40, blocks = dim / 32, row_bytes = blocks * 18;
        std::mt19937 rng(61 + dim);
        std::vector<uint8_t> table((size_t) rows * row_bytes);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) {
                uint8_t* p = &table[(size_t) r * row_bytes + b * 18];
                const float d = (0.001f + (float) (rng() % 1000) * 1e-3f) * (rng() % 7 == 0 ? 1e-4f : 1.0f);   // some fp16 subnormals
                const uint16_t dh = to_half(d);
                std::memcpy(p, &dh, 2);
                for (int j = 0; j < 16; ++j) p[2 + j] = (uint8_t) rng();
            }
        std::vector<int32_t> ids;
        for (int i = 0; i < 16; ++i) ids.push_back((int32_t) (rng() % rows));
        ids.push_back(0);
        ids.push_back(rows - 1);
        ids.push_back(5);
        ids.push_back(5);
        const int n = (int) ids.size();
        std::vector<float> ref((size_t) n * dim);
        for (int i = 0; i < n; ++i)
            ggml_get_type_traits(GGML_TYPE_IQ4_NL)->to_float(&table[(size_t) ids[i] * row_bytes], &ref[(size_t) i * dim], dim);
        Span st = upload_bytes(dev, table), si = upload_ints(dev, ids), so = scratch_floats(dev, (size_t) n * dim);
        char label[64];
        std::snprintf(label, sizeof label, "iq4nl_dequant_rows dim=%d ids=%d", dim, n);
        const Outcome o = dev.ops().iq4nl_dequant_rows(dev, dev.queue(), st, si, so, n, dim);
        CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
        if (o.ok) {
            const std::vector<float> got = download_floats(dev, so);
            CHECK_MSG(same_bits(got.data(), ref.data(), ref.size()), "%s: values differ from ggml's dequantize_row_iq4_nl", label);
            std::printf("%s: bit-exact against ggml's dequantize_row_iq4_nl\n", label);
            // falsifiers: the interleaved nibble order, and a codebook shifted by 8 (the older ggml's rule)
            std::vector<float> inter(ref.size()), shifted(ref.size());
            for (int i = 0; i < n; ++i)
                for (int b = 0; b < blocks; ++b) {
                    const uint8_t* p = &table[(size_t) ids[i] * row_bytes + b * 18];
                    const float d = from_half((uint16_t) (p[0] | (p[1] << 8)));
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t byte = p[2 + j / 2];
                        const int nib = (j & 1) ? byte >> 4 : byte & 15;   // 2j and 2j + 1 instead of j and j + 16
                        inter[(size_t) i * dim + b * 32 + j] = d * (float) kCodebook[nib];
                        const uint8_t by2 = p[2 + (j & 15)];
                        shifted[(size_t) i * dim + b * 32 + j] = d * (float) (kCodebook[j < 16 ? by2 & 15 : by2 >> 4] - 8);
                    }
                }
            CHECK_MSG(!same_bits(inter.data(), ref.data(), ref.size()), "%s: the interleaved order is not told apart", label);
            CHECK_MSG(!same_bits(shifted.data(), ref.data(), ref.size()), "%s: a codebook shifted by 8 is not told apart", label);
        }
        // an id past the table writes NaN in its row only
        {
            Span bad_ids = upload_ints(dev, std::vector<int32_t>{3, rows, -1, 4});
            Span so2 = scratch_floats(dev, (size_t) 4 * dim);
            const Outcome o2 = dev.ops().iq4nl_dequant_rows(dev, dev.queue(), st, bad_ids, so2, 4, dim);
            CHECK(o2.ok);
            const std::vector<float> g = download_floats(dev, so2);
            CHECK(std::isnan(g[(size_t) 1 * dim]) && std::isnan(g[(size_t) 2 * dim + dim - 1]) && !std::isnan(g[0]) && !std::isnan(g[(size_t) 3 * dim]));
            dev.free(bad_ids.buf);
            dev.free(so2.buf);
        }
        for (Span* t : {&st, &si, &so}) dev.free(t->buf);
    }
    {   // refusals
        Span x = scratch_floats(dev, 64);
        Span ids = upload_ints(dev, std::vector<int32_t>(1, 0));
        Span t = upload_bytes(dev, std::vector<uint8_t>(72));
        expect_refusal(dev.ops().iq4nl_dequant_rows(dev, dev.queue(), t, ids, x, 1, 40), "32");
        dev.free(x.buf);
        dev.free(ids.buf);
        dev.free(t.buf);
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------------------------ windows

// The weights of a head-sized matrix (151936 rows) are bound as windows of whole rows when they exceed one binding: the answer is the same as
// with one binding. Needs a device whose storage-buffer range is below the matrix (lavapipe's is 128 MiB), else it runs as one binding.
static constexpr int kHeadRows = 151936;

/// The i8 and the head forms of a windowed matrix: the codes and the row scales they share.
static int windows_i8_head(Device& dev, const std::string& which, int rows, int K, const std::vector<float>& x, std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) rows * K + (size_t) rows * 4);
    std::vector<float> sw(rows);
    for (size_t i = 0; i < (size_t) rows * K; ++i) w[i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    for (float& v : sw) v = (0.001f + (float) (rng() % 1000) * 1e-5f);
    std::memcpy(w.data() + (size_t) rows * K, sw.data(), (size_t) rows * 4);
    Span sW = upload_bytes(dev, w), sx = upload_floats(dev, x), sy = scratch_floats(dev, rows);
    const int8_t* codes = reinterpret_cast<const int8_t*>(w.data());
    if (which == "i8") {
        if (!op_present(dev, dev.ops().matvec_i8_rows != nullptr, "matvec_i8_rows")) return 1;
        const Outcome o = dev.ops().matvec_i8_rows(dev, dev.queue(), sW, sx, sy, rows, K);
        report_windowed(Windowed{dev, "matvec_i8_rows", rows, K, o, sy, x}, [&](int r, int k) { return (double) codes[(size_t) r * K + k]; }, [&](int r) { return (double) sw[r]; });
    } else {
        if (!op_present(dev, dev.ops().head_i8_w8a8 != nullptr, "head_i8_w8a8")) return 1;
        const Outcome o = dev.ops().head_i8_w8a8(dev, dev.queue(), sW, sx, sy, rows, K, 1);
        CHECK_MSG(o.ok, "windowed head_i8_w8a8: %s", o.why.c_str());
        if (o.ok) {
            const std::vector<float> got = download_floats(dev, sy);
            const std::vector<float> ref = head_reference(std::vector<int8_t>(codes, codes + (size_t) rows * K), sw, x, rows, K, 1);
            size_t bad = 0;
            for (int r = 0; r < rows; ++r) bad += !same_bits(&got[r], &ref[r], 1);
            CHECK_MSG(bad == 0, "windowed head_i8_w8a8: %zu of %d logits differ from the host int32 reference", bad, rows);
            std::printf("head_i8_w8a8 over %d rows: %d logits bit-exact\n", rows, rows - (int) bad);
        }
    }
    for (Span* t : {&sW, &sx, &sy}) dev.free(t->buf);
    return 0;
}

/// The FP8 form of a windowed matrix: the codes and their bf16 row scales.
static int windows_fp8(Device& dev, int rows, int K, const std::vector<float>& x, std::mt19937& rng) {
    if (!op_present(dev, dev.ops().matvec_fp8_rows != nullptr, "matvec_fp8_rows")) return 1;
    std::vector<uint8_t> codes((size_t) rows * K);
    for (uint8_t& c : codes) c = (uint8_t) rng();
    std::vector<uint16_t> scales(rows);
    std::vector<float> sf(rows);
    for (int r = 0; r < rows; ++r) {
        const float v = 0.002f + 0.0001f * (float) (r % 37);
        scales[r] = bf16_truncated(v);
        sf[r] = bf16_to_f32(scales[r]);
    }
    std::vector<uint8_t> sb(scales.size() * 2);
    std::memcpy(sb.data(), scales.data(), sb.size());
    Span sc = upload_bytes(dev, codes), ss = upload_bytes(dev, sb), sx = upload_floats(dev, x), sy = scratch_floats(dev, rows);
    ss.dtype = Dtype::BF16;
    ss.count = scales.size();
    const Outcome o = dev.ops().matvec_fp8_rows(dev, dev.queue(), sc, ss, sx, sy, rows, K);
    CHECK_MSG(o.ok, "windowed matvec_fp8_rows: %s", o.why.c_str());
    if (o.ok) {
        const std::vector<float> got = download_floats(dev, sy);
        std::vector<double> table(256);
        for (int c = 0; c < 256; ++c) table[c] = e4m3_ref((uint8_t) c);
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double a = 0, m = 0;
            for (int k = 0; k < K; ++k) { const double t = table[codes[(size_t) r * K + k]] * x[k]; a += t; m += std::fabs(t); }
            worst = std::max(worst, std::fabs((double) got[r] - a * sf[r]) / std::max(m * sf[r], 1e-30));
        }
        CHECK_MSG(worst <= kDenseRelTol, "windowed matvec_fp8_rows: worst rel %.3g > %.3g", worst, kDenseRelTol);
        std::printf("matvec_fp8_rows over %d rows: worst rel %.3g\n", rows, worst);
    }
    for (Span* t : {&sc, &ss, &sx, &sy}) dev.free(t->buf);
    return 0;
}

/// The BF16 form of a windowed matrix: the rows of values.
static int windows_bf16(Device& dev, int rows, int K, const std::vector<float>& x, std::mt19937& rng) {
    if (!op_present(dev, dev.ops().matvec_bf16 != nullptr, "matvec_bf16")) return 1;
    std::vector<uint16_t> h((size_t) rows * K);
    std::vector<float> wf(h.size());
    for (size_t i = 0; i < h.size(); ++i) {
        const float v = ((int) (rng() % 2001) - 1000) * 1e-3f;
        h[i] = bf16_truncated(v);
        wf[i] = bf16_to_f32(h[i]);
    }
    std::vector<uint8_t> bytes(h.size() * 2);
    std::memcpy(bytes.data(), h.data(), bytes.size());
    Span sw = upload_bytes(dev, bytes), sx = upload_floats(dev, x), sy = scratch_floats(dev, rows);
    sw.dtype = Dtype::BF16;
    sw.count = h.size();
    const Outcome o = dev.ops().matvec_bf16(dev, dev.queue(), sw, sx, sy, rows, K);
    report_windowed(Windowed{dev, "matvec_bf16", rows, K, o, sy, x}, [&](int r, int k) { return (double) wf[(size_t) r * K + k]; }, [](int) { return 1.0; });
    for (Span* t : {&sw, &sx, &sy}) dev.free(t->buf);
    return 0;
}

static int mode_windows(Device& dev, const std::string& which) {
    VulkanDevice& vd = static_cast<VulkanDevice&>(dev);
    const int K = which == "bf16" ? 1024 : 2048;
    const int rows = kHeadRows;
    const uint64_t bytes = (uint64_t) rows * K * (which == "bf16" ? 2 : 1);
    const uint64_t range = dev.desc().caps.max_storage_range_bytes;
    std::printf("windows %s: %d rows x %d, %.1f MiB of weights against a binding range of %.1f MiB\n", which.c_str(), rows, K, bytes / 1048576.0, range / 1048576.0);
    const bool windowed = range != 0 && bytes > range;
    std::mt19937 rng(77);
    const std::vector<float> x = random_floats((size_t) K, -2.0f, 2.0f, 91);
    const uint64_t splits0 = vd.split_dispatches();
    int rc = 0;
    if (which == "i8" || which == "head") rc = windows_i8_head(dev, which, rows, K, x, rng);
    else if (which == "fp8") rc = windows_fp8(dev, rows, K, x, rng);
    else rc = windows_bf16(dev, rows, K, x, rng);
    if (rc != 0) return rc;
    if (windowed) CHECK_MSG(vd.split_dispatches() > splits0, "the matrix is above one binding but no window split was made");
    std::printf("windows %s: %llu split dispatches\n", which.c_str(), (unsigned long long) (vd.split_dispatches() - splits0));
    return 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s, subgroup size %u (a CI stand-in when it is lavapipe: these are correctness runs, not performance)\n", dev.desc().name.c_str(),
                dev.desc().caps.subgroup_size);
#if BASALT_MOE_ORACLE
    if (mode == "quantize") mode_quantize(dev);
    else
#endif
    if (false) {}
    else if (mode == "i8") mode_i8(dev);
    else if (mode == "fp8") mode_fp8(dev);
    else if (mode == "bf16") mode_bf16(dev);
    else if (mode == "tokens") mode_tokens(dev);
    else if (mode == "head") mode_head(dev);
    else if (mode == "iq4nl") mode_iq4nl(dev);
    else if (mode == "windows" && argc > 2) mode_windows(dev, argv[2]);
    else { std::printf("usage: vulkan_dense_formats quantize | i8 | fp8 | bf16 | tokens | head | iq4nl | windows i8|fp8|bf16|head\n"); return 2; }
    return finish("vulkan_dense_formats");
}
