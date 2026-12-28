// tests/backend/vulkan_dense_matrix_test.cpp - KernelChoices::dense_matrix (backend.hpp): the dense int8, the FP8 and the BF16 products of a window of activation rows on fp16 cooperative
// matrices (dense_code.comp, dense_matrix.comp).
//
// The form is NOT exact: the cooperative matrix adds the K values in the order the hardware chooses, so a row's bits are not the plain matvec's. What it promises is that a token's
// result does not depend on the other tokens of its window or on its place in it.
//
// The oracle is a sum in double on the host; it never calls the code under test. The activation rows are fp16-exact values (a multiple of 2^-8, a token's own power of two), so that the
// coding pass loses nothing and the comparison is about the products and not about the activation's precision; the fp16 rounding of an arbitrary f32 activation is measured on its own (the
// mode `precision`), where the coding rule's own order of magnitude is the bound.
//
// Modes: values (a), grouping (b), special (c), faults (d), refusals (e), precision.
#include "vulkan_test.hpp"

#include "dense_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

using namespace vkt;

namespace {

constexpr int kMinRows = 32;   // KernelChoices::dense_matrix_min_rows: the least rows the form is meant for

/// The f32 of a bit pattern.
float bits_to_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// The f32 of a BF16 value: the high half of an f32.
float bf16_value(uint16_t h) { return bits_to_float((uint32_t) h << 16u); }

/// The BF16 of an f32 value: its high half (the pack's form: the FP8 row's scale is a bf16, as the shaders read it).
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

/// A random BF16 value: a random sign, a random exponent over eight powers of ten (1 to 2^23), and seven bits of mantissa.
uint16_t random_bf16(std::mt19937& rng) {
    static const uint32_t kExponents[8] = {127, 130, 133, 137, 140, 143, 146, 150};   // eight powers of ten
    const uint32_t sign = (rng() & 1u) ? 0x8000u : 0u;
    return (uint16_t) (sign | (kExponents[rng() % 8u] << 7u) | (rng() & 0x7Fu));
}

/// The E4M3 value of a code, as the shaders read it (e4m3.glsl): the NaN code reads as 0.
float e4m3_value(uint32_t code) {
    const uint32_t e = (code >> 3u) & 15u, m = code & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    const float v = e == 0u ? (float) m * 0.001953125f : bits_to_float(((e + 120u) << 23u) | (m << 20u));
    return (code & 0x80u) != 0u ? -v : v;
}

/// The int8 code of a byte, as the shaders read it.
float i8_value(uint8_t code) { return (float) ((int) (code ^ 0x80u) - 0x80); }

/// A matrix of rows and the window's activations: the codes, the row scales and the decoded weights the oracle uses.
struct Plane {
    MatvecKind kind = MatvecKind::I8;
    Span w, scales;
    int rows = 0, K = 0;
    std::vector<uint8_t> plane;       // the int8 form's bytes: the codes [rows][K] then the f32 scales [rows]; the FP8 form's codes; the BF16 form's values (two a word)
    std::vector<uint8_t> scale_bytes; // the FP8 form's bf16 scales [rows]
    std::vector<float> row_scales;     // the row scales, the oracle's
    std::vector<float> weights;        // the decoded weights [rows][K], the oracle's
    Dtype dtype = Dtype::U8;           // the weights' dtype: U8 for the codes, BF16 for the values
};

/// A matrix of int8, E4M3 or BF16 rows, with the row scales the pack's format has.
Plane make_plane(Device& dev, MatvecKind kind, int rows, int K, uint32_t seed) {
    Plane p;
    p.kind = kind;
    p.rows = rows;
    p.K = K;
    std::mt19937 rng(seed);
    p.plane.resize((size_t) rows * K);
    p.weights.resize((size_t) rows * K);
    p.row_scales.resize(rows);
    if (kind == MatvecKind::I8) {
        p.plane.resize((size_t) rows * K + (size_t) rows * 4);
        for (uint8_t& c : p.plane) c = (uint8_t) rng();
        for (int r = 0; r < rows; ++r) {
            const float s = 0.001f + 0.0001f * (float) (rng() % 100);
            p.row_scales[r] = s;
            std::memcpy(&p.plane[(size_t) rows * K + 4 * (size_t) r], &s, 4);
        }
        p.w = upload_raw(dev, p.plane, Dtype::U8, p.plane.size());
        for (size_t i = 0; i < p.weights.size(); ++i) p.weights[i] = i8_value(p.plane[i]);
    } else if (kind == MatvecKind::Fp8) {
        for (uint8_t& c : p.plane) c = (uint8_t) rng();
        p.scale_bytes.resize((size_t) rows * 2);
        for (int r = 0; r < rows; ++r) {
            const uint16_t h = bf16_of(0.002f + 0.0001f * (float) (r % 37));   // the scale as a bf16: the high half of its f32 bits
            std::memcpy(&p.scale_bytes[2 * (size_t) r], &h, 2);
            p.row_scales[r] = bf16_value(h);   // the oracle's scale: what the device reads
        }
        p.scales = upload_raw(dev, p.scale_bytes, Dtype::BF16, (uint64_t) rows);
        // the scales the device reads: the uploaded bytes as a bf16 must be the scale the plane means (the truncation of an f32 keeps seven bits of the mantissa: 2^-7)
        for (int r = 0; r < rows; ++r) {
            uint16_t h;
            std::memcpy(&h, &p.scale_bytes[2 * (size_t) r], 2);
            const float want = 0.002f + 0.0001f * (float) (r % 37), got = bf16_value(h);
            CHECK_MSG(std::fabs(got - want) <= want * (1.0f / 128.0f), "the fp8 row scale %d: the uploaded bytes decode to %.9g, not %.9g", r, (double) got, (double) want);
        }
        p.w = upload_raw(dev, p.plane, Dtype::U8, p.plane.size());
        for (size_t i = 0; i < p.weights.size(); ++i) p.weights[i] = e4m3_value(p.plane[i]);
    } else {
        p.dtype = Dtype::BF16;
        p.plane.resize((size_t) rows * K * 2);
        for (size_t i = 0; i < p.weights.size(); ++i) {
            const uint16_t h = random_bf16(rng);
            std::memcpy(&p.plane[2 * i], &h, 2);
            p.weights[i] = bf16_value(h);
        }
        for (int r = 0; r < rows; ++r) p.row_scales[r] = 1.0f;   // the BF16 form has no row scale: the values are the weights
        p.w = upload_raw(dev, p.plane, Dtype::BF16, (uint64_t) rows * (uint64_t) K);
    }
    return p;
}

/// The BF16 value of a row's k-th element, in the plane's bytes and in the oracle's weights.
void put_bf16(Plane& p, int row, int k, uint16_t h) {
    std::memcpy(&p.plane[2 * ((size_t) row * p.K + k)], &h, 2);
    p.weights[(size_t) row * p.K + k] = bf16_value(h);
}

/// The number of values a plane's bytes hold: the BF16 form's words are two bytes each.
uint64_t plane_values(const std::vector<uint8_t>& bytes, Dtype dtype) {
    return dtype == Dtype::BF16 ? (uint64_t) bytes.size() / 2u : (uint64_t) bytes.size();
}

/// The plane's bytes again on the device: the rows at the edges are written into the host's copy, and the device runs those.
void reupload(VulkanDevice& dev, Plane& p) {
    dev.free(p.w.buf);
    p.w = upload_raw(dev, p.plane, p.dtype, plane_values(p.plane, p.dtype));
}

/// The activation rows of a window: fp16-exact values (a multiple of 2^-8), a token's own power of two, so that the coding pass's scale is that power of two and the values are exact.
std::vector<float> make_activations(int tokens, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> x((size_t) tokens * K);
    for (int t = 0; t < tokens; ++t) {
        const float s = std::ldexp(1.0f, -(t % 4));   // the token's own power of two
        for (int k = 0; k < K; ++k) {
            const int q = (int) (rng() % 513u) - 256;   // -256 to 256: a multiple of 2^-8
            x[(size_t) t * K + k] = (float) q * (1.0f / 256.0f) * s;
        }
        x[(size_t) t * K] = s;                          // the row's largest magnitude is exactly s, so the scale is s
    }
    return x;
}

/// The oracle: the sum in double of the decoded weights and the activations, times the row's scale.
std::vector<double> oracle(const Plane& p, const std::vector<float>& x, int tokens) {
    std::vector<double> y((size_t) p.rows * tokens);
    for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < p.rows; ++r) {
            const float* w = &p.weights[(size_t) r * p.K];
            const float* xv = &x[(size_t) t * p.K];
            double s = 0.0;
            for (int k = 0; k < p.K; ++k) s += (double) w[k] * (double) xv[k];
            y[(size_t) t * p.rows + r] = (double) p.row_scales[r] * s;
        }
    return y;
}

/// The size of a sum's terms: the magnitudes added, times the row's scale. A sum in f32 is off by a few roundings of THIS, however small the result is when the terms cancel.
std::vector<double> terms_size(const Plane& p, const std::vector<float>& x, int tokens) {
    std::vector<double> y((size_t) p.rows * tokens);
    for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < p.rows; ++r) {
            double s = 0.0;
            for (int k = 0; k < p.K; ++k) s += std::fabs((double) p.weights[(size_t) r * p.K + k] * (double) x[(size_t) t * p.K + k]);
            y[(size_t) t * p.rows + r] = std::fabs((double) p.row_scales[r]) * s;
        }
    return y;
}

/// The options that run the form, and the least rows it runs for: one row here, so that every window of the tests takes it.
KernelChoices matrix_choices(bool on, int min_rows = 1) {
    KernelChoices c;
    c.dense_matrix = on;
    c.dense_matrix_min_rows = min_rows;
    return c;
}

/// One call of the dense product, the plain form or the cooperative-matrix one: the results, and whether something was written past the last of them.
std::vector<float> run(VulkanDevice& dev, const Plane& p, const std::vector<float>& x, int tokens, bool matrix, bool* tail_intact = nullptr, int min_rows = 1) {
    std::string said;
    CHECK_MSG(dev.select_kernels(matrix_choices(matrix, min_rows), &said).ok, "select_kernels: %s", said.c_str());
    constexpr size_t kGuard = 4096;
    const size_t n = (size_t) p.rows * tokens;
    Span sx = upload_floats(dev, x), sy = upload_floats(dev, std::vector<float>(n + kGuard, -7.0f));
    const Outcome o = dev.ops().matvec_tokens(dev, dev.queue(), MatvecTokensArgs{.kind = p.kind, .w = p.w, .scales = p.scales, .x = sx, .y = sy, .rows = p.rows, .K = p.K, .tokens = tokens});
    CHECK_MSG(o.ok, "matvec_tokens rows=%d K=%d T=%d: %s", p.rows, p.K, tokens, o.why.c_str());
    std::vector<float> got = o.ok ? download_floats(dev, sy) : std::vector<float>();
    if (tail_intact != nullptr) *tail_intact = got.size() > n && std::all_of(got.begin() + (long) n, got.end(), [](float v) { return v == -7.0f; });
    got.resize(n);
    dev.free(sx.buf);
    dev.free(sy.buf);
    return got;
}

/// The rms and the largest error of one row against the oracle.
struct Errors {
    double rms = 0.0, largest = 0.0, scale = 0.0;
};

Errors row_errors(const std::vector<float>& got, const std::vector<double>& ref, int rows, int tokens, int row) {
    Errors e;
    double s = 0.0;
    for (int t = 0; t < tokens; ++t) {
        const double v = ref[(size_t) t * rows + row];
        const double d = (double) got[(size_t) t * rows + row] - v;
        s += d * d;
        e.largest = std::max(e.largest, std::fabs(d));
        e.scale = std::max(e.scale, std::fabs(v));
    }
    e.rms = std::sqrt(s / (double) tokens);
    return e;
}

/// The bound of a row: eight times the plain form's rms, or a ten-thousandth of the row's own scale, whichever is larger.
double bound_of(const Errors& plain, const Errors& matrix) { return std::max(8.0 * plain.rms, 1e-4 * matrix.scale); }

/// The values of a case: the worst row's rms and the largest error of any row, for the plain form and for the matrix form, and whether every row is inside the bound.
struct Case {
    double rms_matrix = 0.0, rms_plain = 0.0, max_matrix = 0.0, max_plain = 0.0, bound = 0.0;
    bool inside = true;
};

/// With `terms` (terms_size) a row's bound is also at least eight roundings of its terms' size: for a form whose sum is not exact in f32 and whose order is the hardware's.
Case compare_case(const Plane& p, const std::vector<double>& ref, const std::vector<float>& plain, const std::vector<float>& matrix, int tokens, const std::vector<double>* terms = nullptr) {
    Case c;
    for (int r = 0; r < p.rows; ++r) {
        const Errors a = row_errors(matrix, ref, p.rows, tokens, r);
        const Errors b = row_errors(plain, ref, p.rows, tokens, r);
        double bound = bound_of(b, a);
        if (terms != nullptr)
            for (int t = 0; t < tokens; ++t) bound = std::max(bound, 8.0 * 0x1p-24 * (*terms)[(size_t) t * p.rows + r]);
        c.rms_matrix = std::max(c.rms_matrix, a.rms);
        c.rms_plain = std::max(c.rms_plain, b.rms);
        c.max_matrix = std::max(c.max_matrix, a.largest);
        c.max_plain = std::max(c.max_plain, b.largest);
        c.bound = std::max(c.bound, bound);
        if (a.rms > bound) c.inside = false;
    }
    return c;
}

// ------------------------------------------------------------------------------------------------------------------ a: the values against the oracle

/// The name of a format, in the prints.
const char* kind_name(MatvecKind kind) { return kind == MatvecKind::I8 ? "i8" : kind == MatvecKind::Fp8 ? "fp8" : "bf16"; }

/// One case of the values: the matrix form against the oracle and beside the plain form's.
void values_case(VulkanDevice& dev, const Plane& p, int tokens) {
    const std::vector<float> x = make_activations(tokens, p.K, 900u + (uint32_t) tokens);
    const std::vector<double> ref = oracle(p, x, tokens);
    bool tail = true;
    const uint64_t before = dev.dispatch_workgroups();
    const std::vector<float> plain = run(dev, p, x, tokens, false);
    const std::vector<float> matrix = run(dev, p, x, tokens, true, &tail);
    CHECK_MSG(dev.dispatch_workgroups() > before, "%s rows=%d K=%d T=%d: the matrix form ran no dispatch", kind_name(p.kind), p.rows, p.K, tokens);
    CHECK_MSG(tail, "%s rows=%d K=%d T=%d: something wrote after the last result", kind_name(p.kind), p.rows, p.K, tokens);
    size_t apart = 0;
    for (size_t i = 0; i < matrix.size(); ++i) apart += matrix[i] != plain[i];
    // the int8 form's sums are exact in f32; the FP8 form's are not, and its values span many binades, so a row may cancel to a thousandth of its terms
    const bool rounded = p.kind == MatvecKind::Fp8;
    const std::vector<double> terms = rounded ? terms_size(p, x, tokens) : std::vector<double>();
    const Case c = compare_case(p, ref, plain, matrix, tokens, rounded ? &terms : nullptr);
    if (rounded && !matrix.empty()) {   // the bound is still a sharp one: an error of one average term in one result is over it
        std::vector<float> planted = matrix;
        planted[0] += (float) (terms[0] / p.K);
        CHECK_MSG(!compare_case(p, ref, plain, planted, tokens, &terms).inside, "%s rows=%d K=%d T=%d: an error of one term is not seen", kind_name(p.kind), p.rows, p.K, tokens);
    }
    CHECK_MSG(c.inside, "%s rows=%d K=%d T=%d: the worst row's rms %.6g is over the bound %.6g (the plain form's %.6g)", kind_name(p.kind), p.rows, p.K, tokens, c.rms_matrix, c.bound,
              c.rms_plain);
    std::printf("VALUES %s rows=%d K=%d T=%d: rms matrix %.9g plain %.9g (ratio %.4f), largest error matrix %.9g plain %.9g, bound %.9g, %zu of %zu bits apart\n", kind_name(p.kind), p.rows, p.K, tokens,
                c.rms_matrix, c.rms_plain, c.rms_plain > 0 ? c.rms_matrix / c.rms_plain : 0.0, c.max_matrix, c.max_plain, c.bound, apart, matrix.size());
}

/// The values: the int8 and the FP8 form, over the shapes of the task, against the oracle and beside the plain form's.
void mode_values(VulkanDevice& dev) {
    const std::vector<int> Ks = {2048, 512, 1024};
    for (const MatvecKind kind : {MatvecKind::I8, MatvecKind::Fp8}) {
        const std::vector<int> rowss = {64, 100, 2048};
        const std::vector<int> tokenss = {1, 16, 33, 128, 300};
        for (const int K : Ks)
            for (const int rows : rowss) {
                Plane p = make_plane(dev, kind, rows, K, 31u + (uint32_t) (rows * 7 + K));
                for (const int tokens : tokenss) values_case(dev, p, tokens);
                for (Span* z : {&p.w, &p.scales})
                    if (z->buf.bytes) dev.free(z->buf);
            }
    }
    // the BF16 form: fewer rows than one tile and more, over the tokens of a prompt chunk
    {
        const std::vector<int> rowss = {1, 3, 64, 100, 256};
        const std::vector<int> tokenss = {32, 33, 128, 300};
        for (const int K : Ks)
            for (const int rows : rowss) {
                Plane p = make_plane(dev, MatvecKind::Bf16, rows, K, 31u + (uint32_t) (rows * 7 + K));
                for (const int tokens : tokenss) values_case(dev, p, tokens);
                for (Span* z : {&p.w, &p.scales})
                    if (z->buf.bytes) dev.free(z->buf);
            }
    }
}

// ------------------------------------------------------------------------------------------------------------------ b: the grouping

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

/// The place of the weights: a model's matrices lie behind one another in one buffer, so the same matrix behind five rows of other bytes gives the same bits.
void placement_case(VulkanDevice& dev, MatvecKind kind) {
    constexpr int kTokens = 64, kRows = 100, kK = 512, kBefore = 5;
    Plane p = make_plane(dev, kind, kRows, kK, 79u);
    const std::vector<float> x = make_activations(kTokens, kK, 93u);
    const std::vector<float> first = run(dev, p, x, kTokens, true);
    const size_t unit = p.dtype == Dtype::BF16 ? 2u : 1u;
    std::vector<uint8_t> bytes((size_t) kBefore * kK * unit, (uint8_t) 0x3F);
    bytes.insert(bytes.end(), p.plane.begin(), p.plane.end());
    Plane q = p;
    q.w = upload_raw(dev, bytes, p.dtype, bytes.size() / unit);
    q.w.offset = (uint64_t) kBefore * kK;
    q.w.count -= q.w.offset;
    const std::vector<float> behind = run(dev, q, x, kTokens, true);
    CHECK_MSG(!first.empty() && same_bits(first, behind), "the place of the weights (%s): behind other bytes of the buffer the result is another", kind_name(kind));
    std::printf("PLACEMENT %s the weights behind %d other rows of the buffer: the same bits\n", kind_name(kind), kBefore);
    if (kind == MatvecKind::Bf16) {   // only the high half of every word holds a value: the row's scale has to see both halves
        for (size_t at = 0; at + 3 < p.plane.size(); at += 4) p.plane[at] = p.plane[at + 1] = 0;
        reupload(dev, p);
        const std::vector<float> got = run(dev, p, x, kTokens, true), plain = run(dev, p, x, kTokens, false);
        double off = 0, size = 0;
        for (size_t at = 0; at < plain.size(); ++at) {
            off += ((double) got[at] - (double) plain[at]) * ((double) got[at] - (double) plain[at]);
            size += (double) plain[at] * (double) plain[at];
        }
        CHECK_MSG(size > 0 && std::sqrt(off / size) < 1e-4, "values in the high halves alone: %.3g of the result apart from the plain form's", size > 0 ? std::sqrt(off / size) : -1.0);
        std::printf("PLACEMENT bf16 values in the high halves of the words alone: %.3g of the result apart from the plain form's\n", size > 0 ? std::sqrt(off / size) : -1.0);
    }
    for (Span* z : {&p.w, &p.scales, &q.w})
        if (z->buf.bytes) dev.free(z->buf);
}

/// The grouping of one format: the same tokens in windows of 32, 33, 128 and 300, and in another order, give the same bits.
void grouping_case(VulkanDevice& dev, MatvecKind kind) {
    constexpr int kTokens = 300, kRows = 128, kK = 512;
    Plane p = make_plane(dev, kind, kRows, kK, 77u);
    const std::vector<float> x = make_activations(kTokens, kK, 91u);
    const std::vector<float> all = run(dev, p, x, kTokens, true);
    CHECK_MSG(!all.empty(), "the grouping: the call of %d tokens gave nothing", kTokens);
    for (const int window : {32, 33, 128, 300}) {
        std::vector<float> got((size_t) kRows * kTokens, 0.0f);
        for (int first = 0; first < kTokens; first += window) {
            const int n = std::min(window, kTokens - first);
            const std::vector<float> part(x.begin() + (size_t) first * kK, x.begin() + (size_t) (first + n) * kK);
            const std::vector<float> got_part = run(dev, p, part, n, true);
            std::copy(got_part.begin(), got_part.end(), got.begin() + (size_t) first * kRows);
        }
        CHECK_MSG(same_bits(all, got), "the grouping (%s): the window of %d tokens is not the one call's bits", kind_name(kind), window);
        std::printf("GROUPING %s a window of %d tokens: the same bits as the one call of %d\n", kind_name(kind), window, kTokens);
    }
    // another order: a token's result does not depend on its place
    std::vector<int> order(kTokens);
    for (int i = 0; i < kTokens; ++i) order[i] = i;
    std::mt19937 rng(4242);
    for (int i = kTokens - 1; i > 0; --i) std::swap(order[i], order[rng() % (uint32_t) (i + 1)]);
    std::vector<float> permuted((size_t) kTokens * kK);
    for (int t = 0; t < kTokens; ++t) std::copy(x.begin() + (size_t) order[t] * kK, x.begin() + (size_t) (order[t] + 1) * kK, permuted.begin() + (size_t) t * kK);
    const std::vector<float> shuffled = run(dev, p, permuted, kTokens, true);
    bool same = true;
    for (int t = 0; t < kTokens && same; ++t)
        for (int r = 0; r < kRows; ++r)
            if (shuffled[(size_t) t * kRows + r] != all[(size_t) order[t] * kRows + r]) {
                same = false;
                break;
            }
    CHECK_MSG(same, "the grouping (%s): a token's result depends on its place in the window", kind_name(kind));
    std::printf("GROUPING %s another order of the %d tokens: every token's result is the same\n", kind_name(kind), kTokens);
    for (Span* z : {&p.w, &p.scales})
        if (z->buf.bytes) dev.free(z->buf);
}

/// A matrix above the device's storage range is bound in windows of its rows, a dispatch each: every row lands in its own place, and nothing is written past the last one.
void split_case(VulkanDevice& dev, MatvecKind kind) {
    constexpr int kTokens = 40, kRows = 1003, kK = 512;
    constexpr uint64_t kRange = 300000;   // bytes: below the weights of every format, above the activations and the results
    Plane p = make_plane(dev, kind, kRows, kK, 83u);
    const std::vector<float> x = make_activations(kTokens, kK, 97u);
    const std::vector<float> whole = run(dev, p, x, kTokens, true);
    const uint64_t range = dev.desc().caps.max_storage_range_bytes, before = dev.split_dispatches();
    dev.limit_storage_range(kRange);
    bool tail_intact = false;
    const std::vector<float> split = run(dev, p, x, kTokens, true, &tail_intact);
    dev.limit_storage_range(range);
    CHECK_MSG(dev.split_dispatches() > before, "the split (%s): the limit did not take", kind_name(kind));
    CHECK_MSG(!whole.empty() && same_bits(whole, split), "the split (%s): the matrix in windows of its rows gives other values than in one", kind_name(kind));
    CHECK_MSG(tail_intact, "the split (%s): something was written past the last row", kind_name(kind));
    std::printf("SPLIT %s %d rows in %llu windows: the bits of one window\n", kind_name(kind), kRows, (unsigned long long) (dev.split_dispatches() - before + 1));
    for (Span* z : {&p.w, &p.scales})
        if (z->buf.bytes) dev.free(z->buf);
}

/// The grouping: the int8 and the BF16 form, the same tokens in windows and in another order, give the same bits.
void mode_grouping(VulkanDevice& dev) {
    for (const MatvecKind kind : {MatvecKind::I8, MatvecKind::Bf16}) { grouping_case(dev, kind); placement_case(dev, kind); }
    for (const MatvecKind kind : {MatvecKind::I8, MatvecKind::Fp8, MatvecKind::Bf16}) split_case(dev, kind);
}

// ------------------------------------------------------------------------------------------------------------------ c: the special rows

/// Whether a value is a NaN by its bits (a driver may assume that isnan never holds).
bool is_nan_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u;
}

/// Where a matrix's special values sit: in the rows (a row of the weights) or in the tokens (a row of the activations).
enum class SpecialAxis { rows, tokens };

/// The special values of a matrix: the row (or the token) with an infinity, the one with a NaN, and the one of zeros.
struct Specials {
    SpecialAxis axis = SpecialAxis::rows;
    int infinity = -1;
    int nan = -1;
    int zero = -1;
};

/// One special value of a matrix: an infinity or a NaN gives a NaN by its bits (and the plain form's a non-finite one), a row of zeros gives zeros. The other rows are the caller's.
bool check_special_row(float got, float ref, int at, int infinity_at, int nan_at, int zero_at) {
    if (at == infinity_at || at == nan_at) {
        CHECK_MSG(is_nan_bits(got), "the row with the %s: the result is %.9g, not a NaN by its bits", at == infinity_at ? "infinity" : "NaN", (double) got);
        CHECK_MSG(!std::isfinite(ref), "the plain form's row with the %s: the result is %.9g, not a non-finite one", at == infinity_at ? "infinity" : "NaN", (double) ref);
        return true;
    }
    if (at == zero_at) {
        CHECK_MSG(got == 0.0f, "the row of zeros: the result is %.9g, not zero", (double) got);
        return true;
    }
    return false;
}

/// The special values of a matrix, checked over every row of every token: the two forms' results, and the rows that hold a special value. `others` checks the rows that hold none.
template <typename Others>
std::vector<float> check_special_rows(VulkanDevice& dev, const Plane& p, const std::vector<float>& x, int tokens, int rows, const Specials& s, Others others) {
    const std::vector<float> matrix = run(dev, p, x, tokens, true);
    const std::vector<float> plain = run(dev, p, x, tokens, false);
    for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < rows; ++r) {
            const float got = matrix[(size_t) t * rows + r];
            const float ref = plain[(size_t) t * rows + r];
            const int at = s.axis == SpecialAxis::rows ? r : t;
            if (!check_special_row(got, ref, at, s.infinity, s.nan, s.zero))
                others(got, at);
        }
    return matrix;
}

/// The edges of the weights: a row whose values span 2^30, a row of zeros, one with a single nonzero value, one with an infinity, one with a NaN, and the largest and the smallest BF16 number.
/// Each of those rows holds only its own values; the rest of the row is zero, so that the row's scale is its own.
void special_bf16(VulkanDevice& dev) {
    constexpr int kRows = 64, kK = 512, kTokens = 5;
    Plane p = make_plane(dev, MatvecKind::Bf16, kRows, kK, 55u);
    const std::vector<float> x = make_activations(kTokens, kK, 66u);
    const int r_span = 0, r_zero = 1, r_one = 2, r_inf = 3, r_nan = 4, r_edge = 5;
    for (int r : {r_span, r_zero, r_one, r_inf, r_nan, r_edge})
        for (int k = 0; k < kK; ++k) put_bf16(p, r, k, 0);   // the rows at the edges hold only their own values
    put_bf16(p, r_span, 0, 0x4E80u);   // 2^30
    put_bf16(p, r_span, 1, 0x3F80u);   // 1: the row's values span 2^30
    put_bf16(p, r_one, 0, 0x3F80u);    // a single nonzero value
    put_bf16(p, r_inf, 0, 0x7F80u);    // an infinity
    put_bf16(p, r_nan, 0, 0x7FC0u);    // a NaN
    put_bf16(p, r_edge, 0, 0x7F7Fu);   // the largest BF16 number
    put_bf16(p, r_edge, 1, 0x0001u);   // the smallest BF16 number
    reupload(dev, p);                  // the rows at the edges are the ones the device runs
    const std::vector<float> matrix = check_special_rows(dev, p, x, kTokens, kRows, Specials{SpecialAxis::rows, r_inf, r_nan, r_zero}, [](float got, int r) {
        CHECK_MSG(std::isfinite(got), "the row at the edge %d: the result is %.9g, not a finite one", r, (double) got);
    });
    // the rows at the edges are near the oracle: the fp16 rounding of a weight is of the rule's own order
    const std::vector<double> ref = oracle(p, x, kTokens);
    for (const int r : {r_span, r_one, r_edge})
        for (int t = 0; t < kTokens; ++t) {
            const double want = ref[(size_t) t * kRows + r];
            const double got = matrix[(size_t) t * kRows + r];
            const double scale = std::max(1e-300, std::fabs(want));
            CHECK_MSG(std::fabs(got - want) <= 1e-3 * scale, "the row at the edge %d: the result %.9g is not the oracle's %.9g", r, got, want);
        }
    std::printf("SPECIAL bf16 a row spanning 2^30, a row of zeros, one with a single value, one with an infinity, one with a NaN, the largest and the smallest BF16: the first two give NaNs, the third zeros, the last three the oracle's values\n");
    for (Span* z : {&p.w, &p.scales})
        if (z->buf.bytes) dev.free(z->buf);
}

/// The special rows: an infinity, a NaN, only zeros, and values of 1e30 and of 1e-30.
void mode_special(VulkanDevice& dev) {
    special_bf16(dev);
    constexpr int kRows = 64, kK = 512, kTokens = 5;
    constexpr int t_inf = 0, t_nan = 1, t_zero = 2, t_big = 3, t_small = 4;
    Plane p = make_plane(dev, MatvecKind::I8, kRows, kK, 55u);
    std::vector<float> x = make_activations(kTokens, kK, 66u);
    x[t_inf * kK + 3] = std::numeric_limits<float>::infinity();
    x[t_nan * kK + 7] = std::numeric_limits<float>::quiet_NaN();
    for (int k = 0; k < kK; ++k) {
        x[t_zero * kK + k] = 0.0f;
        x[t_big * kK + k] = 0.0f;
        x[t_small * kK + k] = 0.0f;
    }
    x[t_big * kK + 11] = 1e30f;   // a row of its own: the scale is the power of two above it
    x[t_small * kK + 13] = 1e-30f;
    const std::vector<float> matrix = check_special_rows(dev, p, x, kTokens, kRows, Specials{SpecialAxis::tokens, t_inf, t_nan, t_zero}, [](float got, int) {
        CHECK_MSG(std::isfinite(got), "the row with the 1e30 or the 1e-30: the result is %.9g, not a finite one", (double) got);
    });
    // the rows with 1e30 and 1e-30 are near the oracle: the fp16 rounding of the value is of the rule's own order
    const std::vector<double> ref = oracle(p, x, kTokens);
    for (const int t : {t_big, t_small})
        for (int r = 0; r < kRows; ++r) {
            const double want = ref[(size_t) t * kRows + r];
            const double got = matrix[(size_t) t * kRows + r];
            const double scale = std::max(1e-300, std::fabs(want));
            CHECK_MSG(std::fabs(got - want) <= 1e-3 * scale, "the row with the 1e30 or the 1e-30: the result %.9g is not the oracle's %.9g", got, want);
        }
    std::printf("SPECIAL an infinity, a NaN, a row of zeros, a 1e30 and a 1e-30: the first two give NaNs, the third zeros, the last two the oracle's values\n");
    for (Span* z : {&p.w, &p.scales})
        if (z->buf.bytes) dev.free(z->buf);
}

// ------------------------------------------------------------------------------------------------------------------ d: the planted faults

constexpr int kFaultRows = 128, kFaultK = 512, kFaultTokens = 64;   // the faults' shape: the rows, the columns and the tokens
constexpr uint32_t kFaultPlaneSeed = 77u, kFaultActivationSeed = 91u;   // the plane's and the activations' seeds
constexpr int kLastTileTokens = 16;   // the tokens of the last tile, the ones a fault leaves out

/// The names of a form in the faults' messages: the BF16 form's in brackets in a check, in front in a printed line; the int8 form's nowhere.
struct FaultLabels {
    const char* in_message;
    const char* in_print;
};

FaultLabels fault_labels(MatvecKind kind) { return kind == MatvecKind::Bf16 ? FaultLabels{" (bf16)", "bf16 "} : FaultLabels{"", ""}; }

/// The faults' case: the plane, the activations, the oracle's values and the plain form's result.
struct FaultCase {
    Plane plane;
    std::vector<float> x;
    std::vector<double> ref;
    std::vector<float> plain;
    int tokens = 0;

    /// The matrix form's result for a copy of the plane whose bytes hold the fault: the bytes go on the device in the form's own dtype, with the oracle's weights that go with them.
    std::vector<float> run_faulted(VulkanDevice& dev, const std::vector<uint8_t>& bytes, const std::vector<float>& weights) const {
        Plane q = plane;
        q.w = upload_raw(dev, bytes, q.dtype, plane_values(bytes, q.dtype));
        q.weights = weights;
        const std::vector<float> got = run(dev, q, x, tokens, true);
        dev.free(q.w.buf);
        q.w = Span{};
        return got;
    }

    /// The last tile of tokens left out: the last sixteen tokens' activations are zero.
    std::vector<float> cut_last_tile() const {
        std::vector<float> cut = x;
        for (int t = tokens - kLastTileTokens; t < tokens; ++t)
            for (int k = 0; k < plane.K; ++k) cut[(size_t) t * plane.K + k] = 0.0f;
        return cut;
    }

    /// The fault is seen by the values' bound: the matrix form's result against the plain form's and the oracle's, and the worst row's rms against the bound. `extra` is what the printed line adds to the fault's name.
    void fault_seen(const std::vector<float>& got, const char* name, const char* extra = "") const {
        const Case c = compare_case(plane, ref, plain, got, tokens);
        const FaultLabels l = fault_labels(plane.kind);
        CHECK_MSG(!c.inside, "the fault%s: %s is not seen by the values' bound", l.in_message, name);
        std::printf("FAULT %s%s%s: the worst row's rms %.6g against the bound %.6g\n", l.in_print, name, extra, c.rms_matrix, c.bound);
    }

    /// The fault planted in the weights: the matrix form runs them, and the values' bound must see the fault.
    void fault_in_weights(VulkanDevice& dev, const std::vector<uint8_t>& bytes, const std::vector<float>& weights, const char* name, const char* extra = "") const {
        fault_seen(run_faulted(dev, bytes, weights), name, extra);
    }

    /// The fault planted in the activations: the last tile's tokens are zero, and the values' bound must see the fault.
    void fault_in_last_tile(VulkanDevice& dev, const char* name) const {
        fault_seen(run(dev, plane, cut_last_tile(), tokens, true), name);
    }
};

/// The case of the planted faults: the plane of the form, the activations, the oracle's values and the plain form's result; the unplanted case must be inside the bound.
FaultCase make_fault_case(VulkanDevice& dev, MatvecKind kind) {
    FaultCase c;
    c.plane = make_plane(dev, kind, kFaultRows, kFaultK, kFaultPlaneSeed);
    c.x = make_activations(kFaultTokens, kFaultK, kFaultActivationSeed);
    c.ref = oracle(c.plane, c.x, kFaultTokens);
    c.plain = run(dev, c.plane, c.x, kFaultTokens, false);
    c.tokens = kFaultTokens;
    const std::vector<float> matrix = run(dev, c.plane, c.x, kFaultTokens, true);
    CHECK_MSG(compare_case(c.plane, c.ref, c.plain, matrix, kFaultTokens).inside, "the faults%s: the unplanted case is over the bound", fault_labels(kind).in_message);
    return c;
}

/// The faults of the BF16 form: each of them, planted in a copy of the weights, is seen by the values' bound.
void faults_bf16(VulkanDevice& dev) {
    FaultCase c = make_fault_case(dev, MatvecKind::Bf16);
    Plane& p = c.plane;
    // two rows swapped
    {
        std::vector<uint8_t> bytes = p.plane;
        for (int k = 0; k < kFaultK; ++k) {
            std::swap(bytes[2 * (size_t) k], bytes[2 * ((size_t) 1 * kFaultK + k)]);
            std::swap(bytes[2 * (size_t) k + 1], bytes[2 * ((size_t) 1 * kFaultK + k) + 1]);
        }
        c.fault_in_weights(dev, bytes, p.weights, "two rows swapped");
    }
    // the row's scale left out: the row's weights are halved, so the scale the workgroup makes is half the one the row's values call for, and the result misses a factor of two
    {
        std::vector<uint8_t> bytes = p.plane;
        for (int k = 0; k < kFaultK; ++k) {
            uint16_t h;
            std::memcpy(&h, &bytes[2 * (size_t) k], 2);
            const uint32_t e = (h >> 7u) & 0xFFu;
            const uint16_t half = (uint16_t) ((h & 0x8000u) | ((e > 0u ? e - 1u : 0u) << 7u) | (h & 0x7Fu));
            std::memcpy(&bytes[2 * (size_t) k], &half, 2);
        }
        c.fault_in_weights(dev, bytes, p.weights, "the row's scale left out", " (the row's weights halved)");
    }
    // the high and the low half of a word exchanged: the two values of a word are the wrong way round
    {
        std::vector<uint8_t> bytes = p.plane;
        for (int w = 0; w < kFaultK / 2; ++w) {
            std::swap(bytes[4 * (size_t) w], bytes[4 * (size_t) w + 2]);
            std::swap(bytes[4 * (size_t) w + 1], bytes[4 * (size_t) w + 3]);
        }
        c.fault_in_weights(dev, bytes, p.weights, "the halves of a word exchanged");
    }
    // the last tile of tokens left out: the last 16 tokens' activations are zero
    {
        c.fault_in_last_tile(dev, "the last tile of tokens left out");
    }
    for (Span* z : {&p.w, &p.scales})
        if (z->buf.bytes) dev.free(z->buf);
}

/// The faults: each of them, planted in a copy of the inputs, is seen by the values' bound.
void mode_faults(VulkanDevice& dev) {
    faults_bf16(dev);
    FaultCase c = make_fault_case(dev, MatvecKind::I8);
    Plane& p = c.plane;
    // two rows swapped
    {
        std::vector<uint8_t> bytes = p.plane;
        std::vector<float> weights = p.weights;
        for (int k = 0; k < kFaultK; ++k) {
            std::swap(bytes[(size_t) 0 * kFaultK + k], bytes[(size_t) 1 * kFaultK + k]);
            std::swap(weights[(size_t) 0 * kFaultK + k], weights[(size_t) 1 * kFaultK + k]);
        }
        c.fault_in_weights(dev, bytes, weights, "two rows swapped");
    }
    // a weight sign lost
    {
        std::vector<uint8_t> bytes = p.plane;
        std::vector<float> weights = p.weights;
        bytes[0] = (uint8_t) (bytes[0] ^ 0x80u);
        weights[0] = i8_value(bytes[0]);
        c.fault_in_weights(dev, bytes, weights, "a weight sign lost");
    }
    // a scale left out: the first row's scale is zero, as a coding pass that forgot it would write
    {
        std::vector<uint8_t> bytes = p.plane;
        const float zero = 0.0f;
        std::memcpy(&bytes[(size_t) kFaultRows * kFaultK], &zero, 4);
        c.fault_in_weights(dev, bytes, p.weights, "a scale left out");
    }
    // the last tile of tokens left out: the last 16 tokens' activations are zero
    {
        c.fault_in_last_tile(dev, "the last tile of tokens left out");
    }
    for (Span* z : {&p.w, &p.scales})
        if (z->buf.bytes) dev.free(z->buf);
}

// ------------------------------------------------------------------------------------------------------------------ e: the refusals

/// The op refuses and dispatches nothing: the reason it gives, and the command count that did not move.
void expect_refusal(VulkanDevice& dev, const Plane& p, const Span& w, const Span& sx, const Span& sy, int tokens, const char* reason, const char* what) {
    const uint64_t before = dev.dispatch_commands();
    const Outcome o = dev.ops().matvec_tokens(dev, dev.queue(), MatvecTokensArgs{.kind = MatvecKind::I8, .w = w, .scales = p.scales, .x = sx, .y = sy, .rows = p.rows, .K = p.K, .tokens = tokens});
    CHECK_MSG(!o.ok && has(o.why, reason) && dev.dispatch_commands() == before, "the refusal: %s: %s", what, o.ok ? "taken" : o.why.c_str());
    std::printf("REFUSAL %s: %s\n", what, o.why.c_str());
}

/// The refusals: a device with no usable matrix shape, a misaligned offset and a wrong size.
void mode_refusals(VulkanDevice& dev) {
    // no matrix shape: the form does not run and the report says why
    {
        MatrixSupport none;
        none.extension = none.feature = none.float16 = none.memory_model = none.maintenance4 = true;
        none.subgroup_min = none.subgroup_max = 32;
        Env e;
        e.backend->set_matrix_support_for_test(none);
        open_or_skip(e);
        VulkanDevice& other = *e.dev;
        KernelChoices c;
        c.dense_matrix = true;
        std::string said;
        CHECK_MSG(other.select_kernels(c, &said).ok, "the refusal: the request was refused: %s", said.c_str());
        CHECK_MSG(other.kernel_plan().dense_matrix_i8 == ShaderId::Count, "the refusal: the plan has the dense matrix kernel");
        CHECK_MSG(has(said, "dense_matrix cannot run") && has(said, "no fp16 matrix shape"), "the refusal: the report does not say why: %s", said.c_str());
        std::printf("REFUSAL no matrix shape: %s\n", said.c_str());
    }
    // the checks of the plain op: a misaligned offset and a wrong size, with the form selected
    constexpr int kRows = 64, kK = 512, kTokens = 64;
    Plane p = make_plane(dev, MatvecKind::I8, kRows, kK, 31u);
    const std::vector<float> x = make_activations(kTokens, kK, 91u);
    std::string said;
    CHECK_MSG(dev.select_kernels(matrix_choices(true), &said).ok, "select_kernels: %s", said.c_str());
    {
        // the least rows: with the default of 32, a window of fewer tokens runs the plain form
        KernelChoices c;
        c.dense_matrix = true;
        CHECK_MSG(dev.select_kernels(c, &said).ok && dev.kernel_plan().dense_matrix_min_rows == (uint32_t) kMinRows, "the least rows: the plan's is %u", dev.kernel_plan().dense_matrix_min_rows);
        const std::vector<float> few = make_activations(kMinRows - 1, kK, 91u);
        const std::vector<float> plain_few = run(dev, p, few, kMinRows - 1, false, nullptr, kMinRows);
        const std::vector<float> matrix_few = run(dev, p, few, kMinRows - 1, true, nullptr, kMinRows);
        CHECK_MSG(same_bits(plain_few, matrix_few), "the least rows: a window of %d tokens is not the plain form's bits", kMinRows - 1);
        std::printf("REFUSAL fewer than %d rows: the plain form's bits\n", kMinRows);
        CHECK_MSG(dev.select_kernels(matrix_choices(true), &said).ok, "select_kernels: %s", said.c_str());
    }
    {
        // the codes at an offset that is not a multiple of a word
        std::vector<uint8_t> bytes(p.plane.size() + 1, 0);
        std::memcpy(bytes.data() + 1, p.plane.data(), p.plane.size());
        Span w = upload_raw(dev, bytes, Dtype::U8, bytes.size());
        w.offset = 1;
        w.count = bytes.size() - 1;
        Span sx = upload_floats(dev, x), sy = upload_floats(dev, std::vector<float>((size_t) kRows * kTokens, 0.0f));
        expect_refusal(dev, p, w, sx, sy, kTokens, "multiple of 4 bytes", "a misaligned offset");
        dev.free(w.buf);
        dev.free(sx.buf);
        dev.free(sy.buf);
    }
    {
        // a result span too small
        Span sx = upload_floats(dev, x), sy = upload_floats(dev, std::vector<float>((size_t) kRows * kTokens, 0.0f));
        sy.count = (size_t) kRows * kTokens - 1;
        expect_refusal(dev, p, p.w, sx, sy, kTokens, "y holds", "a wrong size");
        dev.free(sx.buf);
        dev.free(sy.buf);
    }
    for (Span* z : {&p.w, &p.scales})
        if (z->buf.bytes) dev.free(z->buf);
}

// ------------------------------------------------------------------------------------------------------------------ the fp16 activations' own error

/// The precision: with activations that are not fp16-exact, the coding pass's rounding is the error, and it is of the rule's own order.
void mode_precision(VulkanDevice& dev) {
    constexpr int kRows = 128, kK = 2048, kTokens = 64;
    Plane p = make_plane(dev, MatvecKind::I8, kRows, kK, 77u);
    const std::vector<float> x = random_floats((size_t) kTokens * kK, -2.0f, 2.0f, 91u);
    const std::vector<double> ref = oracle(p, x, kTokens);
    const std::vector<float> plain = run(dev, p, x, kTokens, false);
    const std::vector<float> matrix = run(dev, p, x, kTokens, true);
    double rms_matrix = 0.0, rms_plain = 0.0, scale = 0.0;
    for (int r = 0; r < kRows; ++r) {
        const Errors a = row_errors(matrix, ref, kRows, kTokens, r);
        const Errors b = row_errors(plain, ref, kRows, kTokens, r);
        rms_matrix = std::max(rms_matrix, a.rms);
        rms_plain = std::max(rms_plain, b.rms);
        scale = std::max(scale, a.scale);
    }
    const double rel_matrix = rms_matrix / scale, rel_plain = rms_plain / scale;
    size_t apart = 0;
    for (size_t i = 0; i < matrix.size(); ++i) apart += matrix[i] != plain[i];
    CHECK_MSG(apart > 0, "the precision: the matrix form's bits are the plain form's");
    CHECK_MSG(rel_matrix <= 1e-3, "the precision: the relative rms error %.6g is over the coding rule's own order (2^-11)", rel_matrix);
    std::printf("PRECISION arbitrary f32 activations: the relative rms error of the matrix form %.6g, the plain form's %.6g (the fp16 rounding of an activation carries 2^-11)\n", rel_matrix, rel_plain);
    for (Span* z : {&p.w, &p.scales})
        if (z->buf.bytes) dev.free(z->buf);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s (a CI stand-in when it is lavapipe: correctness, not performance)\n", dev.desc().name.c_str());
    // the form needs the device's fp16 cooperative matrices: a device without them runs the plain form and the report says why
    KernelChoices c;
    c.dense_matrix = true;
    std::string said;
    const Outcome o = dev.select_kernels(c, &said);
    if (!o.ok || dev.kernel_plan().dense_matrix_i8 == ShaderId::Count) {
        std::printf("%s: the dense matrix products: %s\n", std::getenv("BASALT_TEST_EXPECT_COOPMAT") != nullptr ? "FAIL" : "SKIP", said.c_str());
        return std::getenv("BASALT_TEST_EXPECT_COOPMAT") != nullptr ? 1 : kSkipExit;
    }
    std::printf("%s\n", said.c_str());
    if (mode == "values") mode_values(dev);
    else if (mode == "grouping") mode_grouping(dev);
    else if (mode == "special") mode_special(dev);
    else if (mode == "faults") mode_faults(dev);
    else if (mode == "refusals") mode_refusals(dev);
    else if (mode == "precision") mode_precision(dev);
    else {
        std::printf("usage: vulkan_dense_matrix_test values | grouping | special | faults | refusals | precision\n");
        return 2;
    }
    return finish("vulkan_dense_matrix_test");
}
