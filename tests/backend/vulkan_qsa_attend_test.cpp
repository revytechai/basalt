// tests/backend/vulkan_qsa_attend_test.cpp - the attention half of a sparse-attention (QSA) layer on a Vulkan device (lavapipe in the host
// build), against a reference in double: decode attention over a SELECTION of cells of a paged cache (qsa_attend_splitk + qsa_merge, fp16 and
// int8 pools), the output gate (qsa_gate_apply) and the partial multimodal rotary the layer applies to the query and key (the rope op with a
// host-built YaRN table: 64 of 256 channels).
//   vulkan_qsa_attend_test attend | gate | rope
// The pools are written here by a fixture writer (a cell's key and value rows in the page the table names, the int8 form with its f16 scale per 64
// values), so the ops read exactly what a cache would hold. Qwen4-35B-A3B's shape: 24 query heads, 2 key/value heads (12 query heads share one),
// head width 256, pages of 4 cells.
#include "vulkan_test_util.hpp"

#include "kvqsa_shared.hpp"

#include "basalt/backend/rope_table.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace vkt;

namespace {

constexpr int kHeads = 24, kKvHeads = 2, kHd = 256, kPage = 4, kGroup = kHeads / kKvHeads;
constexpr int kCells = 4000, kPages = kCells / kPage;
constexpr float kScale = 1.0f / 16.0f;   // 1 / sqrt(head_dim)

// worst |got - ref| over the largest |ref| of the tensor: f32 sums over up to 2051 cells and 256 dims against double, the decode of an int8 value in both
constexpr double kAttendTol = 5e-6;
// scores of a few hundred: an f32 score is off by about eps * |s| (6e-8 * 500 = 3e-5), and a softmax this sharp turns an error in a score into the same
// relative error in its weight, so the bound for that case is the score's own
constexpr double kLargeScoreTol = 5e-4;
constexpr double kGateTol = 4e-7;
constexpr double kRopeAbsTol = 2e-6;
constexpr double kFalsifierFactor = 20;

Span zeros(Device& d, size_t n, float fill = -7.0f) { return upload_floats(d, std::vector<float>(n, fill)); }

// ----------------------------------------------------------------------------------------------------------------------------- the fixture

struct Cache {
    std::vector<int32_t> table;                 // logical page -> physical page
    std::vector<int32_t> owner;                 // physical page -> logical page (the table's inverse)
    std::vector<float> k, v;                    // the values a read must give, [cell][kv head][head_dim], as f16 rounds them (decoded, for int8)
    std::vector<uint8_t> k_raw, v_raw, k_scale_raw, v_scale_raw;   // the pools as bytes: f16 halves, or int8 codes and f16 scales
    bool int8 = false;
};

size_t row_of(const std::vector<int32_t>& table, int cell, int h) { return ((size_t) table[(size_t) (cell / kPage)] * kKvHeads + h) * kPage + (size_t) (cell % kPage); }

// the fixture writer: random rows, a permuted page table, each cell's rows written where the table sends them
Cache make_cache(bool int8, uint32_t seed) {
    Cache c;
    c.int8 = int8;
    std::vector<int32_t> perm(kPages);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(perm.begin(), perm.end(), rng);
    c.table = perm;
    c.owner.assign((size_t) kPages, -1);   // the table's inverse: the logical page that holds a physical page
    for (int p = 0; p < kPages; ++p) c.owner[(size_t) perm[(size_t) p]] = p;
    const size_t rows = (size_t) kPages * kKvHeads * kPage;
    c.k.assign((size_t) kCells * kKvHeads * kHd, 0.0f);
    c.v = c.k;
    if (!int8) {
        c.k_raw.assign(rows * kHd * 2, 0);
        c.v_raw = c.k_raw;
    } else {
        c.k_raw.assign(rows * kHd, 0);
        c.v_raw = c.k_raw;
        c.k_scale_raw.assign(rows * (kHd / 64) * 2, 0);
        c.v_scale_raw = c.k_scale_raw;
    }
    for (int which = 0; which < 2; ++which) {
        std::vector<float>& vals = which == 0 ? c.k : c.v;
        std::vector<uint8_t>& raw = which == 0 ? c.k_raw : c.v_raw;
        std::vector<uint8_t>& sraw = which == 0 ? c.k_scale_raw : c.v_scale_raw;
        const std::vector<float> src = random_floats(vals.size(), -1.0f, 1.0f, seed + 10 + (uint32_t) which);
        for (int cell = 0; cell < kCells; ++cell)
            for (int h = 0; h < kKvHeads; ++h) {
                const size_t row = row_of(c.table, cell, h);
                const float* x = &src[((size_t) cell * kKvHeads + h) * kHd];
                float* out = &vals[((size_t) cell * kKvHeads + h) * kHd];
                if (!int8) {
                    for (int d = 0; d < kHd; ++d) {
                        const uint16_t half = to_half(x[d]);
                        std::memcpy(&raw[(row * kHd + (size_t) d) * 2], &half, 2);
                        out[d] = from_half(half);
                    }
                } else {
                    for (int g = 0; g < kHd / 64; ++g) {
                        float amax = 0;
                        for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(x[g * 64 + i]));
                        const uint16_t sh = to_half(amax / 127.0f);   // scale = fp16(max|x| / 127)
                        const float scale = from_half(sh);
                        std::memcpy(&sraw[(row * (kHd / 64) + (size_t) g) * 2], &sh, 2);
                        for (int i = 0; i < 64; ++i) {
                            const int code = scale == 0.0f ? 0 : std::max(-127, std::min(127, (int) std::nearbyint(x[g * 64 + i] / scale)));
                            raw[row * kHd + (size_t) (g * 64 + i)] = (uint8_t) (int8_t) code;
                            out[g * 64 + i] = from_half(to_half((float) code * scale));   // x' = fp16(code * scale)
                        }
                    }
                }
            }
    }
    return c;
}

struct DevCache {
    Span k, v, ks, vs, table;
    void free(Device& d) {
        for (Span* s : {&k, &v, &ks, &vs, &table}) if (s->buf.id) d.free(s->buf);
    }
};
DevCache upload_cache(Device& dev, const Cache& c) {
    DevCache d;
    const uint64_t n = (uint64_t) kPages * kKvHeads * kPage * kHd;
    d.k = upload_bytes(dev, c.k_raw, c.int8 ? Dtype::U8 : Dtype::F16, n);
    d.v = upload_bytes(dev, c.v_raw, c.int8 ? Dtype::U8 : Dtype::F16, n);
    if (c.int8) {
        d.ks = upload_bytes(dev, c.k_scale_raw, Dtype::F16, c.k_scale_raw.size() / 2);
        d.vs = upload_bytes(dev, c.v_scale_raw, Dtype::F16, c.v_scale_raw.size() / 2);
    }
    d.table = upload_ints(dev, c.table);
    return d;
}

// The cell a table off by one would read: the physical page before the one the table names, and the logical cell that holds it. A physical page before the first is not resident: the device reads zeros there.
int wrong_page_cell(const Cache& c, int cell) {
    const int phys = c.table[(size_t) (cell / kPage)] - 1;
    if (phys < 0) return -1;
    return c.owner[(size_t) phys] * kPage + (cell % kPage);
}

// the reference: softmax attention over the selected cells, in double, with the cells read through `table` (the right one, or a wrong one)
enum class Ref { Right, WrongPage };
std::vector<double> attend_ref(const Cache& c, const std::vector<float>& q, const std::vector<int32_t>& cells, Ref how) {
    std::vector<double> out((size_t) kHeads * kHd, 0.0);
    if (cells.empty()) return out;
    // the cells the read is of: the logical ones, or the ones a table off by one would read (a physical page read, not a logical cell)
    std::vector<int> read(cells.size());
    for (size_t j = 0; j < cells.size(); ++j) read[j] = how == Ref::WrongPage ? wrong_page_cell(c, cells[j]) : cells[j];
    for (int qh = 0; qh < kHeads; ++qh) {
        const int h = qh / kGroup;
        std::vector<double> s(cells.size());
        double m = -1e300;
        for (size_t j = 0; j < cells.size(); ++j) {
            const int cell = read[j];   // -1: the page is not resident, the read is of zeros
            double dot = 0;
            for (int d = 0; d < kHd; ++d) {
                const double kv = cell < 0 ? 0.0 : (double) c.k[((size_t) cell * kKvHeads + h) * kHd + d];
                dot += (double) q[(size_t) qh * kHd + d] * kv;
            }
            s[j] = dot * (double) kScale;
            m = std::max(m, s[j]);
        }
        double l = 0;
        for (double& x : s) { x = std::exp(x - m); l += x; }
        for (size_t j = 0; j < cells.size(); ++j) {
            const int cell = read[j];
            for (int d = 0; d < kHd; ++d) {
                const double vv = cell < 0 ? 0.0 : (double) c.v[((size_t) cell * kKvHeads + h) * kHd + d];
                out[(size_t) qh * kHd + d] += s[j] / l * vv;
            }
        }
    }
    return out;
}

std::vector<int32_t> random_selection(int count, uint32_t seed) { return ascending_selection(count, seed, kCells); }   // ascending, non-contiguous

// the buffers of an attend call: the query, the device cache with its table, the selection, the partials and the output
void bind_attend_buffers(QsaAttendArgs& a, const DevCache& dc, const Span& sq, const Span& ss, const Span& part, const Span& out) {
    a.q = sq; a.k = dc.k; a.v = dc.v; a.k_scale = dc.ks; a.v_scale = dc.vs; a.page_table = dc.table; a.sel = ss; a.partials = part; a.out = out;
}

struct Attend {
    bool ok = false;
    std::string why;
    std::vector<float> out;
};
// one call of the pair of ops over n_q queries; `sel` rows are [count, cells...] padded to cap
Attend run_attend(Device& dev, const Cache& cache, const DevCache& dc, const std::vector<float>& q, const std::vector<std::vector<int32_t>>& sels, int chunk) {
    Attend r;
    const int n_q = (int) sels.size();
    int cap = 1;
    for (const auto& s : sels) cap = std::max(cap, (int) s.size());
    std::vector<int32_t> sel((size_t) n_q * (1 + cap), 0);
    for (int i = 0; i < n_q; ++i) {
        sel[(size_t) i * (1 + cap)] = (int32_t) sels[(size_t) i].size();
        for (size_t j = 0; j < sels[(size_t) i].size(); ++j) sel[(size_t) i * (1 + cap) + 1 + j] = sels[(size_t) i][j];
    }
    Span sq = upload_floats(dev, q), ss = upload_ints(dev, sel);
    Span part = zeros(dev, qsa_attend_scratch_floats(n_q, cap, chunk, kHeads, kHd) + 4), out = zeros(dev, (size_t) n_q * kHeads * kHd);
    QsaAttendArgs a;
    bind_attend_buffers(a, dc, sq, ss, part, out);
    const AttendShape shape{.n_q = n_q, .n_head = kHeads, .n_head_kv = kKvHeads, .head_dim = kHd, .page_size = kPage, .cap = cap, .chunk = chunk, .scale = kScale, .int8 = cache.int8};
    const Outcome o = attend_splitk_merge(dev, a, shape);
    r.ok = o.ok;
    r.why = o.why;
    if (o.ok) r.out = download_floats(dev, out);
    (void) dev.sync();
    for (Span* s : {&sq, &ss, &part, &out}) dev.free(s->buf);
    return r;
}

// what every step of the attend test shares: the device, the cache and its upload, the query, and the pool's name
struct AttendEnv {
    Device& dev;
    const Cache& cache;
    const DevCache& dc;
    const std::vector<float>& q;
    const char* pool;
    bool int8;
};

// the selections: more than 2048 cells, non-contiguous and spanning many pages; the chunk edges; one cell; a short one; none
void attend_selections(const AttendEnv& env) {
    Device& dev = env.dev;
    const Cache& cache = env.cache;
    const DevCache& dc = env.dc;
    const std::vector<float>& q = env.q;
    const char* pool = env.pool;
    struct Case { const char* what; std::vector<int32_t> cells; };
    std::vector<Case> cases = {{"2051 cells (the layer's selection width)", random_selection(2051, 1)},
                               {"37 cells", random_selection(37, 2)},
                               {"63 cells", random_selection(63, 3)},
                               {"64 cells", random_selection(64, 4)},
                               {"65 cells", random_selection(65, 5)},
                               {"128 cells", random_selection(128, 6)},
                               {"129 cells", random_selection(129, 7)},
                               {"1 cell", {1234}},
                               {"every cell of 16 whole pages", {}}};
    for (int i = 0; i < 64; ++i) cases.back().cells.push_back(100 + i);
    for (const Case& c : cases) {
        double worst = 0;
        for (const int chunk : {64, 128}) {
            const Attend r = run_attend(dev, cache, dc, q, {c.cells}, chunk);
            CHECK_MSG(r.ok, "%s %s chunk %d: %s", pool, c.what, chunk, r.why.c_str());
            if (!r.ok) continue;
            const double e = rel_err(r.out, attend_ref(cache, q, c.cells, Ref::Right));
            worst = std::max(worst, e);
            CHECK_MSG(e <= kAttendTol, "%s %s chunk %d: worst rel %.3g > %.3g", pool, c.what, chunk, e, kAttendTol);
        }
        std::printf("qsa attend %s, %s: worst rel %.3g (tolerance %.3g)\n", pool, c.what, worst, kAttendTol);
    }
}

// the reference of the wrong page: reading the cell the table does not send us to is far from the device
void attend_wrong_page(const AttendEnv& env) {
    Device& dev = env.dev;
    const Cache& cache = env.cache;
    const DevCache& dc = env.dc;
    const std::vector<float>& q = env.q;
    const char* pool = env.pool;
        const std::vector<int32_t> cells = random_selection(300, 9);
        const Attend r = run_attend(dev, cache, dc, q, {cells}, 64);
        CHECK(r.ok);
        if (r.ok) {
            const double e = rel_err(r.out, attend_ref(cache, q, cells, Ref::WrongPage));
            std::printf("falsifier, %s cells read in the wrong page: %.3g away (needs more than %.3g)\n", pool, e, kFalsifierFactor * kAttendTol);
            CHECK(e > kFalsifierFactor * kAttendTol);
        }
}

// the split does not change the answer: one chunk size gives the same bits every time; two chunk sizes group the sums differently, so they agree to rounding, not bit for bit
void attend_split_bits(const AttendEnv& env) {
    Device& dev = env.dev;
    const Cache& cache = env.cache;
    const DevCache& dc = env.dc;
    const std::vector<float>& q = env.q;
    const char* pool = env.pool;
        const std::vector<int32_t> cells = random_selection(2051, 11);
        const Attend a = run_attend(dev, cache, dc, q, {cells}, 64), b = run_attend(dev, cache, dc, q, {cells}, 64), c = run_attend(dev, cache, dc, q, {cells}, 128);
        CHECK(a.ok && b.ok && c.ok);
        if (a.ok && b.ok && c.ok) {
            CHECK_MSG(std::memcmp(a.out.data(), b.out.data(), a.out.size() * 4) == 0, "%s: chunk 64 twice gives different bits", pool);
            double diff = 0, mx = 1e-30;
            for (size_t i = 0; i < a.out.size(); ++i) { diff = std::max(diff, (double) std::fabs(a.out[i] - c.out[i])); mx = std::max(mx, (double) std::fabs(a.out[i])); }
            std::printf("%s: chunk 64 against chunk 128 over 2051 cells: worst %.3g of the largest value (bit-identical twice at one chunk size; "
                        "two sizes group the f32 sums differently)\n", pool, diff / mx);
            CHECK(diff / mx <= kAttendTol);
        }
}

// three queries at once, each with its own selection (one empty): rows do not leak into each other
void attend_three_queries(const AttendEnv& env) {
    Device& dev = env.dev;
    const Cache& cache = env.cache;
    const DevCache& dc = env.dc;
    const char* pool = env.pool;
        const std::vector<std::vector<int32_t>> sels = {random_selection(500, 21), {}, random_selection(70, 22)};
        std::vector<float> q3;
        for (int i = 0; i < 3; ++i) { const std::vector<float> qi = random_floats((size_t) kHeads * kHd, -1.0f, 1.0f, 30 + (uint32_t) i); q3.insert(q3.end(), qi.begin(), qi.end()); }
        const Attend r = run_attend(dev, cache, dc, q3, sels, 64);
        CHECK_MSG(r.ok, "three queries: %s", r.why.c_str());
        if (r.ok)
            for (int i = 0; i < 3; ++i) {
                const std::vector<float> qi(q3.begin() + (long) i * kHeads * kHd, q3.begin() + (long) (i + 1) * kHeads * kHd);
                const std::vector<float> gi(r.out.begin() + (long) i * kHeads * kHd, r.out.begin() + (long) (i + 1) * kHeads * kHd);
                CHECK_MSG(rel_err(gi, attend_ref(cache, qi, sels[(size_t) i], Ref::Right)) <= kAttendTol, "%s query %d of 3", pool, i);
                if (sels[(size_t) i].empty()) { bool zero = true; for (float f : gi) zero = zero && f == 0.0f; CHECK_MSG(zero, "an empty selection must give zeros"); }
            }
}

// the log-sum-exp shift: scores far above 88 (the f32 exp's limit). The merge, with its shift, stays finite and equal to double; the same chain without it (exp of the raw score, added up) overflows
void attend_large_scores(const AttendEnv& env) {
    Device& dev = env.dev;
    const Cache& cache = env.cache;
    const DevCache& dc = env.dc;
    const std::vector<float>& q = env.q;
    const char* pool = env.pool;
        std::vector<float> big(q.size());
        for (size_t i = 0; i < q.size(); ++i) big[i] = q[i] * 400.0f;
        const std::vector<int32_t> cells = random_selection(700, 13);
        const Attend r = run_attend(dev, cache, dc, big, {cells}, 64);
        CHECK(r.ok);
        if (r.ok) {
            const double e = rel_err(r.out, attend_ref(cache, big, cells, Ref::Right));
            float worst_score = 0, unshifted = 0;
            for (int qh = 0; qh < kHeads; ++qh)
                for (int32_t cell : cells) {
                    double dot = 0;
                    for (int d = 0; d < kHd; ++d) dot += (double) big[(size_t) qh * kHd + d] * cache.k[((size_t) cell * kKvHeads + qh / kGroup) * kHd + d];
                    worst_score = std::max(worst_score, (float) (dot * kScale));
                    unshifted += std::exp((float) (dot * kScale));
                }
            std::printf("%s large scores (largest %.0f, exp overflows f32 above 88): the shifted merge is %.3g from double (bound %.3g); the unshifted sum is %s\n", pool,
                        worst_score, e, kLargeScoreTol, std::isfinite(unshifted) ? "finite" : "inf");
            CHECK(worst_score > 100.0f);
            CHECK(std::isfinite(unshifted) == false);
            CHECK_MSG(e <= kLargeScoreTol, "large scores: %.3g > %.3g", e, kLargeScoreTol);
        }
}

// the refusals: partials too small, a chunk that is not a multiple of 64, a head count the groups do not divide
void attend_refusals(const AttendEnv& env) {
    Device& dev = env.dev;
    const DevCache& dc = env.dc;
    const std::vector<float>& q = env.q;
    const bool int8 = env.int8;
        Span sq = upload_floats(dev, q), ss = upload_ints(dev, std::vector<int32_t>(3, 0)), part = zeros(dev, 16), out = zeros(dev, (size_t) kHeads * kHd);
        QsaAttendArgs a;
        bind_attend_buffers(a, dc, sq, ss, part, out);
        a.n_head = kHeads; a.n_head_kv = kKvHeads; a.head_dim = kHd; a.page_size = kPage; a.cap = 2; a.chunk = 64; a.scale = kScale; a.int8 = int8;
        Outcome r1 = dev.ops().qsa_attend_splitk(dev, dev.queue(), a);   // partials too small
        CHECK(!r1.ok && has(r1.why, "partials"));
        a.partials = zeros(dev, (size_t) qsa_attend_scratch_floats(1, 2, 64, kHeads, kHd));
        a.chunk = 48;
        Outcome r2 = dev.ops().qsa_attend_splitk(dev, dev.queue(), a);
        CHECK(!r2.ok && has(r2.why, "chunk") && has(r2.why, "48"));
        a.chunk = 64;
        a.n_head = 25;
        Outcome r3 = dev.ops().qsa_attend_splitk(dev, dev.queue(), a);
        CHECK(!r3.ok && has(r3.why, "25") && has(r3.why, "2"));
        for (Span* s : {&sq, &ss, &part, &out, &a.partials}) dev.free(s->buf);
}

int mode_attend(Device& dev) {
    if (!op_present(dev, dev.ops().qsa_attend_splitk != nullptr && dev.ops().qsa_merge != nullptr, "qsa_attend_splitk and qsa_merge")) return 1;
    for (const bool int8 : {false, true}) {
        const Cache cache = make_cache(int8, 100 + (int8 ? 1 : 0));
        DevCache dc = upload_cache(dev, cache);
        const std::vector<float> q = random_floats((size_t) kHeads * kHd, -1.0f, 1.0f, 7);
        const AttendEnv env{dev, cache, dc, q, int8 ? "int8" : "fp16", int8};
        attend_selections(env);
        attend_wrong_page(env);
        attend_split_bits(env);
        attend_three_queries(env);
        attend_large_scores(env);
        attend_refusals(env);
        dc.free(dev);
    }
    return 0;
}

int mode_gate(Device& dev) {
    if (!op_present(dev, dev.ops().qsa_gate_apply != nullptr, "qsa_gate_apply")) return 1;
    const std::vector<float> attn = random_floats((size_t) kHeads * kHd, -2.0f, 2.0f, 5), qfull = random_floats((size_t) kHeads * 2 * kHd, -4.0f, 4.0f, 6);
    Span sa = upload_floats(dev, attn), sq = upload_floats(dev, qfull), so = zeros(dev, attn.size());
    const Outcome o = dev.ops().qsa_gate_apply(dev, dev.queue(), sa, sq, so, kHeads, kHd);
    CHECK_MSG(o.ok, "qsa_gate_apply: %s", o.why.c_str());
    if (!o.ok) return 1;
    const std::vector<float> got = download_floats(dev, so);
    std::vector<double> ref(attn.size()), first_half(attn.size());
    for (int h = 0; h < kHeads; ++h)
        for (int d = 0; d < kHd; ++d) {
            const size_t i = (size_t) h * kHd + d;
            ref[i] = (double) attn[i] / (1.0 + std::exp(-(double) qfull[(size_t) h * 2 * kHd + kHd + d]));   // the SECOND half is the gate
            first_half[i] = (double) attn[i] / (1.0 + std::exp(-(double) qfull[(size_t) h * 2 * kHd + d]));
        }
    const double e = rel_err(got, ref), wrong = rel_err(got, first_half);
    std::printf("qsa_gate_apply: worst rel %.3g (tolerance %.3g); the gate read from the first half is %.3g away (needs more than %.3g)\n", e, kGateTol, wrong,
                kFalsifierFactor * kGateTol);
    CHECK(e <= kGateTol);
    CHECK(wrong > kFalsifierFactor * kGateTol);
    // in place gives the same bits
    const Outcome in = dev.ops().qsa_gate_apply(dev, dev.queue(), sa, sq, sa, kHeads, kHd);
    CHECK(in.ok);
    const std::vector<float> inplace = download_floats(dev, sa);
    CHECK(std::memcmp(inplace.data(), got.data(), got.size() * 4) == 0);
    Span small = zeros(dev, 10);
    const Outcome bad = dev.ops().qsa_gate_apply(dev, dev.queue(), small, sq, so, kHeads, kHd);
    CHECK(!bad.ok && has(bad.why, "attn") && has(bad.why, "10"));
    for (Span* s : {&sa, &sq, &so, &small}) dev.free(s->buf);
    return 0;
}

// ------------------------------------------------------------------------------------------------------------------------------- rope

// the rope test's inputs, and the two ways to rotate them: the reference and the device
struct RopeCase {
    static constexpr int kRot = 64, kRows = 6, kRopeHeads = kHeads + kKvHeads, kPositions = 8192;
    Device& dev;
    basalt::kernels::RopeScaling yarn;
    std::vector<float> table, full_table, x;
    std::vector<int32_t> positions = {0, 1, 17, 2047, 4096, 8191};
    explicit RopeCase(Device& d) : dev(d) {
        yarn.type = basalt::kernels::RopeScalingType::YaRN;
        yarn.freq_base = 1e7;
        yarn.factor = 4.0;
        yarn.orig_ctx = 2048;
        yarn.ext_factor = 1.0;
        table = basalt::backend::build_rope_table(yarn, kRot, kPositions);
        full_table = basalt::backend::build_rope_table(yarn, kHd, kPositions);
        x = random_floats((size_t) kRows * kRopeHeads * kHd, -1.0f, 1.0f, 3);
    }
    // the reference: neox pairs (i, i + n_rot / 2) rotated by the table row of the position (or of the row itself)
    std::vector<double> rotate(const std::vector<float>& tab, int n_rot, bool per_row_table) const {
        std::vector<double> y(x.begin(), x.end());
        for (int r = 0; r < kRows; ++r)
            for (int h = 0; h < kRopeHeads; ++h)
                for (int i = 0; i < n_rot / 2; ++i) {
                    const size_t base = ((size_t) r * kRopeHeads + h) * kHd;
                    const size_t trow = (size_t) (per_row_table ? r : positions[(size_t) r]) * n_rot;
                    const double c = tab[trow + i], s = tab[trow + n_rot / 2 + i];
                    const double a = x[base + i], b = x[base + i + n_rot / 2];
                    y[base + i] = a * c - b * s;
                    y[base + i + n_rot / 2] = a * s + b * c;
                }
        return y;
    }
    // the device's rope over a copy of x
    std::vector<float> run(const std::vector<float>& tab, const std::vector<int32_t>& pos, int n_rot) const {
        Span sx = upload_floats(dev, x), st = upload_floats(dev, tab), sp = upload_ints(dev, pos);
        const Outcome o = dev.ops().rope(dev, dev.queue(), {.x = sx, .table = st, .positions = sp, .rows = kRows, .n_heads = kRopeHeads, .head_dim = kHd, .n_rot = n_rot, .neox = true});
        CHECK_MSG(o.ok, "rope: %s", o.why.c_str());
        std::vector<float> got = o.ok ? download_floats(dev, sx) : std::vector<float>();
        for (Span* s : {&sx, &st, &sp}) dev.free(s->buf);
        return got;
    }
};

// text: 64 of 256 channels, the YaRN table by position; the other 192 channels come back bit for bit
std::vector<float> rope_text_channels(const RopeCase& c) {
    const int kRot = RopeCase::kRot, kRows = RopeCase::kRows, kRopeHeads = RopeCase::kRopeHeads;
    const std::vector<float> got = c.run(c.table, c.positions, kRot);
    const std::vector<double> ref = c.rotate(c.table, kRot, false);
    double worst = 0;
    bool tail_same = true;
    for (int r = 0; r < kRows; ++r)
        for (int h = 0; h < kRopeHeads; ++h)
            for (int d = 0; d < kHd; ++d) {
                const size_t i = ((size_t) r * kRopeHeads + h) * kHd + d;
                if (d >= kRot) tail_same = tail_same && got[i] == c.x[i];
                else worst = std::max(worst, std::fabs((double) got[i] - ref[i]));
            }
    std::printf("rope 64 of 256 channels, YaRN table, positions to 8191: worst abs %.3g (tolerance %.3g); the 192 other channels bit-identical: %s\n", worst, kRopeAbsTol,
                tail_same ? "yes" : "NO");
    CHECK(worst <= kRopeAbsTol);
    CHECK(tail_same);
    return got;
}

// the falsifier: rotating every channel (a 256-wide table) is far from the partial rotation, in the channels the layer must leave alone
void rope_all_channels_falsifier(const RopeCase& c, const std::vector<float>& got) {
    const int kRot = RopeCase::kRot, kRows = RopeCase::kRows, kRopeHeads = RopeCase::kRopeHeads;
    const std::vector<float> all = c.run(c.full_table, c.positions, kHd);
    double tail_move = 0;
    for (int r = 0; r < kRows; ++r)
        for (int h = 0; h < kRopeHeads; ++h)
            for (int d = kRot; d < kHd; ++d) {
                const size_t i = ((size_t) r * kRopeHeads + h) * kHd + d;
                tail_move = std::max(tail_move, (double) std::fabs(all[i] - got[i]));
            }
    std::printf("falsifier, rope applied to all 256 channels: the channels past 64 move by %.3g (needs more than %.3g)\n", tail_move, 1000 * kRopeAbsTol);
    CHECK(tail_move > 1000 * kRopeAbsTol);
}

// text has t = h = w: a row of build_mrope_rows is the table's row of that position, bit for bit
void rope_text_mrope(const RopeCase& c) {
    const int kRot = RopeCase::kRot, kRows = RopeCase::kRows;
    std::vector<int32_t> thw;
    for (int p : c.positions) { thw.push_back(p); thw.push_back(p); thw.push_back(p); }
    const std::vector<float> rows = basalt::backend::build_mrope_rows(c.yarn, kRot, thw.data(), kRows);
    CHECK(rows.size() == (size_t) kRows * kRot);
    bool same = rows.size() == (size_t) kRows * kRot;
    for (int r = 0; same && r < kRows; ++r) same = std::memcmp(&rows[(size_t) r * kRot], &c.table[(size_t) c.positions[(size_t) r] * kRot], kRot * 4) == 0;
    CHECK_MSG(same, "text M-RoPE rows are not the table's rows");
}

// the largest difference between the device's rows and the reference whose pair i takes the position of component `component(i)` of the row's (t, h, w)
double mrope_worst(const RopeCase& c, const std::vector<float>& g, const std::vector<int32_t>& thw, bool one_stream) {
    const int kRot = RopeCase::kRot, kRows = RopeCase::kRows, kRopeHeads = RopeCase::kRopeHeads;
    double worst = 0;
    for (int r = 0; r < kRows; ++r)
        for (int h = 0; h < kRopeHeads; ++h)
            for (int i = 0; i < kRot / 2; ++i) {
                const int p = thw[(size_t) r * 3 + (one_stream ? 0 : (size_t) (i % 3))];
                const double cs = c.table[(size_t) p * kRot + i], sn = c.table[(size_t) p * kRot + kRot / 2 + i];
                const size_t base = ((size_t) r * kRopeHeads + h) * kHd;
                const double a = c.x[base + i], b = c.x[base + i + kRot / 2];
                worst = std::max(worst, std::fabs((double) g[base + i] - (a * cs - b * sn)));
                if (!one_stream) worst = std::max(worst, std::fabs((double) g[base + i + kRot / 2] - (a * sn + b * cs)));
            }
    return worst;
}

// an image token (t, h, w) = (p, p + y, p + x): pair i takes the position of component i % 3; the rope op reads row r of the host-built rows
void rope_image_mrope(const RopeCase& c) {
    const int kRot = RopeCase::kRot, kRows = RopeCase::kRows;
    const std::vector<int32_t> thw = {100, 103, 107, 100, 101, 100, 5, 5, 9, 2047, 2050, 2049, 4000, 4000, 4100, 8000, 8010, 8191};
    const std::vector<float> rows = basalt::backend::build_mrope_rows(c.yarn, kRot, thw.data(), kRows);
    CHECK(rows.size() == (size_t) kRows * kRot);
    if (rows.size() != (size_t) kRows * kRot) return;
    const std::vector<float> g = c.run(rows, {0, 1, 2, 3, 4, 5}, kRot);
    // the reference: each pair's angle from the position table at the component's position, written independently of build_mrope_rows
    const double w2 = mrope_worst(c, g, thw, false);
    // and the same rows read as if every pair took the time position are far away: the streams are told apart
    const double one_stream = mrope_worst(c, g, thw, true);
    std::printf("interleaved M-RoPE rows for image tokens: worst abs %.3g (tolerance %.3g); all pairs on the time position is %.3g away\n", w2, kRopeAbsTol, one_stream);
    CHECK(w2 <= kRopeAbsTol);
    CHECK(one_stream > 1000 * kRopeAbsTol);
}

int mode_rope(Device& dev) {
    if (!op_present(dev, dev.ops().rope != nullptr, "rope")) return 1;
    const RopeCase c(dev);
    const std::vector<float> got = rope_text_channels(c);
    rope_all_channels_falsifier(c, got);
    rope_text_mrope(c);
    rope_image_mrope(c);
    return 0;
}

}  // namespace

// What the int8 pool's dequantisation gives, on its own: a query that selects ONE cell attends with weight 1, so its output is that cell's V read back, which the shader
// makes as f16(code * scale) (code a signed byte, scale an f16). Each element is told apart: the f16-rounded value the contract wants, the unrounded f32 product (a driver that
// folds the pack/unpack round trip away gives that), or neither (a wrong sign or byte), by the sign of the code. The verdict names which; a driver that is wrong is a failure
// with that name, so a failing qsa_attend int8 case says why.
int mode_int8_dequant(Device& dev) {
    if (!op_present(dev, dev.ops().qsa_attend_splitk != nullptr && dev.ops().qsa_merge != nullptr, "qsa_attend_splitk and qsa_merge")) return 1;
    const Cache cache = make_cache(true, 101);
    DevCache dc = upload_cache(dev, cache);
    const int n_q = 16;
    const std::vector<float> q = random_floats((size_t) n_q * kHeads * kHd, -1.0f, 1.0f, 7);
    std::vector<std::vector<int32_t>> sels;
    for (int i = 0; i < n_q; ++i) sels.push_back({(i * 37 + 11) % kCells});
    const Attend r = run_attend(dev, cache, dc, q, sels, 64);
    CHECK_MSG(r.ok, "int8 dequant: %s", r.why.c_str());
    if (!r.ok) { dc.free(dev); return 1; }
    size_t rounded[2] = {0, 0}, unrounded_only[2] = {0, 0}, neither[2] = {0, 0}, total[2] = {0, 0};   // [0] code >= 0, [1] code < 0
    for (int i = 0; i < n_q; ++i) {
        const int cell = sels[(size_t) i][0];
        for (int qh = 0; qh < kHeads; ++qh) {
            const int h = qh / kGroup;
            const size_t row = row_of(cache.table, cell, h);
            for (int d = 0; d < kHd; ++d) {
                const int code = (int8_t) cache.v_raw[row * kHd + (size_t) d];
                uint16_t sh;
                std::memcpy(&sh, &cache.v_scale_raw[(row * (kHd / 64) + (size_t) (d / 64)) * 2], 2);
                const float product = (float) code * from_half(sh);
                const float want = cache.v[((size_t) cell * kKvHeads + h) * kHd + (size_t) d];   // fp16(code * scale)
                const float got = r.out[((size_t) i * kHeads + qh) * kHd + (size_t) d];
                const int sg = code < 0 ? 1 : 0;
                ++total[sg];
                if (std::memcmp(&got, &want, 4) == 0) ++rounded[sg];
                else if (std::memcmp(&got, &product, 4) == 0) ++unrounded_only[sg];
                else ++neither[sg];
            }
        }
    }
    for (int sg = 0; sg < 2; ++sg)
        std::printf("int8 dequant, codes %s: %zu elements, f16-rounded (the contract) %zu, f32 product unrounded %zu, neither %zu\n", sg ? "< 0" : ">= 0", total[sg], rounded[sg],
                    unrounded_only[sg], neither[sg]);
    const size_t unr = unrounded_only[0] + unrounded_only[1], nei = neither[0] + neither[1];
    CHECK_MSG(unr == 0, "int8 dequant: %zu elements are the f32 product, not f16(code * scale): this driver folds packHalf2x16 then unpackHalf2x16 away", unr);
    CHECK_MSG(neither[1] == 0 || neither[0] != 0, "int8 dequant: %zu negative codes are wrong and no positive one: the signed bitfieldExtract of this driver", neither[1]);
    CHECK_MSG(nei == 0, "int8 dequant: %zu elements are neither the rounded nor the unrounded value", nei);
    dc.free(dev);
    return 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    open_or_skip(e);
    Device& dev = *e.dev;
    if (mode == "attend") mode_attend(dev);
    else if (mode == "int8_dequant") mode_int8_dequant(dev);
    else if (mode == "gate") mode_gate(dev);
    else if (mode == "rope") mode_rope(dev);
    else { std::printf("usage: vulkan_qsa_attend_test attend | int8_dequant | gate | rope\n"); return 2; }
    return finish(("vulkan_qsa_attend_test " + mode).c_str());
}
