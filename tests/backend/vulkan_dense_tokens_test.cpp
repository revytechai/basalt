// tests/backend/vulkan_dense_tokens_test.cpp - KernelChoices::dense_tokens (backend.hpp): the dense matvecs of a window (matvec_i8_rows, matvec_fp8_rows, matvec_bf16, head_i8_w8a8) with a workgroup
// per matrix row and 16 tokens, so that a weight word is loaded and decoded once for the 16 tokens instead of once a token. The plain form makes rows x tokens workgroups; this form makes
// rows x ceil(tokens / 16). Every token's result must be the plain form's bit for bit (the same split of the words over the 64 invocations, the same order of additions, the same tree), for 1, 2, 3, 4, 7, 8,
// 9, 15, 16, 17 and 128 tokens, the row counts of the model, and a matrix above one binding (row windows). Modes: i8, fp8, bf16, head, windows, limits, and bench (what a call costs, below).
#include "vulkan_test.hpp"

#include "dense_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

using namespace vkt;

namespace {

constexpr int kTokens = 16;   // tokens a workgroup of the variant
constexpr uint32_t kAxis = 65535;
bool g_windowed = false;   // the matrix is above one binding: a dispatch a window, so the grids are checked as fewer workgroups, not as one grid

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

/// The workgroups row_groups(count) asks for: the x axis, times the y axis that holds the rest.
uint64_t grid_of(uint64_t count) {
    const uint64_t x = std::min<uint64_t>(count, kAxis);
    return x * ((count + x - 1) / x);
}

struct Plane {
    MatvecKind kind = MatvecKind::I8;
    Span w, scales;
    int rows = 0, K = 0;
    std::vector<uint8_t> codes;   // the host copy of the codes (i8 with its scales, fp8, bf16), for the head's reference and for the bench's copies
    std::vector<uint8_t> scale_bytes;   // fp8: the host copy of the row scales
};

Span scratch_floats(Device& d, size_t n) { return upload_floats(d, std::vector<float>(n, -7.0f)); }

// The results go to a span of n floats in a buffer with a tail of kGuard floats after it, which no op may write: a form that handled a token past the last would show there.
constexpr size_t kGuard = 4096;
Span guarded_floats(Device& d, size_t n) {
    Span s = scratch_floats(d, n + kGuard);
    s.count = n;
    return s;
}
std::vector<float> read_guarded(Device& d, Span s, bool& tail_intact) {
    const size_t n = s.count;
    s.count = n + kGuard;
    std::vector<float> all = download_floats(d, s);
    tail_intact = std::all_of(all.begin() + (long) n, all.end(), [](float v) { return v == -7.0f; });
    all.resize(n);
    return all;
}

uint16_t bf16_bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return (uint16_t) (u >> 16); }

Plane make_plane(Device& dev, MatvecKind kind, int rows, int K, uint32_t seed) {
    Plane p;
    p.kind = kind;
    p.rows = rows;
    p.K = K;
    std::mt19937 rng(seed);
    if (kind == MatvecKind::Bf16) {
        std::vector<uint8_t> bytes((size_t) rows * K * 2);
        for (size_t i = 0; i < (size_t) rows * K; ++i) { const uint16_t h = bf16_bits((float) ((int) (rng() % 2000) - 1000) / 700.0f); std::memcpy(&bytes[2 * i], &h, 2); }
        p.w = upload_raw(dev, bytes, Dtype::BF16, (uint64_t) rows * K);
        p.codes = bytes;
        return p;
    }
    std::vector<uint8_t> w((size_t) rows * K + (kind == MatvecKind::I8 ? (size_t) rows * 4 : 0));
    for (size_t i = 0; i < (size_t) rows * K; ++i) w[i] = (uint8_t) rng();
    if (kind == MatvecKind::I8) {
        for (int r = 0; r < rows; ++r) { const float s = 0.001f + 0.0001f * (float) (rng() % 100); std::memcpy(&w[(size_t) rows * K + 4 * (size_t) r], &s, 4); }
    } else {
        std::vector<uint8_t> sb((size_t) rows * 2);
        for (int r = 0; r < rows; ++r) { const uint16_t h = bf16_bits(0.002f + 0.0001f * (float) (r % 37)); std::memcpy(&sb[2 * (size_t) r], &h, 2); }
        p.scales = upload_raw(dev, sb, Dtype::BF16, (uint64_t) rows);
        p.scale_bytes = sb;
    }
    p.codes = w;
    p.w = upload_raw(dev, w, Dtype::U8, w.size());
    return p;
}

Outcome run_plane(Device& dev, const Plane& p, const Span& x, const Span& y, int tokens) {
    return dev.ops().matvec_tokens(dev, dev.queue(), MatvecTokensArgs{.kind = p.kind, .w = p.w, .scales = p.scales, .x = x, .y = y, .rows = p.rows, .K = p.K, .tokens = tokens});
}

struct Result {
    std::vector<float> y;
    uint64_t groups = 0;
};

Result run_with(VulkanDevice& dev, const KernelChoices& c, const Plane& p, const std::vector<float>& x, int tokens, size_t pad) {
    Result r;
    std::string said;
    CHECK_MSG(dev.select_kernels(c, &said).ok, "select_kernels: %s", said.c_str());
    std::vector<float> padded(pad, 9.0f);   // the activation starts `pad` elements into its buffer: the i8 and E4M3 forms read vec4s and need a multiple of 4
    padded.insert(padded.end(), x.begin(), x.end());
    Span sx = upload_floats(dev, padded), sy = guarded_floats(dev, (size_t) p.rows * tokens);
    sx.offset = pad;
    sx.count = x.size();
    const uint64_t g0 = dev.dispatch_workgroups();
    const Outcome o = run_plane(dev, p, sx, sy, tokens);
    CHECK_MSG(o.ok, "matvec_tokens rows=%d K=%d T=%d: %s", p.rows, p.K, tokens, o.why.c_str());
    r.groups = dev.dispatch_workgroups() - g0;
    bool tail = true;
    if (o.ok) r.y = read_guarded(dev, sy, tail);
    CHECK_MSG(tail, "matvec_tokens rows=%d K=%d T=%d: something wrote after the last result", p.rows, p.K, tokens);
    for (Span* z : {&sx, &sy}) dev.free(z->buf);
    return r;
}

/// The matrix rows a workgroup of the 16-tokens form takes: the int8 and the E4M3 one two (dense_two_rows.glsl).
int rows_a_group(const Plane& p) { return p.kind == MatvecKind::Bf16 ? 1 : 2; }

/// The grids of the plain form (rows x tokens workgroups) and the 16-tokens form (rows x ceil(tokens / 16)); `extra` workgroups of other dispatches are in both counts.
void check_grids(const char* name, int rows, int tokens, uint64_t plain, uint64_t dense, uint64_t extra, bool variant = true, int rows_a_group = 1) {
    const int blocks = variant ? (tokens + kTokens - 1) / kTokens : tokens;
    if (g_windowed) {
        CHECK_MSG(dense <= plain && (tokens == 1 || !variant || dense < plain), "%s windowed rows=%d T=%d: %llu workgroups of the 16-tokens form against %llu of the plain form", name, rows, tokens,
                  (unsigned long long) dense, (unsigned long long) plain);
        return;
    }
    CHECK_MSG(plain == extra + grid_of((uint64_t) rows * tokens), "%s rows=%d T=%d: the plain form made %llu workgroups, rows x tokens is %llu", name, rows, tokens, (unsigned long long) plain,
              (unsigned long long) (extra + grid_of((uint64_t) rows * tokens)));
    const uint64_t groups = (uint64_t) (variant ? (rows + rows_a_group - 1) / rows_a_group : rows) * blocks;
    CHECK_MSG(dense == extra + grid_of(groups), "%s rows=%d T=%d: the 16-tokens form made %llu workgroups, its rows a workgroup and ceil(T/16) give %llu", name, rows, tokens, (unsigned long long) dense,
              (unsigned long long) (extra + grid_of(groups)));
}

/// The plain form against the 16-tokens form on one plane and one token count: the bits, and the size of the grid.
void check_one(VulkanDevice& dev, const Plane& p, int tokens, const char* name, size_t pad = 0) {
    const std::vector<float> x = random_floats((size_t) p.K * tokens, -2.0f, 2.0f, 900u + (uint32_t) tokens);
    KernelChoices plain, dense;
    dense.dense_tokens = true;
    const Result a = run_with(dev, plain, p, x, tokens, pad), b = run_with(dev, dense, p, x, tokens, pad);
    const bool vec4_form = p.kind == MatvecKind::Bf16 || pad % 4 == 0;   // an activation not on a vec4 keeps the plain i8 and E4M3 forms: the same bits, the plain grid
    check_grids(name, p.rows, tokens, a.groups, vec4_form ? b.groups : a.groups, 0, vec4_form && tokens > 1, rows_a_group(p));
    CHECK_MSG(same_bits(a.y, b.y), "%s rows=%d K=%d T=%d: the 16-tokens form is not the plain form's bits", name, p.rows, p.K, tokens);
    if (tokens > 1 && !a.y.empty()) CHECK_MSG(!same_bits(std::vector<float>(a.y.begin(), a.y.begin() + p.rows), std::vector<float>(a.y.begin() + p.rows, a.y.begin() + 2 * p.rows)), "%s: two tokens gave one row", name);
}

const std::vector<int> kTokenCounts = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 128};

void mode_matvec(VulkanDevice& dev, MatvecKind kind, const char* name, const std::vector<std::pair<int, int>>& shapes, const std::vector<int>& counts = kTokenCounts) {
    for (const auto& s : shapes) {
        Plane p = make_plane(dev, kind, s.first, s.second, 31u + (uint32_t) s.first);
        for (const int t : counts) check_one(dev, p, t, name);
        for (const size_t pad : {(size_t) 1, (size_t) 4})   // an activation that starts mid-vec4, and one that starts on a vec4 but not on the buffer's start
            for (const int t : {2, 17}) check_one(dev, p, t, name, pad);
        std::printf("%s rows=%d K=%d: bits and workgroups checked for %zu token counts\n", name, s.first, s.second, counts.size());
        for (Span* z : {&p.w, &p.scales})
            if (z->buf.bytes) dev.free(z->buf);
    }
}

/// dense_tokens_min_rows: for fewer rows than the minimum (a decode step, a drafting window of 16) the plain form runs, with the plain grid; from it (a prompt chunk of 64) the 16-tokens form; the bits are
/// the plain form's either way.
void mode_minrows(VulkanDevice& dev) {
    constexpr int kMin = 64;
    const std::pair<MatvecKind, std::pair<int, int>> planes[] = {{MatvecKind::I8, {128, 2048}}, {MatvecKind::Fp8, {24, 4096}}, {MatvecKind::Bf16, {128, 2048}}};
    for (const auto& pl : planes) {
        Plane p = make_plane(dev, pl.first, pl.second.first, pl.second.second, 77u);
        for (const int t : {2, 16, 63, 64, 65, 128}) {
            const std::vector<float> x = random_floats((size_t) p.K * t, -2.0f, 2.0f, 900u + (uint32_t) t);
            KernelChoices plain, dense;
            dense.dense_tokens = true;
            dense.dense_tokens_min_rows = kMin;
            const Result a = run_with(dev, plain, p, x, t, 0), b = run_with(dev, dense, p, x, t, 0);
            check_grids("min rows", p.rows, t, a.groups, b.groups, 0, t >= kMin, rows_a_group(p));
            CHECK_MSG(same_bits(a.y, b.y), "min rows %d, rows=%d K=%d T=%d: the result is not the plain form's bits", kMin, p.rows, p.K, t);
        }
        std::printf("min rows %d: the plain grid below it, the 16-tokens grid from it, the plain form's bits for T = 2, 16, 63, 64, 65, 128 (kind %d)\n", kMin, (int) pl.first);
        for (Span* z : {&p.w, &p.scales})
            if (z->buf.bytes) dev.free(z->buf);
    }
}

/// The head: y[t][r] over `ncols` columns (the window's tokens); the int32 sums are exact, and the two roundings after them are the shader's.
void mode_head(VulkanDevice& dev, const std::vector<std::pair<int, int>>& shapes, const std::vector<int>& counts = kTokenCounts) {
    for (const auto& s : shapes) {
        const int rows = s.first, K = s.second;
        Plane p = make_plane(dev, MatvecKind::I8, rows, K, 77u + (uint32_t) rows);   // codes [rows][K] then f32 scales, as the head's plane is
        for (const int tokens : counts) {
            const std::vector<float> x = random_floats((size_t) K * tokens, -2.0f, 2.0f, 500u + (uint32_t) tokens);
            Result r[2];
            for (int v = 0; v < 2; ++v) {
                KernelChoices c;
                c.dense_tokens = v == 1;
                std::string said;
                CHECK(dev.select_kernels(c, &said).ok);
                Span sx = upload_floats(dev, x), sy = guarded_floats(dev, (size_t) rows * tokens);
                const uint64_t g0 = dev.dispatch_workgroups();
                const Outcome o = dev.ops().head_i8_w8a8(dev, dev.queue(), p.w, sx, sy, rows, K, tokens);
                CHECK_MSG(o.ok, "head_i8_w8a8 rows=%d K=%d T=%d: %s", rows, K, tokens, o.why.c_str());
                r[v].groups = dev.dispatch_workgroups() - g0;
                bool tail = true;
                if (o.ok) r[v].y = read_guarded(dev, sy, tail);
                CHECK_MSG(tail, "head_i8_w8a8 rows=%d K=%d T=%d (%s): something wrote after the last result", rows, K, tokens, v ? "16 columns" : "plain");
                for (Span* z : {&sx, &sy}) dev.free(z->buf);
            }
            check_grids("head", rows, tokens, r[0].groups, r[1].groups, (uint64_t) tokens);   // the quantizing dispatch (a workgroup a column) is in both
            CHECK_MSG(same_bits(r[0].y, r[1].y), "head rows=%d K=%d T=%d: the 16-columns form is not the plain form's bits", rows, K, tokens);
        }
        std::printf("head rows=%d K=%d: bits and workgroups checked\n", rows, K);
        dev.free(p.w.buf);
    }
}

/// A matrix above one binding (row windows): each window's dispatch is the variant's, and the bits are the plain form's.
void mode_windows(VulkanDevice& dev) {
    const uint64_t range = dev.desc().caps.max_storage_range_bytes;
    g_windowed = true;
    dev.limit_storage_range(300000);   // the weights of 1200 to 2000 rows are above it, the window's activations and results are not
    const std::vector<int> counts = {1, 2, 3, 16, 17, 33};
    const uint64_t s0 = dev.split_dispatches();
    mode_matvec(dev, MatvecKind::I8, "i8 windows", {{1500, 512}}, counts);
    mode_matvec(dev, MatvecKind::Fp8, "fp8 windows", {{1200, 512}}, counts);
    mode_matvec(dev, MatvecKind::Bf16, "bf16 windows", {{800, 512}}, counts);
    mode_head(dev, {{2000, 256}}, counts);
    CHECK_MSG(dev.split_dispatches() > s0, "no window split was made: the limit did not take");
    dev.limit_storage_range(range);
    g_windowed = false;
}

/// The limits: the form needs 64 invocations and a few KiB of shared memory, so it fits the specification's minimum; a device that refuses says so by name and the plain form runs.
void mode_limits(VulkanDevice& dev) {
    KernelChoices c;
    c.dense_tokens = true;
    std::string said;
    CHECK(dev.select_kernels(c, &said).ok);
    CHECK_MSG(said.find("dense tokens 16 a workgroup") != std::string::npos, "the report does not say it runs: %s", said.c_str());
    dev.limit_shared_memory(2048);   // less than the 16 trees of 64 floats
    said.clear();
    CHECK(dev.select_kernels(c, &said).ok);
    CHECK_MSG(said.find("dense_tokens does not fit") != std::string::npos, "a device without the shared memory is not told: %s", said.c_str());
    CHECK_MSG(dev.kernel_plan().dense_tok_i8 == ShaderId::Count, "the plain form must run where the variant does not fit");
    dev.limit_shared_memory(0);
    dev.limit_workgroup_invocations(32);
    said.clear();
    CHECK(dev.select_kernels(c, &said).ok);
    CHECK_MSG(said.find("dense_tokens does not fit") != std::string::npos, "a device with 32 invocations is not told: %s", said.c_str());
    dev.limit_workgroup_invocations(0);
    CHECK(dev.select_kernels(KernelChoices{}).ok);
    CHECK(dev.kernel_plan().dense_tok_i8 == ShaderId::Count && dev.kernel_plan().dense_tok_head == ShaderId::Count);
}

// ------------------------------------------------------------------------------------------------------------------ bench: what a call costs, plain against the 16-tokens form
// `vulkan_dense_tokens_test bench [--smoke] [--only i8|fp8|bf16] [--ws-mb N] [--iters N]`: for each matrix and each token count the GPU time of one call (the timestamp queries of the device, the median of
// `iters` calls after a warm-up) with the plain form and with the 16-tokens form (and for bf16 the four-rows-a-workgroup form too), the workgroups of the dispatch, and R = dense / plain. The weights
// are `copies` copies of the matrix in one buffer, so that the calls cycle through a working set above the L2 and the weights come from memory as they do in a step; the activation is one block of n x K
// floats. Every pair is also compared bit for bit. On a software device the times mean nothing; the bits and the lines are the same. Output, one line a measurement:
//   BENCH op=<i8|fp8|bf16> rows=<R> K=<K> n=<tokens> variant=<plain|dense|rows4> us=<median> min_us=<min> workgroups=<of one call> copies=<C>
//   RATIO op=<..> rows=<R> K=<K> n=<tokens> R=<dense us / plain us> workgroups_plain=<..> workgroups_dense=<..>
struct BenchOptions {
    bool smoke = false;
    std::string only;
    uint64_t ws_bytes = 640ull << 20;   // above any L2
    int iters = 100, warm = 10;
};

/// The matrix `copies` times in one buffer, a copy every `stride` bytes (a multiple of 256, so that each copy's binding offset is aligned): at(c) is the plane of copy c.
struct Cycle {
    Plane p;
    int copies = 1;
    uint64_t w_stride = 0, s_stride = 0;   // elements of w's dtype, and of the scales' dtype, between two copies
    Plane at(int c) const {
        Plane q = p;
        q.w.offset += (uint64_t) c * w_stride;
        q.scales.offset += (uint64_t) c * s_stride;
        return q;
    }
};

Span repeated(Device& dev, const std::vector<uint8_t>& one, int copies, uint64_t stride, Dtype t, uint64_t count) {
    std::vector<uint8_t> big((size_t) (stride * (uint64_t) copies), 0);
    for (int c = 0; c < copies; ++c) std::memcpy(big.data() + (size_t) (stride * (uint64_t) c), one.data(), one.size());
    return upload_raw(dev, big, t, count);
}

Cycle make_cycle(Device& dev, MatvecKind kind, int rows, int K, const BenchOptions& o) {
    Cycle cy;
    cy.p = make_plane(dev, kind, rows, K, 31u + (uint32_t) rows);
    const uint64_t bytes = cy.p.codes.size();
    cy.copies = (int) std::max<uint64_t>(2, std::min<uint64_t>(4096, o.ws_bytes / std::max<uint64_t>(bytes, 1)));
    const uint64_t stride = (bytes + 255) / 256 * 256;
    const uint64_t wcount = cy.p.w.count;
    const Dtype wt = cy.p.w.dtype;
    dev.free(cy.p.w.buf);
    cy.p.w = repeated(dev, cy.p.codes, cy.copies, stride, wt, wcount);
    cy.w_stride = wt == Dtype::BF16 ? stride / 2 : stride;
    if (kind == MatvecKind::Fp8) {
        const uint64_t sstride = ((uint64_t) rows * 2 + 255) / 256 * 256;
        dev.free(cy.p.scales.buf);
        cy.p.scales = repeated(dev, cy.p.scale_bytes, cy.copies, sstride, Dtype::BF16, (uint64_t) rows);
        cy.s_stride = sstride / 2;
    }
    return cy;
}

struct Timing {
    double median_us = 0, min_us = 0;
    uint64_t groups = 0;
    bool ok = false;
};

/// The GPU time of `warm + iters` calls of the op cycling through the copies; the samples of the dispatches whose label starts with `label`, the first `warm` dropped.
Timing time_calls(VulkanDevice& dev, const Cycle& cy, const Span& x, const Span& y, int tokens, const char* label, const BenchOptions& o) {
    Timing t;
    const int total = o.warm + o.iters;
    if (!dev.profile_begin((uint32_t) std::min(4000, total * 2 + 32)).ok) return t;
    const uint64_t g0 = dev.dispatch_workgroups();
    Outcome r;
    for (int i = 0; i < total && r.ok; ++i) r = run_plane(dev, cy.at(i % cy.copies), x, y, tokens);
    t.groups = (dev.dispatch_workgroups() - g0) / (uint64_t) total;
    VulkanDevice::ProfReport rep;
    const Outcome e = dev.profile_end(rep);
    CHECK_MSG(r.ok && e.ok, "bench %s: %s %s", label, r.why.c_str(), e.why.c_str());
    std::vector<double> us;
    int seen = 0;
    for (const auto& s : rep.samples)
        if (s.label.compare(0, std::strlen(label), label) == 0 && ++seen > o.warm) us.push_back((double) s.gpu_ns / 1000.0);
    CHECK_MSG(!us.empty(), "bench: no sample labelled %s (%zu samples)", label, rep.samples.size());
    if (us.empty()) return t;
    std::sort(us.begin(), us.end());
    t.median_us = us[us.size() / 2];
    t.min_us = us.front();
    t.ok = true;
    return t;
}

struct BenchVariant {
    const char* name;
    KernelChoices choices;
    const char* label;   // the shader the call runs, as the profile names it
};

std::vector<BenchVariant> bench_variants(MatvecKind kind) {
    KernelChoices plain, dense, rows4;
    dense.dense_tokens = true;
    rows4.dense_rows = true;
    const char* pl = kind == MatvecKind::I8 ? "matvec_i8_rows" : kind == MatvecKind::Fp8 ? "matvec_fp8_rows" : "matvec_bf16";
    const char* dl = kind == MatvecKind::I8 ? "dense_tok_i8" : kind == MatvecKind::Fp8 ? "dense_tok_fp8" : "dense_tok_bf16";
    std::vector<BenchVariant> v = {{"plain", plain, pl}, {"dense", dense, dl}};
    if (kind == MatvecKind::Bf16) v.push_back({"rows4", rows4, "bench_bf16_rows4"});   // the form the option set --dense-rows4 gives a window of 2 or more rows
    return v;
}

void bench_one(VulkanDevice& dev, const Cycle& cy, const char* op, int n, const BenchOptions& o) {
    const Plane& p = cy.p;
    const std::vector<float> xs = random_floats((size_t) p.K * n, -2.0f, 2.0f, 900u + (uint32_t) n);
    Span x = upload_floats(dev, xs), y = scratch_floats(dev, (size_t) p.rows * n);
    KernelChoices plain, dense;
    dense.dense_tokens = true;
    CHECK_MSG(same_bits(run_with(dev, plain, p, xs, n, 0).y, run_with(dev, dense, p, xs, n, 0).y), "bench %s rows=%d K=%d n=%d: the 16-tokens form is not the plain form's bits", op, p.rows, p.K, n);
    Timing plain_t, dense_t;
    for (const BenchVariant& v : bench_variants(p.kind)) {
        CHECK(dev.select_kernels(v.choices).ok);
        const Timing t = time_calls(dev, cy, x, y, n, v.label, o);
        if (!t.ok) continue;
        std::printf("BENCH op=%s rows=%d K=%d n=%d variant=%s us=%.2f min_us=%.2f workgroups=%llu copies=%d\n", op, p.rows, p.K, n, v.name, t.median_us, t.min_us, (unsigned long long) t.groups,
                    cy.copies);
        if (std::strcmp(v.name, "plain") == 0) plain_t = t;
        if (std::strcmp(v.name, "dense") == 0) dense_t = t;
    }
    if (plain_t.ok && dense_t.ok)
        std::printf("RATIO op=%s rows=%d K=%d n=%d R=%.3f workgroups_plain=%llu workgroups_dense=%llu\n", op, p.rows, p.K, n, dense_t.median_us / plain_t.median_us, (unsigned long long) plain_t.groups,
                    (unsigned long long) dense_t.groups);
    for (Span* z : {&x, &y}) dev.free(z->buf);
}

void bench_kind(VulkanDevice& dev, const BenchOptions& o, MatvecKind kind, const char* op, const std::vector<std::pair<int, int>>& shapes, const std::vector<int>& counts) {
    if (!o.only.empty() && o.only != op) return;
    for (const auto& s : shapes) {
        Cycle cy = make_cycle(dev, kind, s.first, s.second, o);
        for (const int n : counts) bench_one(dev, cy, op, n, o);
        for (Span* z : {&cy.p.w, &cy.p.scales})
            if (z->buf.bytes) dev.free(z->buf);
    }
}

int mode_bench(VulkanDevice& dev, int argc, char** argv) {
    BenchOptions o;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") o.smoke = true;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--ws-mb" && i + 1 < argc) o.ws_bytes = (uint64_t) std::atoll(argv[++i]) << 20;
        else if (a == "--iters" && i + 1 < argc) o.iters = std::atoi(argv[++i]);
        else { std::printf("bench: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (o.smoke) { o.ws_bytes = 4ull << 20; o.iters = 3; o.warm = 1; }
    // rows and K are varied one at a time: rows 128 to 8192 at K = 2048, K = 512 to 8192 at 2048 rows (the matrices of the GB10 measurement)
    const std::vector<int> counts = o.smoke ? std::vector<int>{2, 16, 17} : std::vector<int>{2, 4, 8, 15, 16, 17, 32, 64, 128};
    if (o.smoke) {
        bench_kind(dev, o, MatvecKind::I8, "i8", {{64, 256}, {37, 100}}, counts);
        bench_kind(dev, o, MatvecKind::Fp8, "fp8", {{24, 256}}, counts);
        bench_kind(dev, o, MatvecKind::Bf16, "bf16", {{32, 256}}, counts);
    } else {
        bench_kind(dev, o, MatvecKind::I8, "i8", {{128, 2048}, {512, 2048}, {2048, 2048}, {8192, 2048}, {2048, 512}, {2048, 8192}}, counts);
        bench_kind(dev, o, MatvecKind::Fp8, "fp8", {{256, 8192}, {8192, 256}, {2048, 2048}}, counts);
        bench_kind(dev, o, MatvecKind::Bf16, "bf16", {{256, 2048}, {2048, 2048}, {2048, 10240}}, counts);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s (a CI stand-in when it is lavapipe: correctness, not performance)\n", dev.desc().name.c_str());
    if (mode == "i8") mode_matvec(dev, MatvecKind::I8, "i8", {{128, 2048}, {512, 2048}, {2048, 512}, {2048, 4096}, {4096, 2048}, {8192, 2048}, {1, 64}, {37, 100}});
    else if (mode == "fp8") mode_matvec(dev, MatvecKind::Fp8, "fp8", {{256, 8192}, {8192, 256}, {24, 4096}, {37, 100}});
    else if (mode == "bf16") mode_matvec(dev, MatvecKind::Bf16, "bf16", {{256, 2048}, {1, 2048}, {128, 2048}, {512, 2048}, {6144, 2048}, {2048, 6144}, {2048, 10240}, {37, 100}});   // the router, the gates, the drafter's matrices
    else if (mode == "head") mode_head(dev, {{2048, 2048}, {1000, 512}, {37, 100}});
    else if (mode == "minrows") mode_minrows(dev);
    else if (mode == "windows") mode_windows(dev);
    else if (mode == "limits") mode_limits(dev);
    else if (mode == "bench") { if (const int rc = mode_bench(dev, argc, argv)) return rc; }
    else { std::printf("usage: vulkan_dense_tokens_test i8 | fp8 | bf16 | head | windows | limits | minrows | bench [--smoke] [--only i8|fp8|bf16] [--ws-mb N] [--iters N]\n"); return 2; }
    return finish("vulkan_dense_tokens_test");
}
