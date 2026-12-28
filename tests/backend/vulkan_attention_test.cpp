// tests/backend/vulkan_attention_test.cpp - the f16 KV cache write and the causal grouped-query attention over it, against a host
// reference in double (K and V rounded to half, as the cache holds them).
//
// kv_write: rows land at their positions (a scatter too), the cache's halves bit-identical to the host's rounding. attention:
// 1 to 16 query rows at the end of a context of L positions, head_dim 64, 128 and 256, GQA with n_kv heads shared by n_head/n_kv
// query heads, at context lengths below, at and above one 16-key tile of the shader and far above it. Online softmax in f32.
#include "vulkan_test.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kAttnAbsTol = 5e-6;   // outputs are weighted means of values within +-1
static constexpr int kMaxCtx = 1100;
static constexpr int kContexts[] = {1, 15, 16, 17, 100, 1000};
static constexpr int kRowCounts[] = {1, 4, 16};
struct Config { int n_head, n_kv, head_dim; };
static constexpr Config kConfigs[] = {{8, 2, 64}, {4, 4, 128}, {8, 1, 256}, {6, 2, 64}};

static void scatter_test(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().kv_write != nullptr, "kv_write")) return;
    const int row_elems = 128;
    std::vector<float> in = random_floats((size_t) 3 * row_elems, -2.0f, 2.0f, 5);
    bool ok = true;
    Span s_in = upload_floats(dev, in, &ok);
    const std::vector<int32_t> pos = {9, 2, 5};
    Span s_pos = upload_ints(dev, pos, &ok);
    Buffer cb;
    CHECK(dev.alloc((size_t) 16 * row_elems * 2, false, cb).ok);
    Span cache;
    cache.buf = cb;
    cache.count = (size_t) 16 * row_elems;
    cache.dtype = Dtype::F16;
    std::vector<uint16_t> zeros((size_t) 16 * row_elems, 0);
    CHECK(dev.upload(cb, 0, zeros.data(), zeros.size() * 2, dev.queue()).ok);
    const Outcome o = dev.ops().kv_write(dev, dev.queue(), s_in, cache, s_pos, 3, row_elems);
    CHECK_MSG(o.ok, "kv_write: %s", o.why.c_str());
    std::vector<uint16_t> got(zeros.size());
    CHECK(dev.sync().ok);
    CHECK(dev.download(cb, 0, got.data(), got.size() * 2, dev.queue()).ok);
    size_t bad = 0, stray = 0;
    for (int p = 0; p < 16; ++p)
        for (int i = 0; i < row_elems; ++i) {
            int r = -1;
            for (int k = 0; k < 3; ++k) if (pos[k] == p) r = k;
            const uint16_t want = r >= 0 ? to_half(in[(size_t) r * row_elems + i]) : 0;
            if (got[(size_t) p * row_elems + i] != want) (r >= 0 ? bad : stray)++;
        }
    CHECK_MSG(bad == 0 && stray == 0, "kv_write: %zu halves wrong, %zu rows touched that should not be", bad, stray);
    std::printf("kv_write: rows at positions 9, 2, 5 of a 16-position cache: %zu wrong, %zu stray\n", bad, stray);
    // an odd row length is refused (the cache is written in pairs)
    const Outcome odd = dev.ops().kv_write(dev, dev.queue(), s_in, cache, s_pos, 3, row_elems - 1);
    CHECK(!odd.ok && has(odd.why, "even"));
    dev.free(s_in.buf);
    dev.free(s_pos.buf);
    dev.free(cb);
}

// the host's K and V of one configuration (rounded to half, as the cache holds them) and the two device caches filled from them
struct Caches {
    int row_elems, q_elems, group;
    std::vector<float> k, v;
    Buffer kb, vb;
    Span kc, vc;
};

static Caches fill_caches(VulkanDevice& dev, const Config& cfg) {
    const int row_elems = cfg.n_kv * cfg.head_dim, q_elems = cfg.n_head * cfg.head_dim, group = cfg.n_head / cfg.n_kv;
    std::vector<float> k = random_floats((size_t) kMaxCtx * row_elems, -1.0f, 1.0f, 100 + cfg.head_dim);
    std::vector<float> v = random_floats((size_t) kMaxCtx * row_elems, -1.0f, 1.0f, 200 + cfg.head_dim);
    for (float& f : k) f = from_half(to_half(f));
    for (float& f : v) f = from_half(to_half(f));
    // fill both caches through kv_write, 16 rows at a time, from the f32 values (already half-exact)
    Buffer kb, vb;
    CHECK(dev.alloc((size_t) kMaxCtx * row_elems * 2, false, kb).ok);
    CHECK(dev.alloc((size_t) kMaxCtx * row_elems * 2, false, vb).ok);
    Span kc, vc;
    kc.buf = kb; vc.buf = vb;
    kc.count = vc.count = (size_t) kMaxCtx * row_elems;
    kc.dtype = vc.dtype = Dtype::F16;
    for (int p0 = 0; p0 < kMaxCtx; p0 += 16) {
        const int n = std::min(16, kMaxCtx - p0);
        std::vector<int32_t> pos(n);
        for (int i = 0; i < n; ++i) pos[i] = p0 + i;
        bool ok = true;
        Span sp = upload_ints(dev, pos, &ok);
        for (int which = 0; which < 2; ++which) {
            const std::vector<float>& src = which == 0 ? k : v;
            std::vector<float> chunk(src.begin() + (size_t) p0 * row_elems, src.begin() + (size_t) (p0 + n) * row_elems);
            Span sin = upload_floats(dev, chunk, &ok);
            CHECK(dev.ops().kv_write(dev, dev.queue(), sin, which == 0 ? kc : vc, sp, n, row_elems).ok);
            CHECK(dev.sync().ok);
            dev.free(sin.buf);
        }
        dev.free(sp.buf);
    }
    return {row_elems, q_elems, group, k, v, kb, vb, kc, vc};
}

// the host's attention in double over the half-rounded K and V: the largest absolute difference from `got`, and the outputs that are not finite
struct Diff {
    double worst = 0;   ///< the largest difference between two finite outputs
    size_t nonfinite = 0;   ///< the outputs that are not finite: a NaN is not a difference of zero
};

/// One output against its reference: the largest difference so far, and the outputs that are not finite. A NaN is counted, never folded into the maximum: the maximum of
/// std::max(worst, NaN) is the finite worst, so the old form could not see a NaN at all.
static void diff_add(Diff& d, float got, double want) {
    if (!std::isfinite(got)) {
        ++d.nonfinite;
        return;
    }
    d.worst = std::max(d.worst, std::fabs((double) got - want));
}

static Diff worst_against_host(const Config& cfg, const Caches& c, const std::vector<float>& q, const std::vector<int32_t>& pos, int rows, float scale,
                               const std::vector<float>& got) {
    const int row_elems = c.row_elems, q_elems = c.q_elems, group = c.group;
    const std::vector<float>& k = c.k;
    const std::vector<float>& v = c.v;
    Diff diff;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < cfg.n_head; ++h) {
            const int kvh = h / group, last = pos[r];
            std::vector<double> p(last + 1);
            double mx = -1e300;
            for (int j = 0; j <= last; ++j) {
                double s = 0;
                for (int d = 0; d < cfg.head_dim; ++d) s += (double) q[(size_t) r * q_elems + h * cfg.head_dim + d] * k[(size_t) j * row_elems + kvh * cfg.head_dim + d];
                p[j] = s * scale;
                mx = std::max(mx, p[j]);
            }
            double sum = 0;
            for (int j = 0; j <= last; ++j) { p[j] = std::exp(p[j] - mx); sum += p[j]; }
            for (int d = 0; d < cfg.head_dim; ++d) {
                double acc = 0;
                for (int j = 0; j <= last; ++j) acc += p[j] * v[(size_t) j * row_elems + kvh * cfg.head_dim + d];
                diff_add(diff, got[(size_t) r * q_elems + h * cfg.head_dim + d], acc / sum);
            }
        }
    return diff;
}

/// The comparison sees a NaN: the form it replaces (the maximum of the differences) kept the finite maximum and passed a vector with a NaN in it.
static void check_comparison_sees_nan() {
    Diff d;
    diff_add(d, 0.5f, 0.5);
    diff_add(d, std::nanf(""), 0.5);
    diff_add(d, 0.5f, 0.5);
    double old = 0;   // the old form: std::max(worst, std::fabs(got - want))
    old = std::max(old, std::fabs((double) std::nanf("") - 0.5));
    CHECK_MSG(d.nonfinite == 1 && d.worst == 0.0, "the comparison: %zu non-finite outputs, the largest finite difference %g", d.nonfinite, d.worst);
    CHECK_MSG(old == 0.0, "the form the comparison replaces: its maximum on a vector with a NaN is %g, so it passed", old);
}

// one context length and row count of one configuration against the host
static void attention_case(VulkanDevice& dev, const Config& cfg, const Caches& c, int L, int rows) {
    const int q_elems = c.q_elems;
    std::vector<float> q = random_floats((size_t) rows * q_elems, -1.0f, 1.0f, 300 + L + rows);
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = L - rows + r;
    bool ok = true, ok2 = true, ok3 = true;
    Span sq = upload_floats(dev, q, &ok), sp = upload_ints(dev, pos, &ok2), so = upload_floats(dev, std::vector<float>((size_t) rows * q_elems, 0.0f), &ok3);
    CHECK(ok && ok2 && ok3);
    const float scale = 1.0f / std::sqrt((float) cfg.head_dim);
    const Outcome o = dev.ops().attention(dev, dev.queue(), {.q = sq, .k_cache = c.kc, .v_cache = c.vc, .positions = sp, .out = so, .rows = rows, .n_head = cfg.n_head, .n_kv = cfg.n_kv, .head_dim = cfg.head_dim, .scale = scale});
    char label[112];
    std::snprintf(label, sizeof label, "attention heads %d/%d head_dim %d context %d rows %d", cfg.n_head, cfg.n_kv, cfg.head_dim, L, rows);
    CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
    if (!o.ok) return;
    const std::vector<float> got = download_floats(dev, so);
    const Diff diff = worst_against_host(cfg, c, q, pos, rows, scale, got);
    CHECK_MSG(diff.nonfinite == 0, "%s: %zu outputs are not finite (a NaN or an infinity)", label, diff.nonfinite);
    CHECK_MSG(diff.worst <= kAttnAbsTol, "%s: max abs %.3g > %.3g", label, diff.worst, kAttnAbsTol);
    std::printf("%s: max abs %.3g\n", label, diff.worst);
    for (Span* s : {&sq, &sp, &so}) dev.free(s->buf);
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    check_comparison_sees_nan();
    scatter_test(dev);
    if (!op_present(dev, dev.ops().attention != nullptr, "attention") || !op_present(dev, dev.ops().kv_write != nullptr, "kv_write"))
        return finish("vulkan_attention_test");
    for (const Config& cfg : kConfigs) {
        Caches c = fill_caches(dev, cfg);
        for (int L : kContexts)
            for (int rows : kRowCounts) {
                if (rows > L) continue;
                attention_case(dev, cfg, c, L, rows);
            }
        dev.free(c.kb);
        dev.free(c.vb);
    }
    return finish("vulkan_attention_test");
}
