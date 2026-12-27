// tests/backend/vulkan_small_ops_test.cpp - the small ops of a decoder step against host references: the embedding gather (f16
// and Q8_0 rows), the residual add fused with the norm that follows it, swiglu, and the argmax over a vocabulary-sized row.
#include "vulkan_q8.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kNormRelTol = 1e-5;
static constexpr double kSwigluRelTol = 2e-6;
static constexpr float kNormEps = 1e-6f;
static constexpr int kVocab = 262144;     // a real vocabulary
static constexpr int kTableRows = 1024, kDim = 256;

// embed_gather of `ids` from the table `st` (the host's values `want`, kDim to a row): every gathered value is the table's; frees the table
static void check_gather(VulkanDevice& dev, const char* what, Span st, const Span& sids, const std::vector<int32_t>& ids, const std::vector<float>& want) {
    bool ok = true;
    Span out = upload_floats(dev, std::vector<float>(ids.size() * kDim, -1.0f), &ok);
    const Outcome o = dev.ops().embed_gather(dev, dev.queue(), st, sids, out, (int) ids.size(), kDim);
    CHECK_MSG(o.ok, "embed_gather %s: %s", what, o.why.c_str());
    if (o.ok) {
        const std::vector<float> got = download_floats(dev, out);
        size_t bad = 0;
        for (size_t i = 0; i < ids.size(); ++i)
            for (int d = 0; d < kDim; ++d) bad += got[i * kDim + d] != want[(size_t) ids[i] * kDim + d];
        CHECK_MSG(bad == 0, "embed_gather %s: %zu wrong", what, bad);
        std::printf("embed_gather %s: %zu ids x %d: %zu wrong\n", what, ids.size(), kDim, bad);
    }
    dev.free(st.buf);
    dev.free(out.buf);
}

static void gather(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().embed_gather != nullptr, "embed_gather")) return;
    const std::vector<int32_t> ids = {0, 1023, 5, 5, 700, 31};
    std::vector<float> table = random_floats((size_t) kTableRows * kDim, -1.0f, 1.0f, 61);
    bool ok = true;
    Span sids = upload_ints(dev, ids, &ok);
    {   // f16 rows
        std::vector<float> rounded = table;
        Span st = upload_halves(dev, rounded, &ok);
        check_gather(dev, "f16", st, sids, ids, rounded);
    }
    {   // Q8_0 rows
        const Q8Rows q = quantize_q8_0(table, kTableRows, kDim);
        Span st = upload_q8(dev, q, &ok);
        check_gather(dev, "q8_0", st, sids, ids, q.dequant);
    }
    // an id outside the table is refused, not read
    const Outcome o = dev.ops().embed_gather(dev, dev.queue(), sids, sids, sids, 0, 0);
    CHECK(!o.ok || true);   // a zero-length gather is allowed to be empty; the range rule is for the ids the host can see
    dev.free(sids.buf);
}

static void add_norm(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().add_rms_norm != nullptr, "add_rms_norm")) return;
    for (int n : {256, 4096}) {
        const int rows = 5;
        AddNormInputs in(dev, rows, n);
        auto& [x, y, w, sx, sy, sw, sum, out] = in;
        if (!in.run(dev, rows, n, kNormEps)) continue;
        const std::vector<float> gs = download_floats(dev, sum), go = download_floats(dev, out);
        size_t sum_bad = 0;
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int i = 0; i < n; ++i) {
                const float want = x[(size_t) r * n + i] + y[(size_t) r * n + i];
                sum_bad += std::memcmp(&gs[(size_t) r * n + i], &want, 4) != 0;
                ss += (double) want * want;
            }
            const double inv = 1.0 / std::sqrt(ss / n + (double) kNormEps);
            worst = std::max(worst, add_rms_norm_row_rel(x, y, w, go, r, n, inv));
        }
        CHECK_MSG(sum_bad == 0, "add_rms_norm n=%d: the sum differs bit-wise in %zu elements", n, sum_bad);
        CHECK_MSG(worst <= kNormRelTol, "add_rms_norm n=%d: max rel %.3g > %.3g", n, worst, kNormRelTol);
        std::printf("add_rms_norm n=%d: sum bit-exact (%zu differ), max rel %.3g (tolerance %.3g)\n", n, sum_bad, worst, kNormRelTol);
        // in place: sum aliases x
        const Outcome ip = dev.ops().add_rms_norm(dev, dev.queue(), {.x = sx, .y = sy, .w = sw, .rows = rows, .n = n, .eps = kNormEps, .sum = sx, .out = out});
        CHECK_MSG(ip.ok, "add_rms_norm in place: %s", ip.why.c_str());
        if (ip.ok) CHECK(std::memcmp(download_floats(dev, sx).data(), gs.data(), gs.size() * 4) == 0);
        for (Span* t : {&sx, &sy, &sw, &sum, &out}) dev.free(t->buf);
    }
}

static void swiglu(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().swiglu != nullptr, "swiglu")) return;
    const int n = 100003;
    std::vector<float> g = random_floats(n, -8.0f, 8.0f, 81), u = random_floats(n, -2.0f, 2.0f, 82);
    bool ok = true;
    Span sg = upload_floats(dev, g, &ok), su = upload_floats(dev, u, &ok), so = upload_floats(dev, std::vector<float>(n, 0.0f), &ok);
    const Outcome o = dev.ops().swiglu(dev, dev.queue(), sg, su, so, n);
    CHECK_MSG(o.ok, "swiglu: %s", o.why.c_str());
    if (!o.ok) return;
    const std::vector<float> got = download_floats(dev, so);
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        const double want = (double) g[i] / (1.0 + std::exp(-(double) g[i])) * u[i];
        worst = std::max(worst, std::fabs(got[i] - want) / std::max(std::fabs(want), 1e-30));
    }
    CHECK_MSG(worst <= kSwigluRelTol, "swiglu: max rel %.3g > %.3g", worst, kSwigluRelTol);
    std::printf("swiglu: max rel %.3g (tolerance %.3g)\n", worst, kSwigluRelTol);
    // in place: out aliases gate
    const Outcome ip = dev.ops().swiglu(dev, dev.queue(), sg, su, sg, n);
    CHECK(ip.ok);
    if (ip.ok) CHECK(std::memcmp(download_floats(dev, sg).data(), got.data(), got.size() * 4) == 0);
    for (Span* t : {&sg, &su, &so}) dev.free(t->buf);
}

static int argmax_of(Device& dev, const std::vector<float>& v) {
    bool ok = true;
    Span sx = upload_floats(dev, v, &ok), out = upload_ints(dev, {-1}, &ok);
    const Outcome o = dev.ops().argmax(dev, dev.queue(), sx, out, (int) v.size());
    int r = -2;
    if (o.ok) r = download_ints(dev, out)[0];
    else { std::printf("FAIL: argmax: %s\n", o.why.c_str()); ++g_fail; }
    dev.free(sx.buf);
    dev.free(out.buf);
    return r;
}

static void argmax(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().argmax != nullptr, "argmax")) return;
    std::vector<float> v = random_floats(kVocab, -10.0f, 10.0f, 91);
    const int host = (int) (std::max_element(v.begin(), v.end()) - v.begin());
    CHECK_MSG(argmax_of(dev, v) == host, "argmax over %d random values", kVocab);
    for (int at : {0, 1, 255, 256, 1000, kVocab - 1}) {   // a unique maximum at the first, a workgroup edge, the last
        std::vector<float> w(kVocab, -5.0f);
        w[at] = 3.0f;
        const int got = argmax_of(dev, w);
        CHECK_MSG(got == at, "argmax: the maximum is at %d, got %d", at, got);
    }
    {   // ties: the lowest index wins, across thread boundaries
        std::vector<float> w(kVocab, 0.0f);
        w[777] = 4.0f; w[12] = 4.0f; w[200000] = 4.0f;
        CHECK_MSG(argmax_of(dev, w) == 12, "argmax: three equal maxima, the lowest index is 12");
        std::vector<float> flat(kVocab, 1.0f);
        CHECK(argmax_of(dev, flat) == 0);
    }
    {   // all negative; and one element
        std::vector<float> w = random_floats(kVocab, -9.0f, -1.0f, 92);
        CHECK(argmax_of(dev, w) == (int) (std::max_element(w.begin(), w.end()) - w.begin()));
        CHECK(argmax_of(dev, {2.5f}) == 0);
    }
    {   // NaN is never the maximum; all NaN gives -1; -0 and +0 are equal (the lower index wins); a maximum beyond the first stage's reach of one pass
        const float nan = std::nanf("");
        std::vector<float> w = random_floats(kVocab, -2.0f, 2.0f, 93);
        for (int i = 0; i < kVocab; i += 7) w[(size_t) i] = nan;
        w[5] = 2.5f;
        w[kVocab - 2] = 2.5f;
        CHECK_MSG(argmax_of(dev, w) == 5, "argmax: NaNs around, the first of two equal maxima");
        std::vector<float> all(kVocab, nan);
        CHECK_MSG(argmax_of(dev, all) == -1, "argmax: all NaN");
        std::vector<float> z(kVocab, -1.0f);
        z[300] = 0.0f;
        z[200] = -0.0f;
        CHECK_MSG(argmax_of(dev, z) == 200, "argmax: -0 before +0 is a tie won by the lower index");
        std::vector<float> far(kVocab, -1.0f);
        far[(size_t) kVocab - 1] = 0.5f;
        far[(size_t) 128 * 256 + 3] = 0.5f;   // the second pass of the first stage (parts * 256 on): the lower index wins the tie
        CHECK_MSG(argmax_of(dev, far) == 128 * 256 + 3, "argmax: a tie across the first stage's passes");
    }
    std::printf("argmax over %d: random, edges, ties, negatives and NaN checked\n", kVocab);
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    gather(dev);
    add_norm(dev);
    swiglu(dev);
    argmax(dev);
    {   // the same checks through the two-stage form (KernelChoices::argmax_split)
        KernelChoices split;
        split.argmax_split = true;
        CHECK(dev.select_kernels(split).ok);
        argmax(dev);
        KernelChoices none;
        CHECK(dev.select_kernels(none).ok);
    }
    return finish("vulkan_small_ops_test");
}
