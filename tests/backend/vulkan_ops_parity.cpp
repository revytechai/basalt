// tests/backend/vulkan_ops_parity.cpp - the six ops of pass C against a host reference that accumulates in double.
//
// Run twice by ctest: `vulkan_ops_parity subgroup` lets the reductions use subgroup operations when the device has them,
// `vulkan_ops_parity shared` forces the shared-memory tree through the shaders' specialization constant, so the same
// results are shown without any subgroup operation. An op the table leaves null is a FAIL named "not implemented", never
// a skip. Tolerances are named constants.
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr float kSiluRelTol = 2e-6f;        // silu: max relative error
static constexpr float kNormRelTol = 1e-5f;        // rms_norm: max relative error
static constexpr float kSoftmaxAbsTol = 1e-6f;     // softmax: max absolute error
static constexpr float kSoftmaxRowSumTol = 1e-5f;  // softmax: each row sums to 1 within this
static constexpr float kNormEps = 1e-6f;
static constexpr int kRowCounts[] = {1, 16};       // T: the rows of one call
static constexpr int kRowLengths[] = {256, 4096, 8192};
static constexpr uint64_t kElementwiseCount = 100003;   // odd, and more than one workgroup's grid
static constexpr uint64_t kSpanOffset = 5;              // elements in front of a span's data: offsets are honoured
static constexpr uint32_t kSeed = 12345;

static bool implemented(VulkanDevice& dev, bool present, const char* name) {
    if (!present) {
        std::printf("FAIL: %s: not implemented (null in the op table of %s)\n", name, dev.desc().name.c_str());
        ++g_fail;
    }
    return present;
}

/// A span of `count` values placed kSpanOffset elements into a buffer, with sentinel values around it.
static Span upload_with_offset(Device& d, const std::vector<float>& v) {
    std::vector<float> padded(v.size() + 2 * kSpanOffset, -777.0f);
    std::copy(v.begin(), v.end(), padded.begin() + kSpanOffset);
    Span s = upload_floats(d, padded);
    s.offset = kSpanOffset;
    s.count = v.size();
    return s;
}

static std::vector<float> download_span(Device& d, const Span& s) {
    Span whole = s;
    whole.offset = 0;
    whole.count = s.buf.bytes / sizeof(float);
    std::vector<float> all = download_floats(d, whole);
    return std::vector<float>(all.begin() + s.offset, all.begin() + s.offset + s.count);
}

// an elementwise op on two vectors, in place on the first, gives `ref` of each pair bit for bit
template <class Op, class Ref>
static void check_binary_exact(VulkanDevice& dev, const char* name, Op op, const std::vector<float>& a, const std::vector<float>& b, Ref ref) {
    Span x = upload_with_offset(dev, a), y = upload_with_offset(dev, b);
    CHECK(op(dev, dev.queue(), x, y).ok);
    const std::vector<float> got = download_span(dev, x);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) { const float want = ref(a[i], b[i]); if (std::memcmp(&got[i], &want, 4) != 0) ++bad; }
    CHECK_MSG(bad == 0, "%s: %zu of %zu elements differ bit-wise", name, bad, a.size());
    std::printf("%s: bit-exact over %zu elements (%zu differ)\n", name, a.size(), bad);
}

static void exact_ops(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    const std::vector<float> a = random_floats(kElementwiseCount, -4.0f, 4.0f, kSeed);
    const std::vector<float> b = random_floats(kElementwiseCount, -4.0f, 4.0f, kSeed + 1);
    Queue& q = dev.queue();
    if (implemented(dev, t.add != nullptr, "add")) check_binary_exact(dev, "add", t.add, a, b, [](float x, float y) { return x + y; });
    if (implemented(dev, t.mul != nullptr, "mul")) check_binary_exact(dev, "mul", t.mul, a, b, [](float x, float y) { return x * y; });
    if (implemented(dev, t.scale != nullptr, "scale")) {
        Span x = upload_with_offset(dev, a);
        const float factor = 0.3f;
        CHECK(t.scale(dev, q, x, factor).ok);
        const std::vector<float> got = download_span(dev, x);
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i) { const float want = a[i] * factor; if (std::memcmp(&got[i], &want, 4) != 0) ++bad; }
        CHECK_MSG(bad == 0, "scale: %zu of %zu elements differ bit-wise", bad, a.size());
        std::printf("scale: bit-exact over %zu elements (%zu differ)\n", a.size(), bad);
    }
}

static void silu_op(VulkanDevice& dev) {
    if (!implemented(dev, dev.ops().silu != nullptr, "silu")) return;
    const std::vector<float> a = random_floats(kElementwiseCount, -10.0f, 10.0f, kSeed + 2);
    Span x = upload_with_offset(dev, a);
    CHECK(dev.ops().silu(dev, dev.queue(), x).ok);
    const std::vector<float> got = download_span(dev, x);
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double v = a[i], want = v / (1.0 + std::exp(-v));
        worst = std::max(worst, std::fabs(got[i] - want) / std::max(std::fabs(want), 1e-30));
    }
    CHECK_MSG(worst <= kSiluRelTol, "silu max rel %.3g > %.3g", worst, (double) kSiluRelTol);
    std::printf("silu: max rel %.3g (tolerance %.3g)\n", worst, (double) kSiluRelTol);
}

/// rms_norm and softmax for every T and n; the outputs are returned for the cross-mode comparison.
static void row_ops(VulkanDevice& dev, std::vector<float>& norm_out, std::vector<float>& soft_out) {
    const OpTable& t = dev.ops();
    const bool have_norm = implemented(dev, t.rms_norm_rows != nullptr, "rms_norm_rows");
    const bool have_soft = implemented(dev, t.softmax_rows != nullptr, "softmax_rows");
    for (int n : kRowLengths) {
        const int top = kRowCounts[1];
        const std::vector<float> x = random_floats((size_t) top * n, -3.0f, 3.0f, kSeed + 10 + n);
        const std::vector<float> w = random_floats((size_t) n, 0.5f, 1.5f, kSeed + 20 + n);
        Span xs = upload_floats(dev, x), ws = upload_floats(dev, w);
        if (have_norm) {
            std::vector<float> first_row;
            for (int rows : kRowCounts) {
                Span out = upload_floats(dev, std::vector<float>((size_t) rows * n, 0.0f));
                Span xin = xs;
                xin.count = (uint64_t) rows * n;
                CHECK(t.rms_norm_rows(dev, dev.queue(), xin, ws, rows, n, kNormEps, out).ok);
                const std::vector<float> got = download_floats(dev, out);
                double worst = 0;
                for (int r = 0; r < rows; ++r) {
                    double ss = 0;
                    for (int i = 0; i < n; ++i) ss += (double) x[(size_t) r * n + i] * x[(size_t) r * n + i];
                    const double inv = 1.0 / std::sqrt(ss / n + (double) kNormEps);
                    for (int i = 0; i < n; ++i) {
                        const double want = x[(size_t) r * n + i] * inv * w[i];
                        worst = std::max(worst, std::fabs(got[(size_t) r * n + i] - want) / std::max(std::fabs(want), 1e-30));
                    }
                }
                CHECK_MSG(worst <= kNormRelTol, "rms_norm T=%d n=%d max rel %.3g > %.3g", rows, n, worst, (double) kNormRelTol);
                std::printf("rms_norm T=%-2d n=%-4d max rel %.3g (tolerance %.3g)\n", rows, n, worst, (double) kNormRelTol);
                if (rows == kRowCounts[0]) first_row = got;
                else {   // row 0 of T=16 is bit-identical to T=1: a row does not depend on how many come with it
                    CHECK_MSG(std::memcmp(first_row.data(), got.data(), (size_t) n * 4) == 0, "rms_norm n=%d: row 0 differs between T=1 and T=16", n);
                    norm_out.insert(norm_out.end(), got.begin(), got.end());
                }
                dev.free(out.buf);
            }
        }
        if (have_soft) {
            std::vector<float> first_row;
            for (int rows : kRowCounts) {
                Span out = upload_floats(dev, std::vector<float>((size_t) rows * n, 0.0f));
                Span xin = xs;
                xin.count = (uint64_t) rows * n;
                CHECK(t.softmax_rows(dev, dev.queue(), xin, rows, n, out).ok);
                const std::vector<float> got = download_floats(dev, out);
                double worst = 0, worst_sum = 0;
                for (int r = 0; r < rows; ++r) {
                    double mx = -1e300, sum = 0, got_sum = 0;
                    for (int i = 0; i < n; ++i) mx = std::max(mx, (double) x[(size_t) r * n + i]);
                    for (int i = 0; i < n; ++i) sum += std::exp(x[(size_t) r * n + i] - mx);
                    for (int i = 0; i < n; ++i) {
                        const double want = std::exp(x[(size_t) r * n + i] - mx) / sum;
                        worst = std::max(worst, std::fabs(got[(size_t) r * n + i] - want));
                        got_sum += got[(size_t) r * n + i];
                    }
                    worst_sum = std::max(worst_sum, std::fabs(got_sum - 1.0));
                }
                CHECK_MSG(worst <= kSoftmaxAbsTol, "softmax T=%d n=%d max abs %.3g > %.3g", rows, n, worst, (double) kSoftmaxAbsTol);
                CHECK_MSG(worst_sum <= kSoftmaxRowSumTol, "softmax T=%d n=%d row sum off by %.3g", rows, n, worst_sum);
                std::printf("softmax  T=%-2d n=%-4d max abs %.3g (tolerance %.3g), row sums within %.3g\n", rows, n, worst,
                            (double) kSoftmaxAbsTol, worst_sum);
                if (rows == kRowCounts[0]) first_row = got;
                else {
                    CHECK_MSG(std::memcmp(first_row.data(), got.data(), (size_t) n * 4) == 0, "softmax n=%d: row 0 differs between T=1 and T=16", n);
                    soft_out.insert(soft_out.end(), got.begin(), got.end());
                }
                dev.free(out.buf);
            }
        }
        dev.free(xs.buf);
        dev.free(ws.buf);
    }
}

static size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
    return n;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "subgroup";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const Capabilities& c = dev.desc().caps;
    announce_and_set_reduce_mode(dev, mode);
    exact_ops(dev);
    silu_op(dev);
    std::vector<float> norm, soft;
    row_ops(dev, norm, soft);
    // the mode asked for is the path that ran: the pipelines of the reducing shaders say which
    const uint32_t via_subgroup = dev.reduce_pipelines(0), via_constant = dev.reduce_pipelines(1), via_module = dev.reduce_pipelines(2);
    std::printf("reducing pipelines made: subgroup %u, shared by constant %u, shared module %u\n", via_subgroup, via_constant, via_module);
    if (mode == "shared") CHECK(via_constant > 0 && via_subgroup == 0 && via_module == 0);
    if (mode == "module") CHECK(via_module > 0 && via_subgroup == 0 && via_constant == 0);
    if (mode == "subgroup" && c.subgroup_size > 0) CHECK(via_subgroup > 0 || via_module > 0);
    if (mode == "both") {   // not a ctest mode: the two reduction paths side by side
        dev.set_reduce_mode(ReduceMode::Shared);
        std::vector<float> norm2, soft2;
        row_ops(dev, norm2, soft2);
        std::printf("subgroup vs shared: rms_norm differs in %zu of %zu, softmax in %zu of %zu elements\n", differing(norm, norm2),
                    norm.size(), differing(soft, soft2), soft.size());
    }
    return finish(("vulkan_ops_parity (" + mode + ")").c_str());
}
