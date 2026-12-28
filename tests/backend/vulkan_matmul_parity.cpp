// tests/backend/vulkan_matmul_parity.cpp - matvec and matmul in f32 and f16 against a host reference that accumulates in double.
//
// Run as `vulkan_matmul_parity <mode>`, the mode being the reduction path of matvec (subgroup operations, the shared-memory
// tree by specialization constant, the module without subgroup operations); matmul uses no reduction and runs in the
// subgroup mode only. An op left null is a FAIL named "not implemented", never a skip. The error of an element is its
// distance from the reference over the sum of the absolute products that made it, so a result near zero is not held to a
// relative error it cannot have. The timing lines are printed, never asserted: lavapipe is a CPU and its numbers are not a
// benchmark. A weight matrix above one binding's range (maxStorageBufferRange) is bound as several ranges and the op is
// dispatched once per range; every shape runs, and the test counts the extra dispatches.
#include "vulkan_test.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kMatmulF32RelTol = 1e-5;
static constexpr double kMatmulF16RelTol = 2e-3;
static constexpr double kMatvecF32RelTol = 1e-5;
static constexpr double kMatvecF16RelTol = 2e-3;
static constexpr uint32_t kSeed = 777;
static constexpr float kValueRange = 1.0f;
static constexpr double kFlopsPerMac = 2.0;
// The window tests need a tensor above one binding; where maxStorageBufferRange is larger than this (a real GPU's 4 GiB) they
// would fill memory, so they are not run there and the line says so.
static constexpr uint64_t kWindowTestMaxRange = 512ull << 20;

struct Shape { int M, N, K; };
static constexpr Shape kShapes[] = {{1, 4096, 4096}, {16, 4096, 4096}, {16, 12288, 4096}, {16, 4096, 12288}, {7, 1000, 333}};
struct MatvecShape { int rows, K; };
static constexpr MatvecShape kMatvecShapes[] = {{4096, 4096}, {12288, 4096}, {4096, 12288}, {1000, 333}};

/// The values as the device will read them: f32 as they are, f16 rounded to half and held as floats for the reference.
struct Operand {
    std::vector<float> value;       ///< what the reference multiplies
    Span span;
    bool ok = false;
    std::string refusal;
};

static Operand make_operand(VulkanDevice& dev, size_t n, bool f16, uint32_t seed) {
    Operand op;
    op.value = random_floats(n, -kValueRange, kValueRange, seed);
    Buffer b;
    const uint64_t width = f16 ? 2 : 4;
    Outcome o = dev.alloc(n * width + (f16 ? 2 : 0), false, b);   // f16: room for the last word's other half
    if (!o.ok) { op.refusal = o.why; return op; }
    if (f16) {
        std::vector<uint16_t> halves(n + 1, 0);
        for (size_t i = 0; i < n; ++i) { halves[i] = to_half(op.value[i]); op.value[i] = from_half(halves[i]); }
        o = dev.upload(b, 0, halves.data(), halves.size() * 2, dev.queue());
    } else {
        o = dev.upload(b, 0, op.value.data(), n * 4, dev.queue());
    }
    if (!o.ok) { op.refusal = o.why; return op; }
    op.span.buf = b;
    op.span.count = n;
    op.span.dtype = f16 ? Dtype::F16 : Dtype::F32;
    op.ok = true;
    return op;
}

// the relative error of one output element (m, n) of a matmul of the rows of a (K each) and the rows of b from `b_shift` on, against the dot product in double, over the sum of the magnitudes of its terms
static double entry_rel_err(const std::vector<float>& a, const std::vector<float>& b, size_t b_shift, const std::vector<float>& got, int m, int n, int N, int K) {
    double ref = 0, mag = 0;
    for (int k = 0; k < K; ++k) { const double p = (double) a[(size_t) m * K + k] * b[b_shift + (size_t) n * K + k]; ref += p; mag += std::fabs(p); }
    return std::fabs(got[(size_t) m * N + n] - ref) / std::max(mag, 1e-30);
}

static double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

static void check_refusal(const Operand& op, const char* what) {   // every shape runs: a tensor above one binding is bound as several
    std::printf("FAIL: %s not run: %s\n", what, op.refusal.c_str());
    ++g_fail;
}

/// One shape of the matmul: the operands, the result and the row that is compared across M.
static void matmul_shape(VulkanDevice& dev, const OpTable& t, bool f16, double tol, const Shape& s, std::vector<float>& row0_of_one) {
    char label[96];
    std::snprintf(label, sizeof label, "matmul %s M=%d N=%d K=%d", f16 ? "f16" : "f32", s.M, s.N, s.K);
    // the same A rows whatever M: the first M rows of one fixed matrix; B depends on N and K only
    Operand a = make_operand(dev, (size_t) s.M * s.K, f16, kSeed + s.K);
    Operand b = make_operand(dev, (size_t) s.N * s.K, f16, kSeed + 1000 + s.N);
    Operand c = make_operand(dev, (size_t) s.M * s.N, false, kSeed);
    if (!a.ok || !b.ok || !c.ok) {
        check_refusal(!a.ok ? a : !b.ok ? b : c, label);
        return;
    }
    // warm up (the pipeline is made on the first call), then time one
    CHECK(t.matmul(dev, dev.queue(), MatmulArgs{.a = a.span, .b = b.span, .c = c.span, .M = s.M, .N = s.N, .K = s.K, .acc = Dtype::F32}).ok);
    CHECK(dev.sync().ok);
    const auto start = std::chrono::steady_clock::now();
    Outcome o = t.matmul(dev, dev.queue(), MatmulArgs{.a = a.span, .b = b.span, .c = c.span, .M = s.M, .N = s.N, .K = s.K, .acc = Dtype::F32});
    if (o.ok) o = dev.sync();
    const double secs = seconds_since(start);
    CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
    const std::vector<float> got = download_floats(dev, c.span);
    double worst = 0;
    for (int m = 0; m < s.M; ++m)
    for (int n = 0; n < s.N; ++n) {
        double ref = 0, mag = 0;
        for (int k = 0; k < s.K; ++k) {
            const double p = (double) a.value[(size_t) m * s.K + k] * b.value[(size_t) n * s.K + k];
            ref += p;
            mag += std::fabs(p);
        }
        worst = std::max(worst, std::fabs(got[(size_t) m * s.N + n] - ref) / std::max(mag, 1e-30));
    }
    CHECK_MSG(worst <= tol, "%s: max rel %.3g > %.3g", label, worst, tol);
    std::printf("%s: max rel %.3g (tolerance %.3g); %.0f us, %.2f GFLOP/s (not a benchmark)\n", label, worst, tol, secs * 1e6,
            kFlopsPerMac * s.M * s.N * s.K / secs / 1e9);
    if (s.M == 1 && s.N == 4096 && s.K == 4096) row0_of_one.assign(got.begin(), got.begin() + s.N);
    if (s.M == 16 && s.N == 4096 && s.K == 4096 && !row0_of_one.empty()) {
        // row t does not depend on M: A's first row is the same values in both calls? No: A differs by seed only
        // through K, so row 0 of A is the same in M=1 and M=16 (same generator, same first K values).
        CHECK_MSG(std::memcmp(row0_of_one.data(), got.data(), (size_t) s.N * 4) == 0, "%s: row 0 differs between M=1 and M=16", label);
    }
    for (Operand* op : {&a, &b, &c}) dev.free(op->span.buf);
}

static void matmul_shapes(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    if (t.matmul == nullptr) {
        std::printf("FAIL: matmul: not implemented (null in the op table)\n");
        ++g_fail;
        return;
    }
    for (bool f16 : {false, true}) {
        const double tol = f16 ? kMatmulF16RelTol : kMatmulF32RelTol;
        std::vector<float> row0_of_one;   // C row 0 of (1, 4096, 4096), to compare with row 0 of M = 16
        for (const Shape& s : kShapes) matmul_shape(dev, t, f16, tol, s, row0_of_one);
    }
}

static void matvec_shapes(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    if (t.matvec == nullptr) {
        std::printf("FAIL: matvec: not implemented (null in the op table)\n");
        ++g_fail;
        return;
    }
    for (bool f16 : {false, true}) {
        const double tol = f16 ? kMatvecF16RelTol : kMatvecF32RelTol;
        for (const MatvecShape& s : kMatvecShapes) {
            char label[96];
            std::snprintf(label, sizeof label, "matvec %s rows=%d K=%d", f16 ? "f16" : "f32", s.rows, s.K);
            Operand w = make_operand(dev, (size_t) s.rows * s.K, f16, kSeed + 5 + s.K);
            Operand x = make_operand(dev, (size_t) s.K, false, kSeed + 6);
            Operand y = make_operand(dev, (size_t) s.rows, false, kSeed);
            if (!w.ok || !x.ok || !y.ok) {
                check_refusal(!w.ok ? w : !x.ok ? x : y, label);
                continue;
            }
            CHECK(t.matvec(dev, dev.queue(), w.span, x.span, y.span, s.rows, s.K).ok);
            CHECK(dev.sync().ok);
            const auto start = std::chrono::steady_clock::now();
            Outcome o = t.matvec(dev, dev.queue(), w.span, x.span, y.span, s.rows, s.K);
            if (o.ok) o = dev.sync();
            const double secs = seconds_since(start);
            CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
            const std::vector<float> got = download_floats(dev, y.span);
            double worst = 0;
            for (int r = 0; r < s.rows; ++r) {
                double ref = 0, mag = 0;
                for (int k = 0; k < s.K; ++k) {
                    const double p = (double) w.value[(size_t) r * s.K + k] * x.value[k];
                    ref += p;
                    mag += std::fabs(p);
                }
                worst = std::max(worst, std::fabs(got[r] - ref) / std::max(mag, 1e-30));
            }
            CHECK_MSG(worst <= tol, "%s: max rel %.3g > %.3g", label, worst, tol);
            std::printf("%s: max rel %.3g (tolerance %.3g); %.0f us, %.2f GFLOP/s (not a benchmark)\n", label, worst, tol, secs * 1e6,
                        kFlopsPerMac * s.rows * s.K / secs / 1e9);
            for (Operand* op : {&w, &x, &y}) dev.free(op->span.buf);
        }
    }
}

/// Window edges: A split by rows of M (a tall activation matrix), and B split with a span that does not start at element 0, so
/// the windows begin off the device's offset alignment. Sampled rows and columns straddle each edge.
static void window_edges(VulkanDevice& dev) {
    const OpTable& t = dev.ops();
    const uint64_t range = dev.desc().caps.max_storage_range_bytes;
    if (range > kWindowTestMaxRange) {
        std::printf("window edges not run: maxStorageBufferRange %llu is above %llu, a tensor over it would fill memory\n",
                    (unsigned long long) range, (unsigned long long) kWindowTestMaxRange);
        return;
    }
    {   // A: M rows of K f32 above one binding
        const int K = 64, N = 8;
        const int M = (int) (range / (K * 4)) + 1777;
        std::vector<float> a = random_floats((size_t) M * K, -1.0f, 1.0f, 91), b = random_floats((size_t) N * K, -1.0f, 1.0f, 92);
        bool ok = true;
        Span sa = upload_floats(dev, a, &ok), sb = upload_floats(dev, b, &ok), sc = upload_floats(dev, std::vector<float>((size_t) M * N, 0.0f), &ok);
        CHECK(ok);
        const uint64_t before = dev.split_dispatches();
        CHECK(t.matmul(dev, dev.queue(), MatmulArgs{.a = sa, .b = sb, .c = sc, .M = M, .N = N, .K = K, .acc = Dtype::F32}).ok);
        const std::vector<float> got = download_floats(dev, sc);
        const uint64_t edge = (range - dev.desc().caps.subgroup_size) / (K * 4);   // near the first window's end
        double worst = 0;
        for (int m : {0, 1, (int) edge - 3, (int) edge, (int) edge + 3, (int) (range / (K * 4)) - 1, (int) (range / (K * 4)), M - 2, M - 1})
            for (int n = 0; n < N; ++n) {
                worst = std::max(worst, entry_rel_err(a, b, 0, got, m, n, N, K));
            }
        CHECK_MSG(worst <= kMatmulF32RelTol, "A split by rows: max rel %.3g", worst);
        CHECK(dev.split_dispatches() > before);
        std::printf("A of %d rows (%.0f MiB) in windows: max rel %.3g at the window edges\n", M, (double) M * K * 4 / (1 << 20), worst);
        for (Span* x : {&sa, &sb, &sc}) dev.free(x->buf);
    }
    {   // B: N rows of K f32 above one binding, the span starting 5 elements into its buffer
        const int K = 4096, M = 3;
        const int N = (int) (range / (K * 4)) + 8;
        constexpr size_t kShift = 5;
        std::vector<float> a = random_floats((size_t) M * K, -1.0f, 1.0f, 93), b = random_floats((size_t) N * K + kShift, -1.0f, 1.0f, 94);
        bool ok = true;
        Span sa = upload_floats(dev, a, &ok), sb = upload_floats(dev, b, &ok), sc = upload_floats(dev, std::vector<float>((size_t) M * N, 0.0f), &ok);
        CHECK(ok);
        sb.offset = kShift;
        sb.count = (size_t) N * K;
        const uint64_t before = dev.split_dispatches();
        CHECK(t.matmul(dev, dev.queue(), MatmulArgs{.a = sa, .b = sb, .c = sc, .M = M, .N = N, .K = K, .acc = Dtype::F32}).ok);
        const std::vector<float> got = download_floats(dev, sc);
        const int edge = (int) (range / (K * 4));
        double worst = 0;
        for (int n : {0, 1, edge - 2, edge - 1, edge, edge + 1, N - 1})
            for (int m = 0; m < M; ++m) {
                worst = std::max(worst, entry_rel_err(a, b, kShift, got, m, n, N, K));
            }
        CHECK_MSG(worst <= kMatmulF32RelTol, "B split by rows, shifted: max rel %.3g", worst);
        CHECK(dev.split_dispatches() > before);
        std::printf("B of %d rows (%.0f MiB) shifted %zu elements, in windows: max rel %.3g at the window edges\n", N, (double) N * K * 4 / (1 << 20), kShift, worst);
        for (Span* x : {&sa, &sb, &sc}) dev.free(x->buf);
    }
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "subgroup";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s, subgroup size %u, max storage range %llu, mode %s\n", dev.desc().name.c_str(), dev.desc().caps.subgroup_size,
                (unsigned long long) dev.desc().caps.max_storage_range_bytes, mode.c_str());
    dev.set_reduce_mode(mode == "shared" ? ReduceMode::Shared : mode == "module" ? ReduceMode::SharedModule : ReduceMode::Subgroup);
    matvec_shapes(dev);
    if (mode == "subgroup") matmul_shapes(dev);
    if (mode == "subgroup") window_edges(dev);
    std::printf("dispatches beyond the first, for tensors bound as several ranges: %llu\n", (unsigned long long) dev.split_dispatches());
    // the shapes above the range (192 MiB against 128 MiB on lavapipe) were split; a device with a larger range splits nothing
    if (dev.desc().caps.max_storage_range_bytes < 192ull << 20) CHECK(dev.split_dispatches() > 0);
    const uint32_t via_constant = dev.reduce_pipelines(1), via_module = dev.reduce_pipelines(2);
    if (mode == "shared") CHECK(via_constant > 0 && dev.reduce_pipelines(0) == 0);
    if (mode == "module") CHECK(via_module > 0 && dev.reduce_pipelines(0) == 0);
    return finish(("vulkan_matmul_parity (" + mode + ")").c_str());
}
