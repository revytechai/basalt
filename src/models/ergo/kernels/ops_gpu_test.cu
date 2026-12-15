// src/models/ergo/kernels/ops_gpu_test.cu - Amazon Ergo (2823) CUDA kernels (kernels/ops.cu) against the CPU reference
// of src/models/ergo/ref_ops.hpp: every launcher on the same seeded inputs as the ref:: op it mirrors, the router's tie
// rule and its row shorter than top_k, one routed expert on the testdata blob, and each launcher's geometry refusals.
// A failure prints where and exits nonzero; the last line is "ergo_ops_gpu_test: all ok".
#include "models/ergo/kernels/ops.cuh"

#include "models/ergo/ref_ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ergo = basalt::models::ergo;
namespace ref = basalt::models::ergo::ref;

// The tolerances.  A kernel takes the reference's expression in float where the reference takes it in double, so a
// value that is not BF16-rounded lands within a few float ulps of it (1e-5 relative is ~40 float ulps, far above what
// one op needs and far below one BF16 ulp, which is 4e-3 relative); a value that is BF16-rounded must land within one.
constexpr double kRelTol = 1e-5;  // rms_norm and the residual gate, relative to the reference
constexpr double kAbsTol = 1e-6;  // ... and absolute, for a value that is near zero
constexpr double kUlpTol = 1.0;   // the router's weights and the expert's outputs, in BF16 ulps
constexpr int kBf16MantBits = 8;  // BF16's significant bits, which set the ulp
constexpr unsigned kSeed = 2823u;  // every input comes from this seed: no rand(), the same inputs on every run

// The golden expert blob's geometry, src/models/ergo/ref_ops_test.cpp's constants: up [ff x hidden] then down
// [hidden x ff], both MXFP4, 6528 bytes.
constexpr int kHidden = 64, kFf = 96, kBlobBytes = 6528;
constexpr float kEps = 1e-6f;

// The router's row past the picks: a top_k larger than n_expert leaves it unwritten, so it must still hold these.
constexpr int32_t kTailIdx = -1;
constexpr float kTailWeight = -12345.0f;

int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

/// Every CUDA call: a failure says where and exits nonzero.
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ergo_ops_gpu_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::string where(const char* what, int i) { return std::string(what) + " at index " + std::to_string(i); }

std::string num(double v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

/// How many ulps of `want` (at `mant_bits` significant bits) `got` is away; a zero `want` demands an exact match.
double ulps(double got, double want, int mant_bits) {
    const double a = std::fabs(want);
    if (!(a > 0.0)) return got == want ? 0.0 : INFINITY;
    const double u = std::ldexp(1.0, std::ilogb(a) - (mant_bits - 1));
    if (!(u > 0.0)) return got == want ? 0.0 : INFINITY;
    return std::fabs(got - want) / u;
}

/// The relative tolerance, with the absolute floor a value near zero needs.
bool within_rel(double got, double want) { return std::fabs(got - want) <= kRelTol * std::fabs(want) + kAbsTol; }

/// A device buffer, freed on the way out, so a failing check leaks nothing.
template <typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const T* src, size_t n) const {
        check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy host to device");
    }
    void get(T* dst, size_t n) const {
        check(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy device to host");
    }
};

/// The golden expert blob from testdata/ (ERGO_TESTDATA_DIR comes from cmake/ergo.cmake); empty when unreadable.
std::vector<uint8_t> load_blob() {
    std::ifstream f(std::string(ERGO_TESTDATA_DIR) + "/ref_ops_blob.bin", std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() != (size_t) kBlobBytes) b.clear();
    return b;
}

void test_rms_norm() {
    constexpr int kRows = 3, kWidth = 4096;
    std::mt19937 gen(kSeed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x((size_t) kRows * kWidth), w((size_t) kWidth);
    for (float& v : x) v = dist(gen);
    for (float& v : w) v = dist(gen);
    Dev<float> d_x(x.size()), d_w(w.size()), d_out(x.size());
    d_x.put(x.data(), x.size());
    d_w.put(w.data(), w.size());
    check(ergo::rms_norm_launch(d_x.p, d_w.p, kRows, kWidth, kEps, d_out.p, nullptr), "rms_norm_launch");
    std::vector<float> got(x.size()), want((size_t) kWidth);
    d_out.get(got.data(), got.size());
    for (int r = 0; r < kRows; ++r) {
        ref::rms_norm(&x[(size_t) r * kWidth], w.data(), kWidth, kEps, want.data());
        for (int i = 0; i < kWidth; ++i)
            expect(within_rel(got[(size_t) r * kWidth + i], want[(size_t) i]), where("rms_norm", r * kWidth + i));
    }
}

void test_residual_gate() {
    constexpr int kN = 10000;
    std::mt19937 gen(kSeed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> branch(kN), residual(kN), w(kN);
    for (int i = 0; i < kN; ++i) {
        branch[i] = dist(gen);
        residual[i] = dist(gen);
        w[i] = -30.0f + 60.0f * (float) i / (float) (kN - 1);  // -30 to 30: both softplus tails
    }
    Dev<float> d_branch(kN), d_residual(kN), d_w(kN), d_out(kN);
    d_branch.put(branch.data(), kN);
    d_residual.put(residual.data(), kN);
    d_w.put(w.data(), kN);
    check(ergo::residual_gate_launch(d_branch.p, d_residual.p, d_w.p, kN, d_out.p, nullptr), "residual_gate_launch");
    std::vector<float> got(kN);
    d_out.get(got.data(), kN);
    for (int i = 0; i < kN; ++i)
        expect(within_rel(got[i], ref::residual_gate(branch[i], residual[i], w[i])), where("residual_gate", i));
}

/// The router's indices and weights on one case, with the row pre-filled by the tail sentinels.
void run_route(const std::vector<float>& logits, const std::vector<float>& bias, int n_tokens, int n_expert, int top_k,
               float scaling, std::vector<int32_t>& idx, std::vector<float>& weight) {
    const size_t n = (size_t) n_tokens * (size_t) top_k;
    idx.assign(n, kTailIdx);
    weight.assign(n, kTailWeight);
    Dev<float> d_logits(logits.size()), d_bias(bias.size());
    Dev<int32_t> d_idx(n);
    Dev<float> d_weight(n);
    d_logits.put(logits.data(), logits.size());
    d_bias.put(bias.data(), bias.size());
    d_idx.put(idx.data(), n);
    d_weight.put(weight.data(), n);
    check(ergo::router_topk_launch(d_logits.p, d_bias.p, n_tokens, n_expert, top_k, scaling, d_idx.p, d_weight.p, nullptr),
          "router_topk_launch");
    d_idx.get(idx.data(), n);
    d_weight.get(weight.data(), n);
}

/// One router case against ref::route: the indices exactly, in pick order; a weight within one BF16 ulp; and the
/// sentinel past the picks intact (a top_k larger than n_expert leaves the rest of the row unwritten).
void check_route(const std::vector<float>& logits, const std::vector<float>& bias, int n_tokens, int n_expert, int top_k,
                 float scaling, const char* what) {
    std::vector<int32_t> idx;
    std::vector<float> weight;
    run_route(logits, bias, n_tokens, n_expert, top_k, scaling, idx, weight);
    const int picks = top_k < n_expert ? top_k : n_expert;
    std::vector<int> want_idx((size_t) picks);
    std::vector<float> want_weight((size_t) picks);
    for (int t = 0; t < n_tokens; ++t) {
        ref::route(&logits[(size_t) t * n_expert], bias.data(), n_expert, top_k, scaling, want_idx.data(),
                   want_weight.data());
        for (int k = 0; k < picks; ++k) {
            const size_t o = (size_t) t * top_k + (size_t) k;
            expect(idx[o] == want_idx[(size_t) k], where(what, (int) o) + " index");
            expect(ulps(weight[o], want_weight[(size_t) k], kBf16MantBits) <= kUlpTol, where(what, (int) o) + " weight");
        }
        for (int k = picks; k < top_k; ++k) {
            const size_t o = (size_t) t * top_k + (size_t) k;
            expect(idx[o] == kTailIdx && weight[o] == kTailWeight, where(what, (int) o) + " unwritten tail");
        }
    }
}

void test_route() {
    constexpr int kTokens = 4, kExperts = 256, kTop = 8;
    // Random logits and a random bias, each on a coarse grid of exactly representable values: two experts' scores then
    // differ by far more than the float/double difference of the two sides (~1e-7), so no pick is decided by it.
    std::mt19937 gen(kSeed);
    std::uniform_int_distribution<int> logit(-16, 16);
    std::uniform_int_distribution<int> bias(-8, 8);
    std::vector<float> logits((size_t) kTokens * kExperts), b((size_t) kExperts);
    for (float& v : logits) v = 0.25f * (float) logit(gen);
    for (float& v : b) v = 0.125f * (float) bias(gen);
    check_route(logits, b, kTokens, kExperts, kTop, std::sqrt(8.0f), "route");
}

/// A near-tie only double precision separates: equal logits (score 0.5) and biases 0.25 and the next float above it.
/// In double the second sum is larger, so ref::route picks expert 1 first; a float sum rounds both to 0.75 and the
/// tie rule would pick expert 0.  The kernel must rank as the reference does.
void test_route_near_tie() {
    constexpr int kExperts = 4, kTop = 2;
    const std::vector<float> logits((size_t) kExperts, 0.0f);
    const std::vector<float> bias = {0.25f, std::nextafter(0.25f, 1.0f), -1.0f, -1.0f};
    check_route(logits, bias, 1, kExperts, kTop, std::sqrt(8.0f), "route near tie");
}

/// Random fine-grained logits (no grid) with pairs of experts whose biases make their pick values differ by only a few
/// double ulps, at the largest geometry the launcher takes (1024 experts, top 32): the dynamic shared memory at its
/// largest, and the double sigmoid's ranking against ref::route away from exactly representable scores.
void test_route_fine() {
    constexpr int kTokens = 3, kExperts = 1024, kTop = 32;
    const float kNudge = std::ldexp(1.0f, -40);   // kept by a double sum near 1, lost by a float one
    std::mt19937 gen(kSeed);
    std::uniform_real_distribution<float> logit(-4.0f, 4.0f);
    std::vector<float> logits((size_t) kTokens * kExperts), b((size_t) kExperts, 0.0f);
    for (float& v : logits) v = logit(gen);
    for (int e = 1; e < kExperts; e += 2) {   // each odd expert copies its even neighbour's logit, nudged by kNudge
        for (int t = 0; t < kTokens; ++t) logits[(size_t) t * kExperts + e] = logits[(size_t) t * kExperts + e - 1];
        b[(size_t) e] = kNudge;
    }
    check_route(logits, b, kTokens, kExperts, kTop, std::sqrt(8.0f), "route fine");
}

void test_route_ties() {
    // Three experts with the same logit and a zero bias: the pick goes to the lower index, in pick order, before the
    // next-highest score (index 6, logit 0.75).
    constexpr int kExperts = 8, kTop = 4;
    const std::vector<float> logits = {0.5f, 1.0f, 1.0f, 1.0f, 0.25f, -1.0f, 0.75f, -2.0f};
    const std::vector<float> bias((size_t) kExperts, 0.0f);
    const std::vector<int32_t> want = {1, 2, 3, 6};
    std::vector<int32_t> idx;
    std::vector<float> weight;
    run_route(logits, bias, 1, kExperts, kTop, std::sqrt(8.0f), idx, weight);
    for (int k = 0; k < kTop; ++k) expect(idx[(size_t) k] == want[(size_t) k], where("route tie order", k));
    check_route(logits, bias, 1, kExperts, kTop, std::sqrt(8.0f), "route tie");
}

void test_route_short() {
    // top_k past n_expert: every expert is picked and the rest of the row keeps the sentinel it was given.
    constexpr int kExperts = 5, kTop = 7;
    std::mt19937 gen(kSeed);
    std::uniform_int_distribution<int> logit(-16, 16);
    std::uniform_int_distribution<int> bias(-8, 8);
    std::vector<float> logits((size_t) kExperts), b((size_t) kExperts);
    for (float& v : logits) v = 0.25f * (float) logit(gen);
    for (float& v : b) v = 0.125f * (float) bias(gen);
    check_route(logits, b, 1, kExperts, kTop, std::sqrt(8.0f), "route short row");
}

void test_route_neg_inf() {
    // Biases of -inf on most experts: their pick value is -inf, below the -FLT_MAX an empty candidate starts at, and
    // every pick must still be a real expert (an empty one would index shared memory at 0x7fffffff).
    constexpr int kExperts = 16, kTop = 8;
    std::vector<float> logits((size_t) kExperts, 0.0f), b((size_t) kExperts, -INFINITY);
    b[3] = 0.0f;
    b[9] = 0.5f;
    check_route(logits, b, 1, kExperts, kTop, std::sqrt(8.0f), "route -inf bias");
}

void test_expert_forward() {
    const std::vector<uint8_t> blob = load_blob();
    expect(!blob.empty(), "testdata/ref_ops_blob.bin reads back with its expected size");
    if (blob.empty()) return;
    std::mt19937 gen(kSeed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x((size_t) kHidden), out_norm((size_t) kHidden);
    for (float& v : x) v = dist(gen);
    for (float& v : out_norm) v = dist(gen);
    Dev<uint8_t> d_blob(blob.size());
    Dev<float> d_x(x.size()), d_norm(out_norm.size()), d_out((size_t) kHidden);
    Dev<float> d_ws((size_t) ergo::expert_workspace_floats(kHidden, kFf));
    d_blob.put(blob.data(), blob.size());
    d_x.put(x.data(), x.size());
    d_norm.put(out_norm.data(), out_norm.size());
    check(ergo::expert_forward_launch(d_blob.p, kHidden, kFf, d_x.p, d_norm.p, kEps, d_out.p, d_ws.p, nullptr),
          "expert_forward_launch");
    std::vector<float> got((size_t) kHidden), want((size_t) kHidden);
    d_out.get(got.data(), got.size());
    ref::expert_forward(blob.data(), kHidden, kFf, x.data(), out_norm.data(), kEps, want.data());
    int exact = 0;
    double worst = 0.0;
    for (int i = 0; i < kHidden; ++i) {
        const double u = ulps(got[i], want[i], kBf16MantBits);
        if (u == 0.0) ++exact;
        if (u > worst) worst = u;
        expect(u <= kUlpTol, where("expert_forward", i) + " is " + num(u) + " BF16 ulps out");
    }
    std::printf("expert_forward: %d of %d outputs exact, worst %s BF16 ulp\n", exact, kHidden, num(worst).c_str());
}

void expect_refused(cudaError_t e, const char* what) {
    expect(e == cudaErrorInvalidValue, std::string(what) + " returns cudaErrorInvalidValue");
}

/// Every launcher refuses a null pointer.  A refusal launches nothing, so the other pointers only have to be non-null.
void test_null_refusals() {
    constexpr int kN = kHidden;
    Dev<float> a((size_t) kN), b((size_t) kN), c((size_t) kN), ws((size_t) ergo::expert_workspace_floats(kHidden, kFf));
    Dev<uint8_t> blob((size_t) kBlobBytes);
    Dev<int32_t> idx(8);
    float* const p = a.p;
    float* const q = b.p;
    float* const r = c.p;
    expect_refused(ergo::rms_norm_launch(nullptr, p, 1, kN, kEps, r, nullptr), "rms_norm_launch(null x)");
    expect_refused(ergo::rms_norm_launch(p, nullptr, 1, kN, kEps, r, nullptr), "rms_norm_launch(null w)");
    expect_refused(ergo::rms_norm_launch(p, q, 1, kN, kEps, nullptr, nullptr), "rms_norm_launch(null out)");
    expect_refused(ergo::residual_gate_launch(nullptr, p, q, kN, r, nullptr), "residual_gate_launch(null branch)");
    expect_refused(ergo::residual_gate_launch(p, nullptr, q, kN, r, nullptr), "residual_gate_launch(null residual)");
    expect_refused(ergo::residual_gate_launch(p, q, nullptr, kN, r, nullptr), "residual_gate_launch(null w)");
    expect_refused(ergo::residual_gate_launch(p, q, r, kN, nullptr, nullptr), "residual_gate_launch(null out)");
    expect_refused(ergo::router_topk_launch(nullptr, p, 1, 8, 2, 1.0f, idx.p, r, nullptr), "router_topk_launch(null logits)");
    expect_refused(ergo::router_topk_launch(p, nullptr, 1, 8, 2, 1.0f, idx.p, r, nullptr), "router_topk_launch(null bias)");
    expect_refused(ergo::router_topk_launch(p, q, 1, 8, 2, 1.0f, nullptr, r, nullptr), "router_topk_launch(null idx)");
    expect_refused(ergo::router_topk_launch(p, q, 1, 8, 2, 1.0f, idx.p, nullptr, nullptr), "router_topk_launch(null weight)");
    expect_refused(ergo::mxfp4_expert_up_launch(nullptr, kN, kFf, p, q, nullptr), "mxfp4_expert_up_launch(null blob)");
    expect_refused(ergo::mxfp4_expert_up_launch(blob.p, kN, kFf, nullptr, q, nullptr), "mxfp4_expert_up_launch(null x)");
    expect_refused(ergo::mxfp4_expert_up_launch(blob.p, kN, kFf, p, nullptr, nullptr), "mxfp4_expert_up_launch(null y)");
    expect_refused(ergo::mxfp4_expert_down_launch(nullptr, kN, kFf, p, q, nullptr), "mxfp4_expert_down_launch(null blob)");
    expect_refused(ergo::mxfp4_expert_down_launch(blob.p, kN, kFf, nullptr, q, nullptr), "mxfp4_expert_down_launch(null y)");
    expect_refused(ergo::mxfp4_expert_down_launch(blob.p, kN, kFf, p, nullptr, nullptr), "mxfp4_expert_down_launch(null z)");
    expect_refused(ergo::bf16_round_launch(nullptr, kN, nullptr), "bf16_round_launch(null v)");
    expect_refused(ergo::expert_forward_launch(nullptr, kHidden, kFf, p, q, kEps, r, ws.p, nullptr),
                   "expert_forward_launch(null blob)");
    expect_refused(ergo::expert_forward_launch(blob.p, kHidden, kFf, nullptr, q, kEps, r, ws.p, nullptr),
                   "expert_forward_launch(null x)");
    expect_refused(ergo::expert_forward_launch(blob.p, kHidden, kFf, p, nullptr, kEps, r, ws.p, nullptr),
                   "expert_forward_launch(null out_norm)");
    expect_refused(ergo::expert_forward_launch(blob.p, kHidden, kFf, p, q, kEps, nullptr, ws.p, nullptr),
                   "expert_forward_launch(null out)");
    expect_refused(ergo::expert_forward_launch(blob.p, kHidden, kFf, p, q, kEps, r, nullptr, nullptr),
                   "expert_forward_launch(null workspace)");
}

/// The geometry refusals: a hidden that is not a multiple of 32, for the ops that take one.
void test_geometry_refusals() {
    constexpr int kBad = 48;  // not a multiple of 32
    Dev<float> x((size_t) kFf), y((size_t) kFf), z((size_t) kHidden), norm((size_t) kHidden);
    Dev<float> ws((size_t) ergo::expert_workspace_floats(kHidden, kFf));
    Dev<uint8_t> blob((size_t) kBlobBytes);
    expect_refused(ergo::mxfp4_expert_up_launch(blob.p, kBad, kFf, x.p, y.p, nullptr), "mxfp4_expert_up_launch(hidden 48)");
    expect_refused(ergo::mxfp4_expert_down_launch(blob.p, kBad, kFf, y.p, z.p, nullptr),
                   "mxfp4_expert_down_launch(hidden 48)");
    expect_refused(ergo::mxfp4_expert_down_launch(blob.p, kHidden, kBad, y.p, z.p, nullptr),
                   "mxfp4_expert_down_launch(ff 48)");
    expect_refused(ergo::expert_forward_launch(blob.p, kBad, kFf, x.p, norm.p, kEps, z.p, ws.p, nullptr),
                   "expert_forward_launch(hidden 48)");
    expect_refused(ergo::expert_forward_launch(blob.p, kHidden, kBad, x.p, norm.p, kEps, z.p, ws.p, nullptr),
                   "expert_forward_launch(ff 48)");
}

/// The documented size bounds and zero counts: each refused before anything is launched.
void test_bound_refusals() {
    constexpr int kWide = 8224;  // one block past the 8192 floats the MXFP4 kernels hold in shared memory
    Dev<float> x((size_t) kFf), y((size_t) kFf), z((size_t) kHidden), w((size_t) kHidden);
    Dev<int32_t> idx(64);
    Dev<uint8_t> blob((size_t) kBlobBytes);
    expect_refused(ergo::router_topk_launch(x.p, w.p, 1, 1025, 8, 1.0f, idx.p, y.p, nullptr), "router n_expert 1025");
    expect_refused(ergo::router_topk_launch(x.p, w.p, 1, 64, 33, 1.0f, idx.p, y.p, nullptr), "router top_k 33");
    expect_refused(ergo::router_topk_launch(x.p, w.p, 0, 64, 8, 1.0f, idx.p, y.p, nullptr), "router n_tokens 0");
    expect_refused(ergo::mxfp4_expert_up_launch(blob.p, kWide, kFf, x.p, y.p, nullptr), "up hidden 8224");
    expect_refused(ergo::mxfp4_expert_down_launch(blob.p, kHidden, kWide, y.p, z.p, nullptr), "down ff 8224");
    expect_refused(ergo::rms_norm_launch(x.p, w.p, 0, kHidden, kEps, z.p, nullptr), "rms_norm n_rows 0");
    expect_refused(ergo::residual_gate_launch(x.p, y.p, w.p, 0, z.p, nullptr), "residual_gate n 0");
}

}  // namespace

int main() {
    test_rms_norm();
    test_residual_gate();
    test_route();
    test_route_ties();
    test_route_short();
    test_route_neg_inf();
    test_route_near_tie();
    test_route_fine();
    test_expert_forward();
    test_null_refusals();
    test_geometry_refusals();
    test_bound_refusals();
    if (g_fail) {
        std::printf("ergo_ops_gpu_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ergo_ops_gpu_test: all ok\n");
    return 0;
}
