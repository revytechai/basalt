// src/models/ergo/kernels/ops_gpu_test.cu - Amazon Ergo (2823) CUDA kernels (kernels/ops.cu) against the CPU reference
// of src/models/ergo/ref_ops.hpp: every launcher on the same seeded inputs as the ref:: op it mirrors, the router's tie
// rule and its row shorter than top_k, one routed expert on the testdata blob, and each launcher's geometry refusals.
// A failure prints where and exits nonzero; the last line is "ergo_ops_gpu_test: all ok".
#include "models/ergo/kernels/ops.cuh"
#include "models/ergo/kernels/spec_target.cuh"

#include "models/ergo/ref_ops.hpp"
#include "models/ergo/ref_verify.hpp"
#include "models/ergo/q2.hpp"
#include "models/ergo/q2_fixtures.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ergo = basalt::models::ergo;
namespace ref = basalt::models::ergo::ref;
namespace spec = basalt::spec;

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

/// rms_norm at one width against ref::rms_norm: rows of seeded values within kRelTol.
void check_rms_norm(int width) {
    constexpr int kRows = 3;
    std::mt19937 gen(kSeed + (unsigned) width);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x((size_t) kRows * width), w((size_t) width);
    for (float& v : x) v = dist(gen);
    for (float& v : w) v = dist(gen);
    Dev<float> d_x(x.size()), d_w(w.size()), d_out(x.size());
    d_x.put(x.data(), x.size());
    d_w.put(w.data(), w.size());
    check(ergo::rms_norm_launch(d_x.p, d_w.p, kRows, width, kEps, d_out.p, nullptr), "rms_norm_launch");
    std::vector<float> got(x.size()), want((size_t) width);
    d_out.get(got.data(), got.size());
    for (int r = 0; r < kRows; ++r) {
        ref::rms_norm(&x[(size_t) r * width], w.data(), width, kEps, want.data());
        for (int i = 0; i < width; ++i)
            expect(within_rel(got[(size_t) r * width + i], want[(size_t) i]), where("rms_norm", r * width + i));
    }
}

/// Widths below, between and at multiples of the 256-thread block, and the model's 4096.
void test_rms_norm() {
    for (const int width : {1, 100, 300, 4096}) check_rms_norm(width);
}

/// The device E2M1 table: 16 up rows of one block each, row c holding code c in all 32 values at scale 2^0, against
/// the literal OCP MX values.  x = +1/32 gives y[c] = relu^2 of the code, x = -1/32 that of its negation, so every
/// code shows up in one of the two runs, exactly (each product and sum is exact in float).
void test_e2m1_codes_device() {
    constexpr float kWant[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    constexpr int kCodes = 16;
    constexpr uint8_t kUnitScale = 127;   // E8M0 2^(127 - 127)
    std::vector<uint8_t> host((size_t) kCodes * ref::kBlockBytes);
    for (int c = 0; c < kCodes; ++c) {
        uint8_t* blk = &host[(size_t) c * ref::kBlockBytes];
        blk[0] = kUnitScale;
        for (int j = 0; j < ref::kBlock / 2; ++j) blk[1 + j] = (uint8_t) (c | (c << 4));
    }
    Dev<uint8_t> d_blob(host.size());
    d_blob.put(host.data(), host.size());
    Dev<float> d_x((size_t) ref::kBlock), d_y((size_t) kCodes);
    for (const float sign : {1.0f, -1.0f}) {
        const std::vector<float> x((size_t) ref::kBlock, sign / (float) ref::kBlock);
        d_x.put(x.data(), x.size());
        check(ergo::mxfp4_expert_up_launch(d_blob.p, ref::kBlock, kCodes, d_x.p, d_y.p, nullptr), "e2m1 up launch");
        std::vector<float> y((size_t) kCodes);
        d_y.get(y.data(), y.size());
        for (int c = 0; c < kCodes; ++c) {
            const float v = sign * kWant[c] > 0.0f ? sign * kWant[c] : 0.0f;
            expect(y[(size_t) c] == v * v, where(sign > 0 ? "device e2m1 (+x)" : "device e2m1 (-x)", c));
        }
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

/// Random fine-grained logits (no grid) at the largest geometry the launcher takes (1024 experts, top 32, the dynamic
/// shared memory at its largest), each odd expert sharing its neighbour's logit with a 2^-40 bias that a double sum
/// keeps and a float sum loses.  The pairs share a sigmoid, so this pins the double sum; test_route_sigmoid_tie pins
/// the double sigmoid.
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

/// Two different logits whose float sigmoids are equal but whose double sigmoids differ, with a zero bias: only the
/// double sigmoid orders them, so the higher logit (expert 1) must be picked first, as ref::route picks it.
void test_route_sigmoid_tie() {
    constexpr int kExperts = 2, kTop = 2;
    auto sig_f = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    auto sig_d = [](float v) { return 1.0 / (1.0 + std::exp(-(double) v)); };
    constexpr int kSearchSteps = 1 << 20;   // floats tried above 1.0 (a pair turns up within a few steps)
    float lo = 1.0f;
    int step = 0;
    for (; step < kSearchSteps; ++step, lo = std::nextafter(lo, 2.0f)) {
        const float hi = std::nextafter(lo, 2.0f);
        if (sig_f(lo) == sig_f(hi) && sig_d(lo) < sig_d(hi)) break;
    }
    expect(step < kSearchSteps, "route sigmoid tie: a float-equal, double-distinct pair exists");
    const std::vector<float> logits = {lo, std::nextafter(lo, 2.0f)};
    const std::vector<float> bias((size_t) kExperts, 0.0f);
    check_route(logits, bias, 1, kExperts, kTop, std::sqrt(8.0f), "route sigmoid tie");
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
    Dev<float> ws((size_t) ergo::expert_workspace_floats(kWide, kWide));   // big enough: the refusal is the geometry's
    expect_refused(ergo::expert_forward_launch(blob.p, kWide, kFf, x.p, w.p, kEps, z.p, ws.p, nullptr),
                   "expert_forward hidden 8224");
    expect_refused(ergo::expert_forward_launch(blob.p, kHidden, kWide, x.p, w.p, kEps, z.p, ws.p, nullptr),
                   "expert_forward ff 8224");
}

/// bf16_matvec_launch at one geometry against ref::bf16_matvec on seeded BF16 weights and inputs.  Left in float, a
/// row must land within kRelTol of the reference relative to the sum of |w * x| (a float sum of n_in terms against a
/// double one: the bound scales with the terms, not with a result that may cancel to near zero); rounded, within one
/// BF16 ulp of the reference rounded, or within that same term-scaled bound plus one BF16 ulp (a row that cancels to
/// near zero has a BF16 ulp below the float accumulation error).
void check_bf16_matvec(int n_out, int n_in, bool round_bf16) {
    std::mt19937 gen(kSeed + (unsigned) n_out * 7u + (unsigned) n_in);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> w((size_t) n_out * (size_t) n_in);
    std::vector<float> x((size_t) n_in);
    for (uint16_t& v : w) {
        const float f = dist(gen) * 0.05f;
        uint32_t u;
        std::memcpy(&u, &f, sizeof u);
        v = (uint16_t) (u >> 16);
    }
    for (float& v : x) v = dist(gen);
    Dev<uint16_t> d_w(w.size());
    Dev<float> d_x(x.size()), d_out((size_t) n_out);
    d_w.put(w.data(), w.size());
    d_x.put(x.data(), x.size());
    check(ergo::bf16_matvec_launch(d_w.p, n_out, n_in, d_x.p, round_bf16, d_out.p, nullptr), "bf16_matvec_launch");
    check(cudaDeviceSynchronize(), "bf16_matvec sync");
    std::vector<float> got((size_t) n_out);
    std::vector<double> want((size_t) n_out);
    d_out.get(got.data(), got.size());
    ref::bf16_matvec(w.data(), n_out, n_in, x.data(), want.data());
    int exact = 0, unrounded = 0;
    const std::string tag = "bf16_matvec " + std::to_string(n_out) + "x" + std::to_string(n_in) + (round_bf16 ? " bf16" : " f32");
    for (int r = 0; r < n_out; ++r) {
        const double g = got[(size_t) r];
        double mag = 0.0;   // the sum of |w * x| over the row: the scale of the float accumulation error
        for (int c = 0; c < n_in; ++c)
            mag += std::fabs((double) ref::bf16_to_float(w[(size_t) r * (size_t) n_in + (size_t) c]) * (double) x[(size_t) c]);
        const double d = std::fabs(g - want[(size_t) r]);
        uint32_t bits;
        std::memcpy(&bits, &got[(size_t) r], sizeof bits);
        if (bits & 0xFFFFu) ++unrounded;
        if (round_bf16) {
            const double wr = ref::bf16_round(want[(size_t) r]);
            const double u = ulps(g, wr, kBf16MantBits);
            if (u == 0.0) ++exact;
            // a row that cancels to near zero has a BF16 ulp below the float error: there the term-scaled bound plus
            // one BF16 ulp of the result (none for a result of exactly zero) is the test
            const double one_ulp = wr == 0.0 ? 0.0 : std::ldexp(1.0, std::ilogb(std::fabs(wr)) - (kBf16MantBits - 1));
            expect(u <= kUlpTol || d <= kRelTol * mag + kAbsTol + one_ulp,
                   where(tag.c_str(), r) + " is " + num(u) + " BF16 ulps out");
            expect((bits & 0xFFFFu) == 0, where(tag.c_str(), r) + " is not a BF16 value: round_bf16 was not applied");
        } else {
            if (d == 0.0) ++exact;
            expect(d <= kRelTol * mag + kAbsTol, where(tag.c_str(), r) + " is off by " + num(d) + " (terms " + num(mag) + ")");
        }
    }
    // left in float, most rows of a seeded sum have low bits set: a kernel that rounds anyway is caught here
    if (!round_bf16) expect(2 * unrounded > n_out, tag + ": only " + std::to_string(unrounded) + " rows unrounded");
    std::printf("%s: %d of %d rows exact\n", tag.c_str(), exact, n_out);
}

/// The geometries the layer uses, scaled down where the full one is slow on the host: the router (256 of 8192, in
/// float), a qkv-like block, a short row that is not a multiple of 32, and the dense ffn_down's 32768-wide rows.
void test_bf16_matvec() {
    check_bf16_matvec(256, 8192, false);
    check_bf16_matvec(320, 8192, true);
    check_bf16_matvec(7, 50, true);
    check_bf16_matvec(7, 50, false);
    check_bf16_matvec(64, 32768, true);
    check_bf16_matvec(64, 32768, false);
    check_bf16_matvec(9, 64, true);   // one row past a whole block of warps
    Dev<uint16_t> w(64);
    Dev<float> x(64), out(64);
    expect_refused(ergo::bf16_matvec_launch(nullptr, 8, 8, x.p, true, out.p, nullptr), "bf16_matvec_launch(null w)");
    expect_refused(ergo::bf16_matvec_launch(w.p, 8, 8, nullptr, true, out.p, nullptr), "bf16_matvec_launch(null x)");
    expect_refused(ergo::bf16_matvec_launch(w.p, 8, 8, x.p, true, nullptr, nullptr), "bf16_matvec_launch(null out)");
    expect_refused(ergo::bf16_matvec_launch(w.p, 0, 8, x.p, true, out.p, nullptr), "bf16_matvec_launch(0 rows)");
    expect_refused(ergo::bf16_matvec_launch(w.p, 8, 0, x.p, true, out.p, nullptr), "bf16_matvec_launch(0 columns)");
    expect_refused(ergo::bf16_matvec_launch(w.p, 1, INT_MAX, x.p, true, out.p, nullptr), "bf16_matvec_launch(INT_MAX columns)");
    expect_refused(ergo::bf16_matvec_launch(w.p, INT_MAX, 8, x.p, true, out.p, nullptr), "bf16_matvec_launch(INT_MAX rows)");
    // the first row count whose grid sum overflows with 8 warps a block (ops.cu's kWarps): INT_MAX - 6 + 7 > INT_MAX
    expect_refused(ergo::bf16_matvec_launch(w.p, INT_MAX - 6, 8, x.p, true, out.p, nullptr), "bf16_matvec_launch(INT_MAX - 6 rows)");
}

/// moe_branch_launch against ref::moe_branch on a seeded MoE of n experts, top k, the golden expert geometry (hidden
/// 64, ff 96) and a shared expert of 128: the same picks in the same order, the weights and every output within one
/// BF16 ulp on these seeded inputs (the device sums the weighted experts in float, the reference in double).
void check_moe_branch(int kExperts, int kTopK) {
    constexpr int kSharedFf = 128;
    constexpr uint64_t kStride = 8192;   // the pack's 4096-aligned blob stride for 6528 bytes
    std::mt19937 gen(kSeed + 77u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255), scale(118, 124);
    auto bf16_of = [](float f) { uint32_t u; std::memcpy(&u, &f, sizeof u); return (uint16_t) (u >> 16); };
    std::vector<uint8_t> blobs((size_t) (kStride * kExperts), 0);
    for (int e = 0; e < kExperts; ++e)
        for (int b = 0; b < kBlobBytes / ref::kBlockBytes; ++b) {
            uint8_t* blk = blobs.data() + (size_t) e * kStride + (size_t) b * ref::kBlockBytes;
            blk[0] = (uint8_t) scale(gen);
            for (int j = 1; j < ref::kBlockBytes; ++j) blk[j] = (uint8_t) byte(gen);
        }
    std::vector<uint16_t> gate((size_t) kExperts * kHidden), up((size_t) kSharedFf * kHidden), down((size_t) kHidden * kSharedFf);
    for (uint16_t& v : gate) v = bf16_of(dist(gen) * 0.3f);
    for (uint16_t& v : up) v = bf16_of(dist(gen) * 0.2f);
    for (uint16_t& v : down) v = bf16_of(dist(gen) * 0.2f);
    std::vector<float> bias((size_t) kExperts), norm((size_t) kExperts * kHidden), shn((size_t) kHidden), x((size_t) kHidden);
    for (float& v : bias) v = dist(gen) * 0.01f;
    for (float& v : norm) v = 1.0f + dist(gen) * 0.5f;
    for (float& v : shn) v = 1.0f + dist(gen) * 0.5f;
    for (float& v : x) v = ref::bf16_round(dist(gen) * 2.0f);
    ref::MoeWeights hm;
    hm.hidden = kHidden; hm.ff = kFf; hm.shared_ff = kSharedFf; hm.n_expert = kExperts; hm.top_k = kTopK;
    hm.scaling = std::sqrt(8.0); hm.eps = kEps;
    hm.gate = gate.data(); hm.bias = bias.data(); hm.blobs = blobs.data(); hm.blob_stride = kStride;
    hm.out_norm = norm.data(); hm.up_sh = up.data(); hm.down_sh = down.data(); hm.sh_norm = shn.data();
    Dev<uint16_t> d_gate(gate.size()), d_up(up.size()), d_down(down.size());
    Dev<uint8_t> d_blobs(blobs.size());
    Dev<float> d_bias(bias.size()), d_norm(norm.size()), d_shn(shn.size()), d_x(x.size()), d_out((size_t) kHidden);
    d_gate.put(gate.data(), gate.size()); d_up.put(up.data(), up.size()); d_down.put(down.data(), down.size());
    d_blobs.put(blobs.data(), blobs.size()); d_bias.put(bias.data(), bias.size()); d_norm.put(norm.data(), norm.size());
    d_shn.put(shn.data(), shn.size()); d_x.put(x.data(), x.size());
    ergo::MoeDevice dm;
    dm.hidden = kHidden; dm.ff = kFf; dm.shared_ff = kSharedFf; dm.n_expert = kExperts; dm.top_k = kTopK;
    dm.scaling = (float) std::sqrt(8.0); dm.eps = kEps;
    dm.gate = d_gate.p; dm.bias = d_bias.p; dm.blobs = d_blobs.p; dm.blob_stride = kStride;
    dm.out_norm = d_norm.p; dm.up_sh = d_up.p; dm.down_sh = d_down.p; dm.sh_norm = d_shn.p;
    Dev<float> d_ws((size_t) ergo::moe_workspace_floats(dm));
    std::vector<int32_t> gi_v((size_t) kTopK, -7);
    std::vector<float> gw_v((size_t) kTopK, 0.0f);
    int32_t* gi = gi_v.data();
    float* gw = gw_v.data();
    check(ergo::moe_branch_launch(dm, d_x.p, d_out.p, d_ws.p, gi, gw, nullptr), "moe_branch_launch");
    check(cudaDeviceSynchronize(), "moe_branch sync");
    std::vector<float> got((size_t) kHidden), want((size_t) kHidden);
    d_out.get(got.data(), got.size());
    std::vector<int> wi_v((size_t) kTopK);
    std::vector<float> ww_v((size_t) kTopK);
    int* wi = wi_v.data();
    float* ww = ww_v.data();
    ref::moe_branch(hm, x.data(), want.data(), wi, ww);
    const int picks = kTopK < kExperts ? kTopK : kExperts;
    for (int k = 0; k < picks; ++k) {
        expect(gi[k] == wi[k], where("moe_branch pick", k) + " is expert " + std::to_string(gi[k]) + ", want " + std::to_string(wi[k]));
        expect(ulps(gw[k], ww[k], kBf16MantBits) <= kUlpTol, where("moe_branch weight", k));
    }
    int exact = 0;
    for (int i = 0; i < kHidden; ++i) {
        const double u = ulps(got[(size_t) i], want[(size_t) i], kBf16MantBits);
        if (u == 0.0) ++exact;
        expect(u <= kUlpTol, where("moe_branch", i) + " is " + num(u) + " BF16 ulps out");
    }
    std::printf("moe_branch %d experts top %d: first pick %d, %d of %d outputs exact\n", kExperts, kTopK, gi[0], exact, kHidden);
    if (kTopK > kExperts) return;
    // every refusal is made before anything runs: the picks keep their sentinel
    auto refused_untouched = [&](const ergo::MoeDevice& md, const float* xx, float* ws, int32_t* pi, float* pw, const std::string& what) {
        gi[0] = -7;
        expect_refused(ergo::moe_branch_launch(md, xx, d_out.p, ws, pi, pw, nullptr), what.c_str());
        expect(gi[0] == -7, what + " leaves the picks untouched");
    };
    refused_untouched(dm, nullptr, d_ws.p, gi, gw, "moe_branch_launch(null x)");
    refused_untouched(dm, d_x.p, nullptr, gi, gw, "moe_branch_launch(null workspace)");
    refused_untouched(dm, d_x.p, d_ws.p, nullptr, gw, "moe_branch_launch(null idx)");
    refused_untouched(dm, d_x.p, d_ws.p, gi, nullptr, "moe_branch_launch(null weight)");
    ergo::MoeDevice bad = dm;
    bad.top_k = 33;   // router_topk_launch's bound is 32
    refused_untouched(bad, d_x.p, d_ws.p, gi, gw, "moe_branch_launch(top_k 33)");
    // each geometry refused before anything runs: the picks keep their sentinel
    for (const int sff : {INT_MAX, -1}) {
        bad = dm;
        bad.shared_ff = sff;
        refused_untouched(bad, d_x.p, d_ws.p, gi, gw, "moe_branch_launch(shared_ff " + std::to_string(sff) + ")");
    }
    bad = dm;
    bad.hidden = kHidden + 1;
    refused_untouched(bad, d_x.p, d_ws.p, gi, gw, "moe_branch_launch(hidden 65)");
    bad = dm;
    bad.n_expert = 1025;   // router_topk_launch's bound is 1024
    refused_untouched(bad, d_x.p, d_ws.p, gi, gw, "moe_branch_launch(1025 experts)");
    bad = dm;
    bad.blob_stride = kBlobBytes - 1;   // shorter than one blob
    refused_untouched(bad, d_x.p, d_ws.p, gi, gw, "moe_branch_launch(short stride)");
}

/// 6 experts with top 3, and 2 experts with top 3 (every expert picked, the rest of the picks unwritten).
void test_moe_branch() {
    check_moe_branch(6, 3);
    check_moe_branch(2, 3);
}

/// attention_decode_launch against ref::attention_decode on seeded BF16 q and caches: Ergo's head layout scaled down
/// (8 query heads over 2 KV heads, head_dim 128), global and windowed, short and long caches; every output within one
/// BF16 ulp.
void check_attention_decode(int n_pos, int window) {
    constexpr int kHeads = 8, kKv = 2, kHd = 128;
    std::mt19937 gen(kSeed + 13u * (unsigned) n_pos + (unsigned) (window + 1));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q((size_t) kHeads * kHd), k((size_t) n_pos * kKv * kHd), v(k.size());
    // q and k are multiples of 1/8 within +-2: every product and partial sum of a score is exact in float, so the
    // device's scores round exactly as the reference's, whatever the summation order
    std::uniform_int_distribution<int> eighth(-16, 16);
    for (float& x : q) x = (float) eighth(gen) / 8.0f;
    for (float& x : k) x = (float) eighth(gen) / 8.0f;
    for (float& x : v) x = ref::bf16_round(dist(gen));
    Dev<float> dq(q.size()), dk(k.size()), dv(v.size()), dout(q.size()), ws((size_t) kHeads * (size_t) n_pos);
    dq.put(q.data(), q.size()); dk.put(k.data(), k.size()); dv.put(v.data(), v.size());
    const double scale = 1.0 / std::sqrt((double) kHd);
    const ergo::AttnDecodeShape ds{kHeads, kKv, kHd, n_pos, window, (float) scale};
    check(ergo::attention_decode_launch(ds, dq.p, dk.p, dv.p, dout.p, ws.p, nullptr), "attention_decode_launch");
    check(cudaDeviceSynchronize(), "attention_decode sync");
    std::vector<float> got(q.size()), want(q.size());
    dout.get(got.data(), got.size());
    ref::attention_decode(ref::AttnShape{kHeads, kKv, kHd, n_pos, window, scale}, q.data(), k.data(), v.data(), want.data());
    int exact = 0;
    const std::string tag = "attention_decode pos " + std::to_string(n_pos) + " window " + std::to_string(window);
    for (size_t i = 0; i < got.size(); ++i) {
        const double u = ulps(got[i], want[i], kBf16MantBits);
        if (u == 0.0) ++exact;
        expect(u <= kUlpTol, where(tag.c_str(), (int) i) + " is " + num(u) + " BF16 ulps out");
    }
    std::printf("%s: %d of %zu outputs exact\n", tag.c_str(), exact, got.size());
}

void test_attention_decode() {
    check_attention_decode(1, 0);
    check_attention_decode(37, 0);
    check_attention_decode(300, 0);
    check_attention_decode(300, 128);
    check_attention_decode(5, 5);     // the window edges: exactly the cache, one position, past the cache
    check_attention_decode(5, 1);
    check_attention_decode(5, 100);
    Dev<float> a(1024), ws(1024);
    expect_refused(ergo::attention_decode_launch({8, 2, 128, 1, 0, 1.0f}, nullptr, a.p, a.p, a.p, ws.p, nullptr), "attention_decode_launch(null q)");
    expect_refused(ergo::attention_decode_launch({8, 3, 128, 1, 0, 1.0f}, a.p, a.p, a.p, a.p, ws.p, nullptr), "attention_decode_launch(3 kv heads of 8)");
    expect_refused(ergo::attention_decode_launch({8, 2, 128, 0, 0, 1.0f}, a.p, a.p, a.p, a.p, ws.p, nullptr), "attention_decode_launch(0 positions)");
}

uint16_t bf16_truncate(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return (uint16_t) (u >> 16);
}

/// The share of outputs that must match the reference exactly (not just within an ulp), in percent; every run so
/// far is 100%, so a rounding regression that leaves everything one ulp off fails here.
constexpr int kMinExactPct = 90;

void expect_mostly_exact(int exact, size_t total, const std::string& tag) {
    std::printf("%s: %d of %zu exact\n", tag.c_str(), exact, total);
    expect((size_t) exact * 100 >= total * kMinExactPct, tag + ": under " + std::to_string(kMinExactPct) + "% exact");
}

/// Every value within one BF16 ulp of the reference, counting the exact ones.
int expect_ulps(const std::vector<float>& got, const std::vector<float>& want, const std::string& tag) {
    int exact = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double u = ulps(got[i], want[i], kBf16MantBits);
        if (u == 0.0) ++exact;
        expect(u <= kUlpTol, where(tag.c_str(), (int) i) + " is " + num(u) + " BF16 ulps out");
    }
    return exact;
}

/// rope_launch against ref::rope on seeded BF16 rows, at positions from 0 to past 2^16 and two bases.
void test_rope() {
    constexpr int kRows = 6, kHd = 128;
    std::mt19937 gen(kSeed + 5u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (const double theta : {10000.0, 1000000.0})
        for (const int pos : {0, 1, 7, 1000, 100000}) {
            std::vector<float> v((size_t) kRows * kHd), want, got(v.size());
            for (float& x : v) x = ref::bf16_round(dist(gen));
            want = v;
            ref::rope(want.data(), kRows, kHd, pos, theta);
            Dev<float> d(v.size());
            d.put(v.data(), v.size());
            check(ergo::rope_launch(d.p, kRows, kHd, pos, theta, nullptr), "rope_launch");
            d.get(got.data(), got.size());
            const std::string tag = "rope pos " + std::to_string(pos) + " theta " + num(theta);
            const int exact = expect_ulps(got, want, tag);
            expect_mostly_exact(exact, got.size(), tag);   // pos 100000: a float-angle regression shows first
        }
    Dev<float> d(16);
    expect_refused(ergo::rope_launch(nullptr, 1, 16, 0, 1e4, nullptr), "rope_launch(null v)");
    expect_refused(ergo::rope_launch(d.p, 1, 15, 0, 1e4, nullptr), "rope_launch(odd head_dim)");
    expect_refused(ergo::rope_launch(d.p, 0, 16, 0, 1e4, nullptr), "rope_launch(0 rows)");
    expect_refused(ergo::rope_launch(d.p, INT_MAX, 1 << 20, 0, 1e4, nullptr), "rope_launch(grid past INT_MAX blocks)");
}

/// attention_branch_launch against ref::attention_branch over decode steps 0..7 of a seeded branch (hidden 64, 4 query
/// heads over 2 KV heads of 16), a global and a local (window 3) layer.  Each step compares the output and the new
/// cache rows, then copies the reference's cache rows into the device caches, so every step starts from the same state.
void check_attention_branch(int window, bool rope) {
    constexpr int kH = 64, kNh = 4, kNkv = 2, kHd = 16, kSteps = 8;
    constexpr double kTheta = 1e6;   // not the default, so a dropped theta fails
    constexpr int kNq = kNh * kHd, kNk = kNkv * kHd;
    std::mt19937 gen(kSeed + 11u + (unsigned) window + (rope ? 100u : 0u));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> qkv((size_t) (kNq + 2 * kNk) * kH), wo((size_t) kH * kNq);
    for (uint16_t& w : qkv) w = bf16_truncate(dist(gen) * 0.25f);
    for (uint16_t& w : wo) w = bf16_truncate(dist(gen) * 0.25f);
    std::vector<float> qn((size_t) kHd), kn((size_t) kHd);
    for (float& w : qn) w = 1.0f + dist(gen) * 0.5f;
    for (float& w : kn) w = 1.0f + dist(gen) * 0.5f;
    ref::AttnWeights ha;
    ha.hidden = kH; ha.n_heads = kNh; ha.n_kv = kNkv; ha.head_dim = kHd; ha.window = window; ha.rope = rope; ha.eps = kEps; ha.theta = kTheta;
    ha.qkv = qkv.data(); ha.q_norm = qn.data(); ha.k_norm = kn.data(); ha.wo = wo.data();
    Dev<uint16_t> d_qkv(qkv.size()), d_wo(wo.size());
    Dev<float> d_qn(qn.size()), d_kn(kn.size()), d_x((size_t) kH), d_out((size_t) kH);
    Dev<float> d_kc((size_t) kSteps * kNk), d_vc((size_t) kSteps * kNk);
    d_qkv.put(qkv.data(), qkv.size()); d_wo.put(wo.data(), wo.size());
    d_qn.put(qn.data(), qn.size()); d_kn.put(kn.data(), kn.size());
    ergo::AttnDevice da;
    da.hidden = kH; da.n_heads = kNh; da.n_kv = kNkv; da.head_dim = kHd; da.window = window; da.rope = rope; da.n_pos = kSteps; da.eps = kEps; da.theta = kTheta;
    da.qkv = d_qkv.p; da.q_norm = d_qn.p; da.k_norm = d_kn.p; da.wo = d_wo.p;
    Dev<float> d_ws((size_t) ergo::attention_branch_workspace_floats(da));
    std::vector<float> kc((size_t) kSteps * kNk), vc(kc.size()), x((size_t) kH), want((size_t) kH), got((size_t) kH);
    std::vector<float> gk((size_t) kNk), gv((size_t) kNk);
    int exact = 0;
    for (int pos = 0; pos < kSteps; ++pos) {
        for (float& v : x) v = ref::bf16_round(dist(gen) * 2.0f);
        d_x.put(x.data(), x.size());
        check(ergo::attention_branch_launch(da, d_x.p, d_kc.p, d_vc.p, pos, d_out.p, d_ws.p, nullptr), "attention_branch_launch");
        d_out.get(got.data(), got.size());
        check(cudaMemcpy(gk.data(), d_kc.p + (size_t) pos * kNk, sizeof(float) * kNk, cudaMemcpyDeviceToHost), "k row");
        check(cudaMemcpy(gv.data(), d_vc.p + (size_t) pos * kNk, sizeof(float) * kNk, cudaMemcpyDeviceToHost), "v row");
        ref::attention_branch(ha, x.data(), kc.data(), vc.data(), pos, want.data());
        const std::string tag = "attention_branch window " + std::to_string(window) + (rope ? " rope" : "") + " pos " + std::to_string(pos);
        exact += expect_ulps(got, want, tag);
        expect_ulps(gk, std::vector<float>(kc.begin() + (ptrdiff_t) pos * kNk, kc.begin() + (ptrdiff_t) (pos + 1) * kNk), tag + " k row");
        expect_ulps(gv, std::vector<float>(vc.begin() + (ptrdiff_t) pos * kNk, vc.begin() + (ptrdiff_t) (pos + 1) * kNk), tag + " v row");
        check(cudaMemcpy(d_kc.p + (size_t) pos * kNk, kc.data() + (size_t) pos * kNk, sizeof(float) * kNk, cudaMemcpyHostToDevice), "k sync");
        check(cudaMemcpy(d_vc.p + (size_t) pos * kNk, vc.data() + (size_t) pos * kNk, sizeof(float) * kNk, cudaMemcpyHostToDevice), "v sync");
    }
    expect_mostly_exact(exact, (size_t) kH * kSteps,
                        "attention_branch window " + std::to_string(window) + " rope " + std::to_string((int) rope));
    expect_refused(ergo::attention_branch_launch(da, nullptr, d_kc.p, d_vc.p, 0, d_out.p, d_ws.p, nullptr), "attention_branch_launch(null x)");
    expect_refused(ergo::attention_branch_launch(da, d_x.p, d_kc.p, d_vc.p, -1, d_out.p, d_ws.p, nullptr), "attention_branch_launch(pos -1)");
    expect_refused(ergo::attention_branch_launch(da, d_x.p, d_kc.p, d_vc.p, kSteps, d_out.p, d_ws.p, nullptr), "attention_branch_launch(pos n_pos)");
    expect_refused(ergo::attention_branch_launch(da, d_x.p, d_kc.p, d_vc.p, INT_MAX, d_out.p, d_ws.p, nullptr), "attention_branch_launch(pos INT_MAX)");
    ergo::AttnDevice bad = da;
    bad.n_kv = 3;
    expect_refused(ergo::attention_branch_launch(bad, d_x.p, d_kc.p, d_vc.p, 0, d_out.p, d_ws.p, nullptr), "attention_branch_launch(3 kv heads of 4)");
    bad = da;
    bad.head_dim = 15;
    expect_refused(ergo::attention_branch_launch(bad, d_x.p, d_kc.p, d_vc.p, 0, d_out.p, d_ws.p, nullptr), "attention_branch_launch(odd head_dim)");
    bad = da;
    bad.n_heads = 65536; bad.n_kv = 1; bad.head_dim = 65536;
    expect_refused(ergo::attention_branch_launch(bad, d_x.p, d_kc.p, d_vc.p, 0, d_out.p, d_ws.p, nullptr), "attention_branch_launch(qkv width past INT_MAX)");
}

void test_attention_branch() {
    check_attention_branch(0, false);   // Ergo global layer
    check_attention_branch(3, true);    // Ergo local layer
    check_attention_branch(0, true);    // rope and window are independent
    check_attention_branch(3, false);
}

/// dense_ffn_launch against ref::dense_ffn on seeded BF16 weights: the tiny geometry and a wider one.
void check_dense_ffn(int hidden, int dense_ff) {
    std::mt19937 gen(kSeed + 3u * (unsigned) dense_ff);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> up((size_t) dense_ff * hidden), down((size_t) hidden * dense_ff);
    for (uint16_t& w : up) w = bf16_truncate(dist(gen) * 0.1f);
    for (uint16_t& w : down) w = bf16_truncate(dist(gen) * 0.1f);
    std::vector<float> x((size_t) hidden), want((size_t) hidden), got((size_t) hidden);
    for (float& v : x) v = ref::bf16_round(dist(gen) * 2.0f);
    Dev<uint16_t> d_up(up.size()), d_down(down.size());
    Dev<float> d_x(x.size()), d_out(x.size()), d_ws((size_t) dense_ff);
    d_up.put(up.data(), up.size()); d_down.put(down.data(), down.size()); d_x.put(x.data(), x.size());
    check(ergo::dense_ffn_launch(d_up.p, d_down.p, hidden, dense_ff, d_x.p, d_out.p, d_ws.p, nullptr), "dense_ffn_launch");
    d_out.get(got.data(), got.size());
    ref::dense_ffn(up.data(), down.data(), hidden, dense_ff, x.data(), want.data());
    const std::string tag = "dense_ffn " + std::to_string(hidden) + "x" + std::to_string(dense_ff);
    expect_mostly_exact(expect_ulps(got, want, tag), got.size(), tag);
}

void test_dense_ffn() {
    check_dense_ffn(64, 256);
    check_dense_ffn(512, 4096);
    Dev<uint16_t> w(64);
    Dev<float> a(64);
    expect_refused(ergo::dense_ffn_launch(nullptr, w.p, 8, 8, a.p, a.p, a.p, nullptr), "dense_ffn_launch(null up)");
    expect_refused(ergo::dense_ffn_launch(w.p, w.p, 8, 0, a.p, a.p, a.p, nullptr), "dense_ffn_launch(0 dense_ff)");
    expect_refused(ergo::dense_ffn_launch(w.p, w.p, 8, 8, a.p, a.p, nullptr, nullptr), "dense_ffn_launch(null workspace)");
}


/// Device buffers for a seeded layer, freed together.
struct DevPool {
    std::vector<void*> ptrs;
    DevPool() = default;
    DevPool(const DevPool&) = delete;
    DevPool& operator=(const DevPool&) = delete;
    ~DevPool() {
        for (void* p : ptrs) cudaFree(p);
    }
    template <class T>
    T* put(const std::vector<T>& v) {
        void* p = nullptr;
        check(cudaMalloc(&p, sizeof(T) * v.size()), "cudaMalloc");
        ptrs.push_back(p);
        check(cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice), "cudaMemcpy host to device");
        return static_cast<T*>(p);
    }
};

/// The layer test's geometry: hidden 64 (the golden expert's), 4 query heads over 2 KV heads of 16.
constexpr int kLNh = 4, kLNkv = 2, kLHd = 16, kLSteps = 6, kLDenseFf = 256, kLExperts = 16, kLTopK = 4,
              kLSharedFf = 128;
constexpr uint64_t kLStride = 8192;
constexpr double kLTheta = 1e6;   // not the default, so a dropped theta fails
const double kLScaling = std::sqrt(8.0);   // Ergo's routed scaling, the same on both sides
enum LayerNormIdx { kAttnNorm, kAttnPostNorm, kAttnGate, kFfnNorm, kFfnPostNorm, kFfnGate, kNormCount };

/// A seeded layer, host vectors with ref::LayerWeights and ergo::LayerDevice pointing at them and at their copies.
struct SeededLayer {
    std::vector<float> norm[kNormCount], qn, kn, bias, out_norm, shn;
    std::vector<uint16_t> qkv, wo, up, down, gate, up_sh, down_sh;
    std::vector<uint8_t> blobs;
    ref::LayerWeights hl;
    ergo::LayerDevice dl;
};

std::vector<uint16_t> seeded_bf16(std::mt19937& gen, size_t n, float scale) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> v(n);
    for (uint16_t& w : v) w = bf16_truncate(dist(gen) * scale);
    return v;
}

std::vector<float> seeded_floats(std::mt19937& gen, size_t n, float centre, float spread) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (float& f : v) f = centre + dist(gen) * spread;
    return v;
}

void seed_attention(SeededLayer& s, std::mt19937& gen, DevPool& pool, int window) {
    const int nq = kLNh * kLHd, nk = kLNkv * kLHd;
    s.qkv = seeded_bf16(gen, (size_t) (nq + 2 * nk) * kHidden, 0.25f);
    s.wo = seeded_bf16(gen, (size_t) kHidden * nq, 0.25f);
    s.qn = seeded_floats(gen, kLHd, 1.0f, 0.5f);
    s.kn = seeded_floats(gen, kLHd, 1.0f, 0.5f);
    ref::AttnWeights& ha = s.hl.attn;
    ha.hidden = kHidden; ha.n_heads = kLNh; ha.n_kv = kLNkv; ha.head_dim = kLHd; ha.window = window;
    ha.rope = window > 0; ha.eps = kEps; ha.theta = kLTheta;
    ha.qkv = s.qkv.data(); ha.wo = s.wo.data(); ha.q_norm = s.qn.data(); ha.k_norm = s.kn.data();
    ergo::AttnDevice& da = s.dl.attn;
    da.hidden = kHidden; da.n_heads = kLNh; da.n_kv = kLNkv; da.head_dim = kLHd; da.window = window;
    da.rope = window > 0; da.n_pos = kLSteps; da.eps = kEps; da.theta = kLTheta;
    da.qkv = pool.put(s.qkv); da.wo = pool.put(s.wo); da.q_norm = pool.put(s.qn); da.k_norm = pool.put(s.kn);
}

void seed_moe(SeededLayer& s, std::mt19937& gen, DevPool& pool) {
    std::uniform_int_distribution<int> byte(0, 255), scale(118, 124);
    s.blobs.assign((size_t) (kLStride * kLExperts), 0);
    for (int e = 0; e < kLExperts; ++e)
        for (int b = 0; b < kBlobBytes / ref::kBlockBytes; ++b) {
            uint8_t* blk = s.blobs.data() + (size_t) e * kLStride + (size_t) b * ref::kBlockBytes;
            blk[0] = (uint8_t) scale(gen);
            for (int j = 1; j < ref::kBlockBytes; ++j) blk[j] = (uint8_t) byte(gen);
        }
    s.gate = seeded_bf16(gen, (size_t) kLExperts * kHidden, 0.3f);
    s.up_sh = seeded_bf16(gen, (size_t) kLSharedFf * kHidden, 0.2f);
    s.down_sh = seeded_bf16(gen, (size_t) kHidden * kLSharedFf, 0.2f);
    s.bias = seeded_floats(gen, kLExperts, 0.0f, 0.01f);
    s.out_norm = seeded_floats(gen, (size_t) kLExperts * kHidden, 1.0f, 0.5f);
    s.shn = seeded_floats(gen, kHidden, 1.0f, 0.5f);
    ref::MoeWeights& hm = s.hl.moe;
    hm.hidden = kHidden; hm.ff = kFf; hm.shared_ff = kLSharedFf; hm.n_expert = kLExperts; hm.top_k = kLTopK;
    hm.scaling = kLScaling; hm.eps = kEps;
    hm.gate = s.gate.data(); hm.bias = s.bias.data(); hm.blobs = s.blobs.data(); hm.blob_stride = kLStride;
    hm.out_norm = s.out_norm.data(); hm.up_sh = s.up_sh.data(); hm.down_sh = s.down_sh.data(); hm.sh_norm = s.shn.data();
    ergo::MoeDevice& dm = s.dl.moe;
    dm.hidden = kHidden; dm.ff = kFf; dm.shared_ff = kLSharedFf; dm.n_expert = kLExperts; dm.top_k = kLTopK;
    dm.scaling = (float) kLScaling; dm.eps = kEps;
    dm.gate = pool.put(s.gate); dm.bias = pool.put(s.bias); dm.blobs = pool.put(s.blobs); dm.blob_stride = kLStride;
    dm.out_norm = pool.put(s.out_norm); dm.up_sh = pool.put(s.up_sh); dm.down_sh = pool.put(s.down_sh);
    dm.sh_norm = pool.put(s.shn);
}

/// A seeded layer: a dense one (FFN of kLDenseFf) or an MoE one, with the attention of window (RoPE when local).
void seed_layer(SeededLayer& s, std::mt19937& gen, DevPool& pool, bool dense, int window) {
    for (std::vector<float>& v : s.norm) v = seeded_floats(gen, kHidden, 1.0f, 0.5f);
    for (int g : {kAttnGate, kFfnGate}) s.norm[g] = seeded_floats(gen, kHidden, 0.0f, 2.0f);   // the gates' logits
    s.hl.hidden = kHidden; s.hl.eps = kEps;
    s.hl.norms = {s.norm[kAttnNorm].data(), s.norm[kAttnPostNorm].data(), s.norm[kAttnGate].data(),
                  s.norm[kFfnNorm].data(), s.norm[kFfnPostNorm].data(), s.norm[kFfnGate].data()};
    s.dl.hidden = kHidden; s.dl.eps = kEps;
    s.dl.attn_norm = pool.put(s.norm[kAttnNorm]); s.dl.attn_post_norm = pool.put(s.norm[kAttnPostNorm]);
    s.dl.attn_gate = pool.put(s.norm[kAttnGate]); s.dl.ffn_norm = pool.put(s.norm[kFfnNorm]);
    s.dl.ffn_post_norm = pool.put(s.norm[kFfnPostNorm]); s.dl.ffn_gate = pool.put(s.norm[kFfnGate]);
    seed_attention(s, gen, pool, window);
    if (dense) {
        s.up = seeded_bf16(gen, (size_t) kLDenseFf * kHidden, 0.1f);
        s.down = seeded_bf16(gen, (size_t) kHidden * kLDenseFf, 0.1f);
        s.hl.dense_ff = s.dl.dense_ff = kLDenseFf;
        s.hl.up = s.up.data(); s.hl.down = s.down.data();
        s.dl.up = pool.put(s.up); s.dl.down = pool.put(s.down);
    } else {
        seed_moe(s, gen, pool);
    }
}

/// One layer's caches on both sides; after each step the reference's new rows are copied to the device so the next
/// step starts equal.
struct LayerCaches {
    std::vector<float> k, v;
    Dev<float> dk, dv;
    LayerCaches() : k((size_t) kLSteps * kLNkv * kLHd), v(k.size()), dk(k.size()), dv(k.size()) {}
    void sync_row(int pos) {
        const size_t nk = (size_t) kLNkv * kLHd, at = (size_t) pos * nk;
        check(cudaMemcpy(dk.p + at, k.data() + at, sizeof(float) * nk, cudaMemcpyHostToDevice), "k sync");
        check(cudaMemcpy(dv.p + at, v.data() + at, sizeof(float) * nk, cudaMemcpyHostToDevice), "v sync");
    }
};

/// The largest distance, in BF16 ulps, between got and want, after expect_ulps holds each within kUlpTol.
double max_ulps(const std::vector<float>& got, const std::vector<float>& want, const std::string& tag) {
    expect_ulps(got, want, tag);
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) m = std::fmax(m, ulps(got[i], want[i], kBf16MantBits));
    return m;
}

/// One refused layer_step_launch: cudaErrorInvalidValue, and h on the device still bit-identical to what it was.
struct LayerRefusal {
    float* h;
    const std::vector<float>& h0;
    void operator()(cudaError_t e, const char* what) const {
        expect_refused(e, what);
        std::vector<float> after(h0.size());
        check(cudaMemcpy(after.data(), h, sizeof(float) * after.size(), cudaMemcpyDeviceToHost), "h after refusal");
        expect(std::memcmp(after.data(), h0.data(), sizeof(float) * after.size()) == 0, std::string(what) + ": h changed");
    }
};

/// Every input layer_valid checks, each broken alone, on a known h that must come back untouched.
void check_layer_refusals(const SeededLayer& l0, const SeededLayer& l1, LayerCaches& c0, LayerCaches& c1, float* h,
                          const ergo::DeviceSpan& ws, const ergo::MoePicks& picks) {
    std::vector<float> h0((size_t) kHidden);
    for (int i = 0; i < kHidden; ++i) h0[(size_t) i] = 0.25f * (float) (i % 7) - 0.5f;
    check(cudaMemcpy(h, h0.data(), sizeof(float) * h0.size(), cudaMemcpyHostToDevice), "h0");
    const LayerRefusal refused{h, h0};
    const ergo::DeviceSpan short_ws{ws.p, ergo::layer_workspace_floats(l1.dl) - 1};
    expect_refused(ergo::layer_step_launch(l1.dl, nullptr, c1.dk.p, c1.dv.p, 0, ws, picks, nullptr), "layer_step_launch(null h)");
    refused(ergo::layer_step_launch(l1.dl, h, nullptr, c1.dv.p, 0, ws, picks, nullptr), "layer_step_launch(null k_cache)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, nullptr, 0, ws, picks, nullptr), "layer_step_launch(null v_cache)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, {nullptr, ws.floats}, picks, nullptr), "layer_step_launch(null workspace)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, short_ws, picks, nullptr), "layer_step_launch(workspace one short)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, -1, ws, picks, nullptr), "layer_step_launch(pos -1)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, kLSteps, ws, picks, nullptr), "layer_step_launch(pos n_pos)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, ws, {}, nullptr), "layer_step_launch(MoE without picks)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, ws, {picks.idx, nullptr, picks.capacity}, nullptr), "layer_step_launch(MoE, null pick weights)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, ws, {nullptr, picks.weight, picks.capacity}, nullptr), "layer_step_launch(MoE, null pick indices)");
    refused(ergo::layer_step_launch(l1.dl, h, c1.dk.p, c1.dv.p, 0, ws, {picks.idx, picks.weight, kLTopK - 1}, nullptr), "layer_step_launch(MoE, picks one short)");
    const auto broken = [&](const SeededLayer& l, LayerCaches& c, const ergo::MoePicks& p, void (*edit)(ergo::LayerDevice&),
                            const char* what) {
        ergo::LayerDevice bad = l.dl;
        edit(bad);
        refused(ergo::layer_step_launch(bad, h, c.dk.p, c.dv.p, 0, ws, p, nullptr), what);
    };
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.hidden = 0; }, "layer_step_launch(hidden 0)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.attn.hidden = kHidden / 2; }, "layer_step_launch(attention hidden mismatch)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.dense_ff = -1; }, "layer_step_launch(dense_ff -1)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.up = nullptr; }, "layer_step_launch(dense, null up)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.down = nullptr; }, "layer_step_launch(dense, null down)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.attn_norm = nullptr; }, "layer_step_launch(null attn_norm)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.attn_post_norm = nullptr; }, "layer_step_launch(null attn_post_norm)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.attn_gate = nullptr; }, "layer_step_launch(null attn_gate)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.ffn_norm = nullptr; }, "layer_step_launch(null ffn_norm)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.ffn_post_norm = nullptr; }, "layer_step_launch(null ffn_post_norm)");
    broken(l0, c0, {}, [](ergo::LayerDevice& d) { d.ffn_gate = nullptr; }, "layer_step_launch(null ffn_gate)");
    broken(l1, c1, picks, [](ergo::LayerDevice& d) { d.moe.hidden = kHidden / 2; }, "layer_step_launch(MoE hidden mismatch)");
}

/// layer_step_launch against ref::layer_step over kLSteps decode steps of a dense, global layer 0 and an MoE, local
/// layer 1 (window 3, RoPE), on a fresh residual stream each step.  Each layer is checked on equal inputs (layer 1
/// gets the reference's layer 0 output), and the same step also runs end to end on the device (layer 0 into layer 1,
/// its own caches, no resync) against the reference's chain.  The residual stream is float on both sides (the device
/// norms and gates in float, the reference's in double), so it is held to kUlpTol BF16 ulps, not to exactness.
void test_layer_step() {
    std::mt19937 gen(kSeed + 501u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    DevPool pool;
    SeededLayer l0, l1;
    seed_layer(l0, gen, pool, true, 0);
    seed_layer(l1, gen, pool, false, 3);
    LayerCaches c0, c1, e0, e1;   // e0, e1: the device's own caches for the end-to-end chain
    const int64_t ws = std::max(ergo::layer_workspace_floats(l0.dl), ergo::layer_workspace_floats(l1.dl));
    Dev<float> d_h((size_t) kHidden), d_e((size_t) kHidden), d_ws((size_t) ws);
    const ergo::DeviceSpan wsp{d_ws.p, ws};
    std::vector<float> h((size_t) kHidden), want(h.size()), got(h.size()), chain(h.size());
    std::vector<int> wi((size_t) kLTopK);
    std::vector<float> ww((size_t) kLTopK), gw((size_t) kLTopK), ew((size_t) kLTopK);
    std::vector<int32_t> gi((size_t) kLTopK, -7), ei((size_t) kLTopK, -7);
    double worst0 = 0.0, worst1 = 0.0, worst_chain = 0.0;
    for (int pos = 0; pos < kLSteps; ++pos) {
        for (float& v : h) v = dist(gen) * 2.0f;
        const std::string tag = "layer_step pos " + std::to_string(pos);
        want = h;
        d_h.put(h.data(), h.size());
        d_e.put(h.data(), h.size());
        check(ergo::layer_step_launch(l0.dl, d_h.p, c0.dk.p, c0.dv.p, pos, wsp, {}, nullptr), "layer_step_launch 0");
        check(ergo::layer_step_launch(l0.dl, d_e.p, e0.dk.p, e0.dv.p, pos, wsp, {}, nullptr), "layer_step_launch e0");
        ref::layer_step(l0.hl, want.data(), c0.k.data(), c0.v.data(), pos, nullptr, nullptr);
        d_h.get(got.data(), got.size());
        worst0 = std::fmax(worst0, max_ulps(got, want, tag + " layer 0"));
        d_h.put(want.data(), want.size());
        c0.sync_row(pos);
        check(ergo::layer_step_launch(l1.dl, d_h.p, c1.dk.p, c1.dv.p, pos, wsp, {gi.data(), gw.data(), kLTopK}, nullptr),
              "layer_step_launch 1");
        check(ergo::layer_step_launch(l1.dl, d_e.p, e1.dk.p, e1.dv.p, pos, wsp, {ei.data(), ew.data(), kLTopK}, nullptr),
              "layer_step_launch e1");
        ref::layer_step(l1.hl, want.data(), c1.k.data(), c1.v.data(), pos, wi.data(), ww.data());
        d_h.get(got.data(), got.size());
        d_e.get(chain.data(), chain.size());
        for (int k = 0; k < kLTopK; ++k)
            expect(gi[(size_t) k] == wi[(size_t) k] && ei[(size_t) k] == wi[(size_t) k], where((tag + " layer 1 pick").c_str(), k));
        worst1 = std::fmax(worst1, max_ulps(got, want, tag + " layer 1"));
        worst_chain = std::fmax(worst_chain, max_ulps(chain, want, tag + " end to end"));
        c1.sync_row(pos);
    }
    std::printf("layer_step: dense layer 0 worst %s ulps, MoE layer 1 worst %s, end to end worst %s over %d steps\n",
                num(worst0).c_str(), num(worst1).c_str(), num(worst_chain).c_str(), kLSteps);
    check_layer_refusals(l0, l1, c0, c1, d_h.p, wsp, {gi.data(), gw.data(), kLTopK});
}


/// The decode head's test geometry: hidden 64, an odd vocabulary past one argmax block's stride.
constexpr int kHVocab = 4099;

/// embed_launch against ref::embed: the first, a middle and the last token, bit-exact (a BF16 widening), and refusals.
void test_embed() {
    std::mt19937 gen(kSeed + 601u);
    const std::vector<uint16_t> embd = seeded_bf16(gen, (size_t) kHVocab * kHidden, 1.0f);
    Dev<uint16_t> d_embd(embd.size());
    d_embd.put(embd.data(), embd.size());
    Dev<float> d_h((size_t) kHidden);
    std::vector<float> got((size_t) kHidden), want((size_t) kHidden);
    for (const int id : {0, 7, kHVocab - 1}) {
        check(ergo::embed_launch(d_embd.p, kHidden, kHVocab, id, d_h.p, nullptr), "embed_launch");
        d_h.get(got.data(), got.size());
        ref::embed(embd.data(), kHidden, id, want.data());
        expect(std::memcmp(got.data(), want.data(), sizeof(float) * got.size()) == 0, "embed id " + std::to_string(id));
    }
    // several blocks and a ragged tail, with a sentinel past the end that must stay put
    constexpr int kWide = 256 * 2 + 3;   // ops.cu's kThreads (256) times two plus a ragged tail
    const std::vector<uint16_t> wide = seeded_bf16(gen, (size_t) 4 * kWide, 1.0f);
    Dev<uint16_t> d_wide(wide.size());
    d_wide.put(wide.data(), wide.size());
    std::vector<float> wgot((size_t) kWide + 1, 12345.0f), wwant((size_t) kWide);
    Dev<float> d_wh(wgot.size());
    d_wh.put(wgot.data(), wgot.size());
    check(ergo::embed_launch(d_wide.p, kWide, 4, 3, d_wh.p, nullptr), "embed_launch wide");
    d_wh.get(wgot.data(), wgot.size());
    ref::embed(wide.data(), kWide, 3, wwant.data());
    expect(std::memcmp(wgot.data(), wwant.data(), sizeof(float) * kWide) == 0, "embed hidden 515");
    expect(wgot[(size_t) kWide] == 12345.0f, "embed hidden 515: the sentinel past the row is untouched");
    expect_refused(ergo::embed_launch(d_embd.p, kHidden, kHVocab, -1, d_h.p, nullptr), "embed_launch(id -1)");
    expect_refused(ergo::embed_launch(d_embd.p, kHidden, kHVocab, kHVocab, d_h.p, nullptr), "embed_launch(id vocab)");
    expect_refused(ergo::embed_launch(nullptr, kHidden, kHVocab, 0, d_h.p, nullptr), "embed_launch(null embd)");
    expect_refused(ergo::embed_launch(d_embd.p, kHidden, kHVocab, 0, nullptr, nullptr), "embed_launch(null h)");
    expect_refused(ergo::embed_launch(d_embd.p, 0, kHVocab, 0, d_h.p, nullptr), "embed_launch(hidden 0)");
}

/// argmax_launch on v, read back.
int device_argmax(const std::vector<float>& v) {
    Dev<float> d_v(v.size());
    Dev<int32_t> d_out(1);
    d_v.put(v.data(), v.size());
    check(ergo::argmax_launch(d_v.p, (int) v.size(), d_out.p, nullptr), "argmax_launch");
    int32_t got = -7;
    d_out.get(&got, 1);
    return got;
}

/// argmax_launch on crafted vectors against ref::argmax: ties inside a thread's stride and across threads, NaNs,
/// all NaN, one value, the winner last.
void test_argmax() {
    const float nan = std::nanf("");
    std::vector<float> big((size_t) 5000, -1.0f);
    big.back() = 3.0f;
    std::vector<float> ties((size_t) 3000, 0.0f);
    ties[1500] = ties[2500] = 0.5f;   // two threads' strides: the reduction must keep the lower index
    constexpr int kA = ergo::kArgmaxThreads;
    std::vector<float> lanes((size_t) 2 * kA, -2.0f);
    lanes[kA - 1] = lanes[3] = 9.0f;          // two lanes of the first stride
    std::vector<float> lanes_rev((size_t) 2 * kA, -2.0f);
    lanes_rev[kA + 3] = lanes_rev[kA - 1] = 9.0f;   // thread 3's second element against thread kA-1's first
    const std::vector<std::vector<float>> cases = {
        {1.0f}, {2.0f, 2.0f, 1.0f}, {nan, 1.0f, 3.0f, 3.0f}, {nan, nan}, {-INFINITY, -5.0f}, big, ties, lanes, lanes_rev};
    for (size_t c = 0; c < cases.size(); ++c) {
        const int got = device_argmax(cases[c]), want = ref::argmax(cases[c].data(), (int) cases[c].size());
        expect(got == want, "argmax case " + std::to_string(c) + " is " + std::to_string(got) + ", want " + std::to_string(want));
    }
    expect(ref::argmax(cases[3].data(), 2) == -1, "ref argmax all NaN");
    expect(ref::argmax(ties.data(), (int) ties.size()) == 1500, "ref argmax tie goes to the lower index");
    expect(device_argmax(ties) == 1500 && device_argmax(lanes) == 3 && device_argmax(lanes_rev) == kA - 1, "device argmax ties");
    Dev<float> d_v(4);
    Dev<int32_t> d_out(1);
    expect_refused(ergo::argmax_launch(nullptr, 4, d_out.p, nullptr), "argmax_launch(null v)");
    expect_refused(ergo::argmax_launch(d_v.p, 4, nullptr, nullptr), "argmax_launch(null out)");
    expect_refused(ergo::argmax_launch(d_v.p, 0, d_out.p, nullptr), "argmax_launch(n 0)");
    expect_refused(ergo::argmax_launch(d_v.p, INT_MAX, d_out.p, nullptr), "argmax_launch(n INT_MAX)");
    expect_refused(ergo::argmax_launch(d_v.p, INT_MAX - ergo::kArgmaxThreads + 1, d_out.p, nullptr), "argmax_launch(n one past the bound)");
}

/// lm_head_launch against ref::lm_head on a seeded head (hidden 64, vocab 4099): every logit within kUlpTol BF16
/// ulps (the device sums in float, the reference in double), and greedy picks the same token on the device logits
/// as the reference's argmax of them.
void test_lm_head() {
    std::mt19937 gen(kSeed + 602u);
    const std::vector<uint16_t> out_w = seeded_bf16(gen, (size_t) kHVocab * kHidden, 0.2f);
    const std::vector<float> norm_w = seeded_floats(gen, kHidden, 1.0f, 0.5f), h = seeded_floats(gen, kHidden, 0.0f, 3.0f);
    Dev<uint16_t> d_w(out_w.size());
    Dev<float> d_n(norm_w.size()), d_h(h.size()), d_logits((size_t) kHVocab), d_ws((size_t) kHidden);
    Dev<int32_t> d_pick(1);
    d_w.put(out_w.data(), out_w.size()); d_n.put(norm_w.data(), norm_w.size()); d_h.put(h.data(), h.size());
    ergo::HeadDevice hd;
    hd.hidden = kHidden; hd.vocab = kHVocab; hd.eps = kEps; hd.out_w = d_w.p; hd.norm_w = d_n.p;
    const ergo::DeviceSpan ws{d_ws.p, ergo::head_workspace_floats(hd)};
    check(ergo::lm_head_launch(hd, d_h.p, d_logits.p, ws, nullptr), "lm_head_launch");
    check(ergo::argmax_launch(d_logits.p, kHVocab, d_pick.p, nullptr), "argmax_launch logits");
    std::vector<float> got((size_t) kHVocab), want((size_t) kHVocab);
    d_logits.get(got.data(), got.size());
    int32_t pick = -7;
    d_pick.get(&pick, 1);
    ref::lm_head(out_w.data(), norm_w.data(), kHidden, kHVocab, kEps, h.data(), want.data());
    expect_ulps(got, want, "lm_head");
    expect(pick == ref::argmax(got.data(), kHVocab), "greedy pick on the device logits");
    expect(pick == ref::argmax(want.data(), kHVocab), "greedy pick matches the reference's logits");
    std::printf("lm_head vocab %d: greedy pick %d (reference %d)\n", kHVocab, pick, ref::argmax(want.data(), kHVocab));
    expect_refused(ergo::lm_head_launch(hd, nullptr, d_logits.p, ws, nullptr), "lm_head_launch(null h)");
    expect_refused(ergo::lm_head_launch(hd, d_h.p, nullptr, ws, nullptr), "lm_head_launch(null logits)");
    expect_refused(ergo::lm_head_launch(hd, d_h.p, d_logits.p, {d_ws.p, kHidden - 1}, nullptr), "lm_head_launch(workspace one short)");
    ergo::HeadDevice bad = hd;
    bad.norm_w = nullptr;
    expect_refused(ergo::lm_head_launch(bad, d_h.p, d_logits.p, ws, nullptr), "lm_head_launch(null norm)");
    bad = hd;
    bad.vocab = 0;
    expect_refused(ergo::lm_head_launch(bad, d_h.p, d_logits.p, ws, nullptr), "lm_head_launch(vocab 0)");
}

/// KvCache: layer slices are contiguous and disjoint, out-of-range layers and unset caches give null, and the
/// size helper refuses non-positive counts and int64 overflow.
void test_kv_cache() {
    constexpr int kLayers = 3, kPos = 5, kRow = 32;
    const int64_t n = ergo::kv_cache_floats(kLayers, kPos, kRow);
    expect(n == (int64_t) kLayers * kPos * kRow, "kv_cache_floats");
    expect(ergo::kv_cache_floats(0, kPos, kRow) == 0 && ergo::kv_cache_floats(kLayers, -1, kRow) == 0, "kv_cache_floats refuses");
    expect(ergo::kv_cache_floats(INT_MAX, INT_MAX, INT_MAX) == 0, "kv_cache_floats overflow");
    std::vector<float> k((size_t) n), v((size_t) n);
    const ergo::KvCache c{k.data(), v.data(), kLayers, kPos, kRow};
    for (int l = 0; l < kLayers; ++l) {
        expect(ergo::kv_layer_k(c, l) == k.data() + (size_t) l * kPos * kRow, "kv_layer_k " + std::to_string(l));
        expect(ergo::kv_layer_v(c, l) == v.data() + (size_t) l * kPos * kRow, "kv_layer_v " + std::to_string(l));
    }
    expect(ergo::kv_layer_k(c, kLayers - 1) + (size_t) kPos * kRow == k.data() + n, "last layer ends at the cache end");
    expect(!ergo::kv_layer_k(c, -1) && !ergo::kv_layer_k(c, kLayers) && !ergo::kv_layer_v(c, kLayers), "out-of-range layer");
    expect(!ergo::kv_layer_k(ergo::KvCache{}, 0) && !ergo::kv_layer_v(ergo::KvCache{}, 0), "unset cache");
    const ergo::KvCache no_rows{k.data(), v.data(), kLayers, 0, kRow};
    expect(!ergo::kv_layer_k(no_rows, 0) && ergo::kv_layer_offset(no_rows, 0) == -1, "a cache of 0 positions");
    const ergo::KvCache huge{k.data(), v.data(), INT_MAX, INT_MAX, INT_MAX};
    expect(ergo::kv_layer_offset(huge, 1) == -1 && !ergo::kv_layer_v(huge, 1), "a cache past int64");
}


/// Every input decode_step_launch checks, each broken alone; nothing may be launched, so the sentinel logits and
/// pick, the KV caches and the workspace must all come back untouched.
void check_decode_refusals(const ergo::ModelDevice& m, const ergo::DeviceSpan& ws, const ergo::MoePicks& picks,
                           float* logits, int32_t* pick) {
    const std::vector<float> sentinel((size_t) m.vocab, 7.5f);
    check(cudaMemcpy(logits, sentinel.data(), sizeof(float) * sentinel.size(), cudaMemcpyHostToDevice), "sentinel");
    const int32_t pick0 = -3;
    check(cudaMemcpy(pick, &pick0, sizeof pick0, cudaMemcpyHostToDevice), "sentinel pick");
    const size_t kv_floats = (size_t) m.kv.n_layers * (size_t) m.kv.n_pos * (size_t) m.kv.row_floats;
    const auto snapshot = [&]() {
        std::vector<float> s(2 * kv_floats + (size_t) ws.floats);
        check(cudaMemcpy(s.data(), m.kv.k, sizeof(float) * kv_floats, cudaMemcpyDeviceToHost), "snapshot k");
        check(cudaMemcpy(s.data() + kv_floats, m.kv.v, sizeof(float) * kv_floats, cudaMemcpyDeviceToHost), "snapshot v");
        check(cudaMemcpy(s.data() + 2 * kv_floats, ws.p, sizeof(float) * (size_t) ws.floats, cudaMemcpyDeviceToHost),
              "snapshot ws");
        return s;
    };
    const std::vector<float> state0 = snapshot();
    const auto refused = [&](const ergo::ModelDevice& mm, int token, int pos, const ergo::DeviceSpan& w, const char* what) {
        expect_refused(ergo::decode_step_launch(mm, token, pos, w, picks, logits, pick, nullptr), what);
    };
    refused(m, -1, 0, ws, "decode_step_launch(token -1)");
    refused(m, m.vocab, 0, ws, "decode_step_launch(token vocab)");
    refused(m, 0, -1, ws, "decode_step_launch(pos -1)");
    refused(m, 0, m.kv.n_pos, ws, "decode_step_launch(pos n_pos)");
    refused(m, 0, 0, {ws.p, ws.floats - 1}, "decode_step_launch(workspace one short)");
    refused(m, 0, 0, {nullptr, ws.floats}, "decode_step_launch(null workspace)");
    expect_refused(ergo::decode_step_launch(m, 0, 0, ws, picks, nullptr, pick, nullptr), "decode_step_launch(null logits)");
    expect_refused(ergo::decode_step_launch(m, 0, 0, ws, picks, logits, nullptr, nullptr), "decode_step_launch(null pick)");
    const auto broken = [&](void (*edit)(ergo::ModelDevice&), const char* what) {
        ergo::ModelDevice bad = m;
        edit(bad);
        refused(bad, 0, 0, ws, what);
    };
    broken([](ergo::ModelDevice& d) { d.kv.n_layers = d.n_layers - 1; }, "decode_step_launch(kv layers mismatch)");
    broken([](ergo::ModelDevice& d) { d.kv.row_floats += 1; }, "decode_step_launch(kv rows mismatch)");
    broken([](ergo::ModelDevice& d) { d.kv.k = nullptr; }, "decode_step_launch(null kv k)");
    broken([](ergo::ModelDevice& d) { d.head.vocab -= 1; }, "decode_step_launch(head vocab mismatch)");
    broken([](ergo::ModelDevice& d) { d.layers = nullptr; }, "decode_step_launch(null layers)");
    broken([](ergo::ModelDevice& d) { d.embd = nullptr; }, "decode_step_launch(null embd)");
    broken([](ergo::ModelDevice& d) { d.kv.v = nullptr; }, "decode_step_launch(null kv v)");
    broken([](ergo::ModelDevice& d) { d.head.hidden -= 1; }, "decode_step_launch(head hidden mismatch)");
    // the head is the last launch: a head lm_head_launch would refuse must be refused before the layers write
    broken([](ergo::ModelDevice& d) { d.head.out_w = nullptr; }, "decode_step_launch(null head weight)");
    broken([](ergo::ModelDevice& d) { d.head.norm_w = nullptr; }, "decode_step_launch(null head norm)");
    // model and head agree, so only the matvec grid limit in head_valid can refuse this before the layers run
    broken([](ergo::ModelDevice& d) { d.vocab = INT_MAX; d.head.vocab = INT_MAX; }, "decode_step_launch(head vocab past the matvec grid)");
    broken([](ergo::ModelDevice& d) { d.n_layers = 0; d.kv.n_layers = 0; }, "decode_step_launch(0 layers)");
    broken([](ergo::ModelDevice& d) { d.kv.n_pos = INT_MAX; d.kv.row_floats = INT_MAX; }, "decode_step_launch(kv past int64)");
    expect_refused(ergo::decode_step_launch(m, 0, 0, ws, {picks.idx, picks.weight, picks.capacity - 1}, logits, pick, nullptr),
                   "decode_step_launch(picks one short)");
    // the last layer alone disagreeing with the model: a check that stops at the first layer misses these
    std::vector<ergo::LayerDevice> copy(m.layers, m.layers + m.n_layers);
    const auto last_broken = [&](void (*edit)(ergo::LayerDevice&), const char* what) {
        std::vector<ergo::LayerDevice> c = copy;
        edit(c.back());
        ergo::ModelDevice bad = m;
        bad.layers = c.data();
        refused(bad, 0, 0, ws, what);
    };
    last_broken([](ergo::LayerDevice& L) { L.hidden -= 1; }, "decode_step_launch(last layer hidden)");
    last_broken([](ergo::LayerDevice& L) { L.attn.n_pos -= 1; }, "decode_step_launch(last layer n_pos)");
    last_broken([](ergo::LayerDevice& L) { L.attn.n_kv *= 2; }, "decode_step_launch(last layer n_kv)");
    last_broken([](ergo::LayerDevice& L) { L.moe.hidden -= 1; }, "decode_step_launch(last layer moe hidden)");
    last_broken([](ergo::LayerDevice& L) { L.ffn_gate = nullptr; }, "decode_step_launch(last layer null ffn gate)");
    expect_refused(ergo::decode_step_launch(m, 0, 0, ws, {picks.idx, nullptr, picks.capacity}, logits, pick, nullptr),
                   "decode_step_launch(null pick weights)");
    check(cudaDeviceSynchronize(), "refusals sync");
    expect(snapshot() == state0, "decode_step refusals left the KV caches and the workspace untouched");
    std::vector<float> after((size_t) m.vocab);
    int32_t pick_after = 0;
    check(cudaMemcpy(after.data(), logits, sizeof(float) * after.size(), cudaMemcpyDeviceToHost), "after");
    check(cudaMemcpy(&pick_after, pick, sizeof pick_after, cudaMemcpyDeviceToHost), "pick after");
    expect(after == sentinel && pick_after == pick0, "decode_step refusals left logits and pick untouched");
}

/// The decode and verify tests' model, seeded on both sides: a dense layer, a local MoE layer and a global MoE layer,
/// the host weights (hm), the device weights and a KV cache of kLSteps rows (dm).  Not copyable: hm and dm point into it.
struct SeededModel {
    static constexpr int kLayers = 3;
    static constexpr int kRow = kLNkv * kLHd;
    DevPool pool;
    SeededLayer layers[kLayers];
    std::vector<uint16_t> embd, out_w;
    std::vector<float> out_norm;
    std::vector<ref::LayerWeights> hl;
    std::vector<ergo::LayerDevice> dl;
    ref::ModelWeights hm;
    Dev<float> d_k, d_v;
    ergo::ModelDevice dm;

    static size_t kv_floats() { return (size_t) ergo::kv_cache_floats(kLayers, kLSteps, kRow); }

    explicit SeededModel(unsigned seed) : d_k(kv_floats()), d_v(kv_floats()) {
        std::mt19937 gen(seed);
        seed_layer(layers[0], gen, pool, true, 0);
        seed_layer(layers[1], gen, pool, false, 3);
        seed_layer(layers[2], gen, pool, false, 0);
        embd = seeded_bf16(gen, (size_t) kHVocab * kHidden, 1.0f);
        out_w = seeded_bf16(gen, (size_t) kHVocab * kHidden, 0.2f);
        out_norm = seeded_floats(gen, kHidden, 1.0f, 0.5f);
        for (const SeededLayer& s : layers) {
            hl.push_back(s.hl);
            dl.push_back(s.dl);
        }
        hm = ref::ModelWeights{kHidden, kHVocab, kEps, embd.data(), hl.data(), kLayers, out_w.data(), out_norm.data()};
        dm.hidden = kHidden; dm.vocab = kHVocab; dm.embd = pool.put(embd); dm.layers = dl.data(); dm.n_layers = kLayers;
        dm.head = ergo::HeadDevice{kHidden, kHVocab, kEps, pool.put(out_w), pool.put(out_norm)};
        dm.kv = ergo::KvCache{d_k.p, d_v.p, kLayers, kLSteps, kRow};
    }
    SeededModel(const SeededModel&) = delete;
    SeededModel& operator=(const SeededModel&) = delete;
};

/// decode_step_launch against ref::decode_step on a seeded 3-layer model (a dense global layer, an MoE local layer
/// with RoPE, an MoE global layer; hidden 64, vocab 4099) over kLSteps greedy steps.  Each side keeps its own KV
/// caches for the whole run (no resync), and the next token is the device's pick fed to both: every logit within
/// kUlpTol BF16 ulps and the same pick at every step.
void test_decode_step() {
    SeededModel sm(kSeed + 701u);
    constexpr int kLayers = SeededModel::kLayers, kRow = SeededModel::kRow;
    const ref::ModelWeights& hm = sm.hm;
    ergo::ModelDevice& dm = sm.dm;
    std::vector<std::vector<float>> hk((size_t) kLayers, std::vector<float>((size_t) kLSteps * kRow)), hv = hk;
    std::vector<float*> kp, vp;
    for (int l = 0; l < kLayers; ++l) {
        kp.push_back(hk[(size_t) l].data());
        vp.push_back(hv[(size_t) l].data());
    }
    const int64_t ws_floats = ergo::decode_workspace_floats(dm);
    Dev<float> d_ws((size_t) ws_floats), d_logits((size_t) kHVocab);
    const ergo::DeviceSpan wsp{d_ws.p, ws_floats};
    Dev<int32_t> d_pick(1);
    std::vector<int32_t> gi((size_t) kLTopK);
    std::vector<float> gw((size_t) kLTopK), got((size_t) kHVocab), want((size_t) kHVocab);
    int token = 17;
    std::string seq;
    for (int pos = 0; pos < kLSteps; ++pos) {
        const std::string tag = "decode_step pos " + std::to_string(pos);
        check(ergo::decode_step_launch(dm, token, pos, wsp, {gi.data(), gw.data(), kLTopK}, d_logits.p, d_pick.p, nullptr), tag.c_str());
        int32_t pick = -7;
        d_logits.get(got.data(), got.size());
        d_pick.get(&pick, 1);
        const int want_pick = ref::decode_step(hm, token, pos, kp.data(), vp.data(), want.data());
        expect_ulps(got, want, tag);
        expect(pick == want_pick, tag + ": pick " + std::to_string(pick) + ", reference " + std::to_string(want_pick));
        token = pick;
        seq += " " + std::to_string(pick);
    }
    std::printf("decode_step: %d layers, %d greedy steps, picks%s\n", kLayers, kLSteps, seq.c_str());
    check_decode_refusals(dm, wsp, {gi.data(), gw.data(), kLTopK}, d_logits.p, d_pick.p);
}

/// The tokens of the verify test, cut into windows by each plan (an anchor and its drafts per window).
constexpr int kVerifyTokens[kLSteps] = {17, 301, 4098, 0, 55, 1024};
constexpr int kVerifyTaps[] = {0, 2};   // the dense first layer and the last layer
constexpr int kNVerifyTaps = 2;
constexpr int32_t kUntouched = -7;      // what a refused call must leave in every output

/// One verify window of the plan on the device, against ref::verify_window (the layer-by-layer reference) and
/// against ref::decode_step (n decode steps, seq_picks[pos + r]): the picks equal, the taps, the routed experts and the
/// KV rows written close to the reference's.
void check_verify_window(SeededModel& sm, std::vector<std::vector<float>>& hk, std::vector<std::vector<float>>& hv,
                         const std::vector<int>& seq_picks, int pos, int n, const std::string& tag) {
    constexpr int kLayers = SeededModel::kLayers, kRow = SeededModel::kRow;
    ref::WindowOut wref;
    std::vector<float*> kp, vp;
    for (int l = 0; l < kLayers; ++l) {
        kp.push_back(hk[(size_t) l].data());
        vp.push_back(hv[(size_t) l].data());
    }
    ref::verify_window(sm.hm, {kVerifyTokens + pos, n, pos, kVerifyTaps, kNVerifyTaps, kLTopK}, {kp.data(), vp.data()}, wref);
    int32_t tokens[kLSteps];
    for (int r = 0; r < n; ++r) tokens[r] = kVerifyTokens[pos + r];
    const int64_t ws_floats = ergo::verify_workspace_floats(sm.dm, n);
    Dev<float> d_ws((size_t) ws_floats), d_logits(kHVocab);
    Dev<int32_t> d_picks((size_t) n);
    std::vector<int32_t> gi((size_t) kLTopK), picks((size_t) n, kUntouched), moe((size_t) kLayers * n * kLTopK, kUntouched);
    std::vector<float> gw((size_t) kLTopK), taps((size_t) n * kNVerifyTaps * kHidden, 0.0f);
    ergo::VerifyOutput out;
    out.picks = picks.data(); out.tap_layers = kVerifyTaps; out.n_taps = kNVerifyTaps; out.taps = taps.data();
    out.moe_idx = moe.data(); out.top_k_cap = kLTopK;
    const ergo::VerifyWindow w{tokens, n, pos};
    check(ergo::verify_window_launch(sm.dm, w, {d_ws.p, ws_floats}, {gi.data(), gw.data(), kLTopK}, d_logits.p,
                                     d_picks.p, out, nullptr), tag.c_str());
    check(cudaDeviceSynchronize(), tag.c_str());
    for (int r = 0; r < n; ++r) {
        const std::string row = tag + " row " + std::to_string(r);
        expect(picks[(size_t) r] == wref.picks[(size_t) r], row + ": pick " + std::to_string(picks[(size_t) r]) +
               ", layer-by-layer reference " + std::to_string(wref.picks[(size_t) r]));
        expect(picks[(size_t) r] == seq_picks[(size_t) (pos + r)], row + ": pick " + std::to_string(picks[(size_t) r]) +
               ", decode_step reference " + std::to_string(seq_picks[(size_t) (pos + r)]));
    }
    expect_ulps(taps, wref.taps, tag + " taps");
    expect(std::any_of(taps.begin(), taps.end(), [](float f) { return f != 0.0f; }), tag + ": every tap is zero");
    expect(std::equal(moe.begin(), moe.end(), wref.moe_idx.begin()), tag + ": routed experts differ from the reference");
    for (int l = 0; l < kLayers; ++l) {   // a dense layer routes nothing, an MoE layer routes every row to experts
        const bool dense = sm.hm.layers[l].dense_ff > 0;
        for (int r = 0; r < n; ++r)
            expect((moe[((size_t) l * n + r) * kLTopK] == -1) == dense,
                   tag + " layer " + std::to_string(l) + " row " + std::to_string(r) + ": routed experts of a " +
                   (dense ? "dense" : "MoE") + " layer");
    }
    const size_t per_layer = (size_t) kLSteps * kRow;
    std::vector<float> gk(SeededModel::kv_floats()), gv(gk.size());
    sm.d_k.get(gk.data(), gk.size());
    sm.d_v.get(gv.data(), gv.size());
    for (int l = 0; l < kLayers; ++l) {
        const std::string lt = tag + " layer " + std::to_string(l);
        const auto cut = [&](const std::vector<float>& v) {
            return std::vector<float>(v.begin() + (ptrdiff_t) ((size_t) l * per_layer),
                                      v.begin() + (ptrdiff_t) ((size_t) l * per_layer + (size_t) (pos + n) * kRow));
        };
        const std::vector<float> rk(hk[(size_t) l].begin(), hk[(size_t) l].begin() + (ptrdiff_t) ((size_t) (pos + n) * kRow));
        const std::vector<float> rv(hv[(size_t) l].begin(), hv[(size_t) l].begin() + (ptrdiff_t) ((size_t) (pos + n) * kRow));
        expect_ulps(cut(gk), rk, lt + " k rows");
        expect_ulps(cut(gv), rv, lt + " v rows");
    }
}

/// The refusals of verify_window_launch: each input broken alone is refused with cudaErrorInvalidValue before the first
/// launch, so every output keeps its sentinel and the KV cache is not written.
void check_verify_refusals(SeededModel& sm) {
    constexpr int kN = 3, kLayers = SeededModel::kLayers;
    int32_t tokens[kN] = {kVerifyTokens[0], kVerifyTokens[1], kVerifyTokens[2]};
    const int64_t ws_floats = ergo::verify_workspace_floats(sm.dm, kN);
    Dev<float> d_ws((size_t) ws_floats), d_logits(kHVocab);
    Dev<int32_t> d_picks(kN);
    std::vector<int32_t> gi((size_t) kLTopK), moe((size_t) kLayers * kN * kLTopK, kUntouched);
    std::vector<float> gw((size_t) kLTopK), taps((size_t) kN * kNVerifyTaps * kHidden);
    const std::vector<float> zero(SeededModel::kv_floats(), 0.0f);
    sm.d_k.put(zero.data(), zero.size());
    sm.d_v.put(zero.data(), zero.size());
    // one call's inputs: the valid call, and each case below breaks one field of it
    struct Call {
        const char* what = "";
        const int32_t* tokens = nullptr;
        int n = kN, pos = 0;
        int64_t floats = 0;
        const int* tap_layers = kVerifyTaps;
        int n_taps = kNVerifyTaps;
        bool with_picks = true, with_moe = true, with_logits = true, with_d_picks = true, with_workspace = true;
        int top_k_cap = kLTopK;
    };
    auto refused = [&](const Call& c) {
        std::vector<int32_t> picks(kN, kUntouched);
        std::fill(taps.begin(), taps.end(), 0.0f);
        std::fill(moe.begin(), moe.end(), kUntouched);
        ergo::VerifyOutput out;
        out.picks = c.with_picks ? picks.data() : nullptr; out.tap_layers = c.tap_layers; out.n_taps = c.n_taps;
        out.taps = c.n_taps > 0 ? taps.data() : nullptr; out.moe_idx = c.with_moe ? moe.data() : nullptr;
        out.top_k_cap = c.top_k_cap;
        const std::string what = std::string("verify_window_launch(") + c.what + ")";
        expect_refused(ergo::verify_window_launch(sm.dm, {c.tokens, c.n, c.pos}, {c.with_workspace ? d_ws.p : nullptr, c.floats},
                                                  {gi.data(), gw.data(), kLTopK}, c.with_logits ? d_logits.p : nullptr,
                                                  c.with_d_picks ? d_picks.p : nullptr, out, nullptr),
                       what.c_str());
        expect(std::all_of(picks.begin(), picks.end(), [](int32_t p) { return p == kUntouched; }), what + ": a pick was written");
        expect(std::all_of(taps.begin(), taps.end(), [](float f) { return f == 0.0f; }), what + ": a tap was written");
        expect(std::all_of(moe.begin(), moe.end(), [](int32_t p) { return p == kUntouched; }), what + ": a routed expert was written");
        std::vector<float> k(zero.size()), v(zero.size());
        sm.d_k.get(k.data(), k.size());
        sm.d_v.get(v.data(), v.size());
        expect(k == zero && v == zero, what + ": the KV cache was written");
    };
    Call ok;
    ok.tokens = tokens;
    ok.floats = ws_floats;
    const auto broken = [&](const char* what) {
        Call c = ok;
        c.what = what;
        return c;
    };
    Call c = broken("no rows");
    c.n = 0;
    refused(c);
    c = broken("negative position");
    c.pos = -1;
    refused(c);
    c = broken("window past the cache");
    c.pos = kLSteps - kN + 1;
    refused(c);
    int32_t bad[kN] = {tokens[0], tokens[1], kHVocab};
    c = broken("token past the vocabulary");
    c.tokens = bad;
    refused(c);
    bad[2] = -1;
    c.what = "negative token";
    refused(c);
    c = broken("null tokens");
    c.tokens = nullptr;
    refused(c);
    c = broken("workspace one short");
    c.floats = ws_floats - 1;
    refused(c);
    c = broken("null picks");
    c.with_picks = false;
    refused(c);
    const int bad_layer[] = {0, kLayers}, neg_layer[] = {-1};
    c = broken("tap layer past the model");
    c.tap_layers = bad_layer;
    c.n_taps = 2;
    refused(c);
    c = broken("negative tap layer");
    c.tap_layers = neg_layer;
    c.n_taps = 1;
    refused(c);
    c = broken("taps without tap layers");
    c.tap_layers = nullptr;
    refused(c);
    c = broken("top_k_cap below the layer's top_k");
    c.top_k_cap = kLTopK - 1;
    refused(c);
    c = broken("top_k_cap without a buffer");
    c.with_moe = false;
    refused(c);
    c = broken("a buffer without top_k_cap");
    c.top_k_cap = 0;
    refused(c);
    c = broken("negative tap count");
    c.n_taps = -1;
    refused(c);
    c = broken("null logits");
    c.with_logits = false;
    refused(c);
    c = broken("null device picks");
    c.with_d_picks = false;
    refused(c);
    c = broken("null workspace");
    c.with_workspace = false;
    refused(c);
}

/// The two reports are independent: a window that asks for the taps only, the routed experts only or neither runs, its
/// picks are the reference's, the report it asked for equals the reference's and the one it did not ask for is not written.
void check_verify_report_modes(SeededModel& sm, const std::vector<int>& seq_picks) {
    constexpr int kN = 4, kLayers = SeededModel::kLayers, kRow = SeededModel::kRow;
    int32_t tokens[kN];
    for (int r = 0; r < kN; ++r) tokens[r] = kVerifyTokens[r];
    std::vector<std::vector<float>> hk((size_t) kLayers, std::vector<float>((size_t) kLSteps * kRow)), hv = hk;
    std::vector<float*> kp, vp;
    for (int l = 0; l < kLayers; ++l) {
        kp.push_back(hk[(size_t) l].data());
        vp.push_back(hv[(size_t) l].data());
    }
    ref::WindowOut wref;
    ref::verify_window(sm.hm, {kVerifyTokens, kN, 0, kVerifyTaps, kNVerifyTaps, kLTopK}, {kp.data(), vp.data()}, wref);
    const int64_t ws_floats = ergo::verify_workspace_floats(sm.dm, kN);
    Dev<float> d_ws((size_t) ws_floats), d_logits(kHVocab);
    Dev<int32_t> d_picks(kN);
    for (int mode = 0; mode < 4; ++mode) {
        const bool with_taps = mode & 1, with_moe = mode & 2;
        const std::string tag = std::string("verify report modes: taps ") + (with_taps ? "on" : "off") + ", experts " +
                                (with_moe ? "on" : "off");
        std::vector<int32_t> gi((size_t) kLTopK), picks(kN, kUntouched), moe((size_t) kLayers * kN * kLTopK, kUntouched);
        std::vector<float> gw((size_t) kLTopK), taps((size_t) kN * kNVerifyTaps * kHidden, 0.0f);
        ergo::VerifyOutput out;
        out.picks = picks.data();
        // taps off still passes a buffer and the tap layers with n_taps 0, so a call that wrote them anyway would show
        out.tap_layers = kVerifyTaps; out.n_taps = with_taps ? kNVerifyTaps : 0; out.taps = taps.data();
        if (with_moe) {
            out.moe_idx = moe.data(); out.top_k_cap = kLTopK;
        }
        check(ergo::verify_window_launch(sm.dm, {tokens, kN, 0}, {d_ws.p, ws_floats}, {gi.data(), gw.data(), kLTopK},
                                         d_logits.p, d_picks.p, out, nullptr), tag.c_str());
        for (int r = 0; r < kN; ++r)
            expect(picks[(size_t) r] == seq_picks[(size_t) r], tag + ": row " + std::to_string(r) + " pick");
        if (with_taps) expect_ulps(taps, wref.taps, tag + " taps");
        else expect(std::all_of(taps.begin(), taps.end(), [](float f) { return f == 0.0f; }), tag + ": taps written unasked");
        if (with_moe) expect(std::equal(moe.begin(), moe.end(), wref.moe_idx.begin()), tag + ": routed experts differ");
    }
    // a wider top_k_cap than any layer's top_k: the first top_k slots are the reference's, every slot past them is -1
    constexpr int kWide = kLTopK + 2;
    std::vector<int32_t> gi((size_t) kLTopK), picks(kN), wide((size_t) kLayers * kN * kWide, kUntouched);
    std::vector<float> gw((size_t) kLTopK);
    ergo::VerifyOutput out;
    out.picks = picks.data(); out.moe_idx = wide.data(); out.top_k_cap = kWide;
    check(ergo::verify_window_launch(sm.dm, {tokens, kN, 0}, {d_ws.p, ws_floats}, {gi.data(), gw.data(), kLTopK},
                                     d_logits.p, d_picks.p, out, nullptr), "verify with a wide top_k_cap");
    for (int l = 0; l < kLayers; ++l)
        for (int r = 0; r < kN; ++r)
            for (int j = 0; j < kWide; ++j) {
                const int32_t want = j < kLTopK ? wref.moe_idx[((size_t) l * kN + r) * kLTopK + j] : -1;
                expect(wide[((size_t) l * kN + r) * kWide + j] == want, "wide top_k_cap: layer " + std::to_string(l) + " row " +
                       std::to_string(r) + " slot " + std::to_string(j) + " is " + std::to_string(wide[((size_t) l * kN + r) * kWide + j]) +
                       ", reference " + std::to_string(want));
            }
}

/// verify_window_launch on two plans of windows over the same six tokens: {3 rows, 3 rows} (the second window reads the
/// first one's KV rows) and {1, 1, 4} (a window of one row is a decode step).
void test_verify_window() {
    SeededModel sm(kSeed + 701u);   // the decode test's weights
    constexpr int kLayers = SeededModel::kLayers, kRow = SeededModel::kRow;
    // n decode steps, one after the other, on their own caches: the picks every plan is held to
    std::vector<std::vector<float>> sk((size_t) kLayers, std::vector<float>((size_t) kLSteps * kRow)), sv = sk;
    std::vector<float*> skp, svp;
    for (int l = 0; l < kLayers; ++l) {
        skp.push_back(sk[(size_t) l].data());
        svp.push_back(sv[(size_t) l].data());
    }
    std::vector<float> logits((size_t) kHVocab);
    std::vector<int> seq_picks;
    for (int pos = 0; pos < kLSteps; ++pos)
        seq_picks.push_back(ref::decode_step(sm.hm, kVerifyTokens[pos], pos, skp.data(), svp.data(), logits.data()));
    const std::vector<std::vector<std::pair<int, int>>> plans = {{{0, 3}, {3, 3}}, {{0, 1}, {1, 1}, {2, 4}}};
    const std::vector<float> zero(SeededModel::kv_floats(), 0.0f);
    int plan_no = 0;
    for (const auto& plan : plans) {
        sm.d_k.put(zero.data(), zero.size());
        sm.d_v.put(zero.data(), zero.size());
        std::vector<std::vector<float>> hk((size_t) kLayers, std::vector<float>((size_t) kLSteps * kRow)), hv = hk;
        std::string desc;
        for (const auto& [pos, n] : plan) {
            check_verify_window(sm, hk, hv, seq_picks, pos, n,
                                "verify plan " + std::to_string(plan_no) + " window at " + std::to_string(pos));
            desc += " [" + std::to_string(pos) + "+" + std::to_string(n) + "]";
        }
        std::printf("verify_window: plan %d windows%s, picks equal n decode steps\n", plan_no, desc.c_str());
        ++plan_no;
    }
    check_verify_report_modes(sm, seq_picks);
    check_verify_refusals(sm);
}

/// A drafter that replays the target's own greedy continuation: future[p] is the token that follows position p. It is
/// right for `right` drafts of every block and wrong after (right < 0: always right), so each skill of drafter reaches
/// the GPU verify pass. It checks the loop's calls: the anchor is the token at its position and its commits leave no gap.
class ReplayDrafter : public spec::Drafter {
public:
    static constexpr uint8_t kTie = 0x42;   // the pack identity byte the drafter is tied to
    ReplayDrafter(std::vector<int32_t> future, int32_t first, int k, int right, int tap_width)
        : future_(std::move(future)), first_(first), right_(right), tap_width_(tap_width) {
        decl_.method = "replay";
        decl_.name = "replay-drafter";
        decl_.block_size = k;
        decl_.target.fill(kTie);
    }
    const spec::DrafterDecl& decl() const override { return decl_; }
    int tap_width() const override { return tap_width_; }
    bool commit(const float* taps, int n_rows, int64_t pos0, std::string& err) override {
        if (pos0 > committed_) { err = "replay drafter: commit leaves a gap"; return false; }
        if (!taps || n_rows <= 0) { err = "replay drafter: no tapped rows"; return false; }
        bool any = false;
        for (int i = 0; i < n_rows * tap_width_; ++i) any = any || taps[i] != 0.0f;
        if (!any) { err = "replay drafter: every tapped value is zero"; return false; }
        committed_ = pos0 + n_rows;
        return true;
    }
    bool draft(int32_t anchor, int64_t pos, spec::DraftBlock& out, std::string& err) override {
        const int32_t at_pos = pos == 0 ? first_ : future_[(size_t) pos - 1];
        if (committed_ != pos || anchor != at_pos) { err = "replay drafter: the anchor or the committed rows are off"; return false; }
        for (int i = 0; i < decl_.block_size; ++i) {
            const size_t p = (size_t) pos + (size_t) i;
            int32_t t = p < future_.size() ? future_[p] : 0;
            if (right_ >= 0 && i >= right_) t = (t + 1) % kHVocab;
            out.tokens.push_back(t);
        }
        return true;
    }
private:
    spec::DrafterDecl decl_;
    std::vector<int32_t> future_;
    int32_t first_;
    int right_, tap_width_;
    int64_t committed_ = 0;
};

/// The speculative loop on the GPU target (ErgoVerifier over verify_window_launch): the tokens are the reference's
/// greedy decode whatever the drafter, a drafter that is right cuts the target passes, a full cache ends the run, and
/// the runner call picks the tied drafter by default, none when off, and refuses a named one that is missing.
void test_spec_run_on_gpu() {
    SeededModel sm(kSeed + 701u);
    constexpr int kLayers = SeededModel::kLayers, kRow = SeededModel::kRow;
    constexpr int32_t kFirst = 17;
    std::vector<std::vector<float>> sk((size_t) kLayers, std::vector<float>((size_t) kLSteps * kRow)), sv = sk;
    std::vector<float*> skp, svp;
    for (int l = 0; l < kLayers; ++l) {
        skp.push_back(sk[(size_t) l].data());
        svp.push_back(sv[(size_t) l].data());
    }
    std::vector<float> logits((size_t) kHVocab);
    std::vector<int32_t> future;   // future[p]: the greedy token after position p, the prompt being {kFirst}
    for (int pos = 0, token = kFirst; pos < kLSteps; ++pos) {
        token = ref::decode_step(sm.hm, token, pos, skp.data(), svp.data(), logits.data());
        future.push_back(token);
    }
    std::string err;
    std::unique_ptr<ergo::ErgoVerifier> target = ergo::ErgoVerifier::create(sm.dm, 4, {0, 2}, err);
    expect(target != nullptr, "ErgoVerifier::create: " + err);
    if (!target) return;
    const int tap_width = target->tap_width();
    expect(tap_width == 2 * kHidden && target->capacity() == kLSteps, "the verifier's tap width and capacity");
    spec::GenerateRequest req;
    req.prompt = {kFirst};
    req.max_new = kLSteps;
    spec::GenerateResult plain;
    expect(spec::generate_greedy(*target, nullptr, req, plain, err), "plain run on the GPU: " + err);
    expect(plain.tokens == future && plain.target_passes == (uint64_t) kLSteps - 1, "no drafter: the reference's tokens, a pass per token");
    for (int right : {-1, 1, 0}) {
        ReplayDrafter d(future, kFirst, 3, right, tap_width);
        spec::GenerateResult r;
        const std::string tag = "replay drafter (right " + std::to_string(right) + ")";
        expect(spec::generate_greedy(*target, &d, req, r, err), tag + ": " + err);
        expect(r.tokens == future, tag + ": the tokens differ from the reference's greedy decode");
        expect(r.stats.method == "replay" && r.stats.k == 3, tag + ": stats");
        if (right < 0) expect(r.target_passes < plain.target_passes && r.stats.accepted == r.stats.drafted && r.stats.drafted > 0, tag + ": a right drafter saves passes");
        if (right == 0) expect(r.stats.accepted == 0 && r.target_passes == plain.target_passes, tag + ": a wrong drafter saves nothing");
    }
    {   // a full cache ends the run: kLSteps positions hold the prompt and kLSteps - 1 anchors
        ReplayDrafter d(future, kFirst, 3, -1, tap_width);
        spec::GenerateRequest long_req = req;
        long_req.max_new = 3 * kLSteps;
        spec::GenerateResult r;
        expect(spec::generate_greedy(*target, &d, long_req, r, err), "full cache run: " + err);
        expect(r.stop == spec::StopReason::Capacity && r.tokens == future, "a full cache ends the run with the reference's tokens");
    }
    spec::SpecRunConfig cfg;
    cfg.pack.fill(ReplayDrafter::kTie);
    cfg.found = {ReplayDrafter(future, kFirst, 3, -1, tap_width).decl()};
    cfg.make_drafter = [&](const spec::DrafterDecl&, std::string&) -> std::unique_ptr<spec::Drafter> {
        return std::make_unique<ReplayDrafter>(future, kFirst, 3, -1, tap_width);
    };
    spec::SpecRunResult run;
    expect(spec::run_with_spec(*target, cfg, req, run, err), "runner call, auto: " + err);
    expect(run.choice.enabled && run.gen.tokens == future && run.gen.stats.method == "replay", "auto uses the tied drafter on the GPU target");
    expect(spec::result_row("ergo", run.gen.stats).rfind("ergo,replay,3,", 0) == 0, "the result row carries the spec columns");
    cfg.spec_value = "off";
    expect(spec::run_with_spec(*target, cfg, req, run, err), "runner call, off: " + err);
    expect(!run.choice.enabled && run.gen.tokens == future && spec::result_row("ergo", run.gen.stats) == "ergo,none,0,0" &&
           run.log.find("spec: none") != std::string::npos, "off runs without a drafter: spec: none");
    cfg.spec_value = "missing";
    expect(!spec::run_with_spec(*target, cfg, req, run, err) && !err.empty(), "a named drafter that is not there is an error");
}

/// ErgoVerifier's own refusals, and the expert union of a window's layer against spec::expert_union on the reference's
/// routed experts.
void test_ergo_verifier_edges() {
    SeededModel sm(kSeed + 701u);
    constexpr int kLayers = SeededModel::kLayers, kRow = SeededModel::kRow;
    std::string err;
    expect(ergo::ErgoVerifier::create(sm.dm, 0, {}, err) == nullptr && !err.empty(), "a window of no rows is refused at creation");
    err.clear();
    expect(ergo::ErgoVerifier::create(sm.dm, 4, {kLayers}, err) == nullptr && !err.empty(), "a tap layer outside the model is refused at creation");
    std::unique_ptr<ergo::ErgoVerifier> v = ergo::ErgoVerifier::create(sm.dm, 4, {0, 2}, err);
    expect(v != nullptr, "create: " + err);
    if (!v) return;
    std::vector<spec::ExpertUse> uni;
    err.clear();
    expect(!v->layer_expert_union(1, uni, err) && !err.empty(), "no expert union before a window has run");
    const int32_t tokens[4] = {kVerifyTokens[0], kVerifyTokens[1], kVerifyTokens[2], kVerifyTokens[3]};
    std::vector<int32_t> picks;
    std::vector<float> taps;
    err.clear();
    expect(!v->verify(tokens, 5, 0, picks, taps, err) && !err.empty(), "a window wider than the one set up is refused");
    err.clear();
    expect(!v->verify(tokens, 4, kLSteps - 3, picks, taps, err) && !err.empty(), "a window past the cache is refused");
    expect(v->verify(tokens, 4, 0, picks, taps, err), "verify: " + err);
    std::vector<std::vector<float>> hk((size_t) kLayers, std::vector<float>((size_t) kLSteps * kRow)), hv = hk;
    std::vector<float*> kp, vp;
    for (int l = 0; l < kLayers; ++l) {
        kp.push_back(hk[(size_t) l].data());
        vp.push_back(hv[(size_t) l].data());
    }
    ref::WindowOut wref;
    ref::verify_window(sm.hm, {kVerifyTokens, 4, 0, kVerifyTaps, kNVerifyTaps, kLTopK}, {kp.data(), vp.data()}, wref);
    expect(picks.size() == 4 && std::equal(picks.begin(), picks.end(), wref.picks.begin()), "the verifier's picks equal the reference's");
    expect_ulps(taps, wref.taps, "the verifier's taps");
    for (int l = 0; l < kLayers; ++l) {
        std::vector<spec::ExpertUse> want;
        if (sm.hm.layers[l].dense_ff == 0) {
            std::vector<int> idx;
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < kLTopK; ++j) idx.push_back(wref.moe_idx[((size_t) l * 4 + r) * kLTopK + j]);
            expect(spec::expert_union(idx.data(), 4, kLTopK, want, err), "reference union: " + err);
        }
        expect(v->layer_expert_union(l, uni, err), "layer_expert_union: " + err);
        bool same = uni.size() == want.size();
        for (size_t i = 0; same && i < uni.size(); ++i) same = uni[i].expert == want[i].expert && uni[i].tokens == want[i].tokens;
        expect(same, "layer " + std::to_string(l) + ": the expert union equals spec::expert_union on the reference's picks");
        expect(uni.empty() == (sm.hm.layers[l].dense_ff > 0), "layer " + std::to_string(l) + ": a dense layer has no union, an MoE layer has one");
    }
    expect(!v->layer_expert_union(kLayers, uni, err), "a layer outside the model is refused");
}

/// q2_dequant_launch against q2_dequant_row, bit for bit, on one cache block of seeded MXFP4 blocks converted to Q2
/// (scales 1..252, all codes, all-zero and +-6 blocks), and its refusals.
void test_q2_dequant() {
    constexpr size_t kN = 4096;   // one cache block: 4096 MXFP4 blocks, 69,632 bytes; its Q2 copy is 36,864
    std::mt19937 gen(kSeed + 2u);
    std::vector<uint8_t> mx(kN * (size_t) ref::kBlockBytes);
    for (size_t b = 0; b < kN; ++b) {
        uint8_t* blk = mx.data() + b * (size_t) ref::kBlockBytes;
        blk[0] = (uint8_t) (1 + gen() % 252u);
        for (int j = 1; j < ref::kBlockBytes; ++j) blk[j] = b % 7 == 3 ? 0 : b % 11 == 5 ? (uint8_t) 0x7F : (uint8_t) (gen() & 0xFF);
    }
    std::vector<uint8_t> q2(kN * (size_t) ergo::kQ2BlockBytes);
    expect(ergo::mxfp4_to_q2(mx.data(), kN, q2.data()), "q2: conversion of the seeded cache block");
    const int64_t n = (int64_t) kN * ref::kBlock;
    std::vector<float> want((size_t) n), got((size_t) n, -7.0f);
    ergo::q2_dequant_row(q2.data(), (int) n, want.data());
    Dev<uint8_t> d_q2(q2.size());
    Dev<float> d_out((size_t) n);
    d_q2.put(q2.data(), q2.size());
    d_out.put(got.data(), got.size());
    const cudaError_t r = ergo::q2_dequant_launch(d_q2.p, n, d_out.p, nullptr);
    expect(r == cudaSuccess, std::string("q2_dequant_launch: ") + cudaGetErrorString(r));
    check(cudaDeviceSynchronize(), "q2 sync");
    d_out.get(got.data(), got.size());
    int diff = 0;
    for (int64_t i = 0; i < n; ++i)
        if (std::memcmp(&got[(size_t) i], &want[(size_t) i], sizeof(float)) != 0) ++diff;
    expect(diff == 0, "q2_dequant_launch matches q2_dequant_row bit for bit (" + std::to_string(diff) + " differ)");
    std::printf("q2_dequant: %lld values, %d differ from the CPU reference\n", (long long) n, diff);
    expect_refused(ergo::q2_dequant_launch(nullptr, n, d_out.p, nullptr), "q2_dequant_launch(null q2)");
    expect_refused(ergo::q2_dequant_launch(d_q2.p, n, nullptr, nullptr), "q2_dequant_launch(null out)");
    expect_refused(ergo::q2_dequant_launch(d_q2.p, 0, d_out.p, nullptr), "q2_dequant_launch(n 0)");
    expect_refused(ergo::q2_dequant_launch(d_q2.p, 33, d_out.p, nullptr), "q2_dequant_launch(n not whole blocks)");
    // whole blocks, so only the int bound can refuse these (2^31, and the largest whole-block n past INT_MAX - kThreads)
    expect_refused(ergo::q2_dequant_launch(d_q2.p, (int64_t) INT_MAX + 1, d_out.p, nullptr), "q2_dequant_launch(n 2^31)");
    expect_refused(ergo::q2_dequant_launch(d_q2.p, (int64_t) INT_MAX - 31, d_out.p, nullptr),
                   "q2_dequant_launch(n past INT_MAX - kThreads)");
}

/// q2_expert_forward_launch against q2_expert_forward within one BF16 ulp, on the golden expert blob converted to
/// Q2, and its refusals.
void test_q2_expert_forward() {
    const std::vector<uint8_t> blob = load_blob();
    expect(!blob.empty(), "q2 expert: the golden blob reads back");
    if (blob.empty()) return;
    const size_t blocks = blob.size() / (size_t) ref::kBlockBytes;
    std::vector<uint8_t> q2(blocks * (size_t) ergo::kQ2BlockBytes);
    expect(ergo::mxfp4_to_q2(blob.data(), blocks, q2.data()), "q2 expert: the golden blob converts");
    std::mt19937 gen(kSeed + 3u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x((size_t) kHidden), out_norm((size_t) kHidden);
    for (float& v : x) v = dist(gen);
    for (float& v : out_norm) v = dist(gen);
    Dev<uint8_t> d_q2(q2.size());
    Dev<float> d_x(x.size()), d_norm(out_norm.size()), d_out((size_t) kHidden);
    Dev<float> d_ws((size_t) ergo::expert_workspace_floats(kHidden, kFf));
    d_q2.put(q2.data(), q2.size());
    d_x.put(x.data(), x.size());
    d_norm.put(out_norm.data(), out_norm.size());
    const cudaError_t r = ergo::q2_expert_forward_launch(d_q2.p, kHidden, kFf, d_x.p, d_norm.p, kEps, d_out.p, d_ws.p, nullptr);
    expect(r == cudaSuccess, std::string("q2_expert_forward_launch: ") + cudaGetErrorString(r));
    check(cudaDeviceSynchronize(), "q2 expert sync");
    std::vector<float> got((size_t) kHidden), want((size_t) kHidden);
    d_out.get(got.data(), got.size());
    ergo::q2_expert_forward(q2.data(), kHidden, kFf, x.data(), out_norm.data(), kEps, want.data());
    int exact = 0;
    double worst = 0.0;
    for (int i = 0; i < kHidden; ++i) {
        const double u = ulps(got[i], want[i], kBf16MantBits);
        if (u == 0.0) ++exact;
        if (u > worst) worst = u;
        expect(u <= kUlpTol, where("q2_expert_forward", i) + " is " + num(u) + " BF16 ulps out");
    }
    std::printf("q2_expert_forward: %d of %d outputs exact, worst %s BF16 ulp\n", exact, kHidden, num(worst).c_str());
    expect_refused(ergo::q2_expert_forward_launch(nullptr, kHidden, kFf, d_x.p, d_norm.p, kEps, d_out.p, d_ws.p, nullptr),
                   "q2_expert_forward_launch(null blob)");
    expect_refused(ergo::q2_expert_forward_launch(d_q2.p, kHidden + 1, kFf, d_x.p, d_norm.p, kEps, d_out.p, d_ws.p, nullptr),
                   "q2_expert_forward_launch(hidden not whole blocks)");
    expect_refused(ergo::q2_expert_forward_launch(d_q2.p, kHidden, kFf, d_x.p, d_norm.p, kEps, d_out.p, nullptr, nullptr),
                   "q2_expert_forward_launch(null workspace)");
}

/// The kernel's 2-bit layout against the MXFP4 reference itself: an expert whose every value is already a Q2 level
/// (q2_fixtures.hpp, shared with q2_test) converts losslessly, so q2_expert_forward_launch on its Q2
/// copy must match ref::expert_forward on the MXFP4 blob.  A kernel byte, bit or offset drift from q2.hpp fails here.
void test_q2_lossless_device() {
    const size_t blocks = (size_t) (2 * kHidden * kFf) / (size_t) ref::kBlock;
    std::mt19937 gen(kSeed + 5u);
    const std::vector<uint8_t> mx = ergo::fixtures::lossless_mx_expert(blocks, kSeed + 7u);
    expect(ergo::fixtures::lossless_round_trips(mx), "q2 lossless: the fixture round-trips every block exactly");
    std::vector<uint8_t> q2(blocks * (size_t) ergo::kQ2BlockBytes);
    expect(ergo::mxfp4_to_q2(mx.data(), blocks, q2.data()), "q2 lossless: the expert converts");
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x((size_t) kHidden), out_norm((size_t) kHidden);
    for (float& v : x) v = dist(gen);
    for (float& v : out_norm) v = dist(gen);
    Dev<uint8_t> d_q2(q2.size());
    Dev<float> d_x(x.size()), d_norm(out_norm.size()), d_out((size_t) kHidden);
    Dev<float> d_ws((size_t) ergo::expert_workspace_floats(kHidden, kFf));
    d_q2.put(q2.data(), q2.size());
    d_x.put(x.data(), x.size());
    d_norm.put(out_norm.data(), out_norm.size());
    const cudaError_t r = ergo::q2_expert_forward_launch(d_q2.p, kHidden, kFf, d_x.p, d_norm.p, kEps, d_out.p, d_ws.p, nullptr);
    expect(r == cudaSuccess, std::string("q2 lossless launch: ") + cudaGetErrorString(r));
    check(cudaDeviceSynchronize(), "q2 lossless sync");
    std::vector<float> got((size_t) kHidden), want((size_t) kHidden);
    d_out.get(got.data(), got.size());
    ref::expert_forward(mx.data(), kHidden, kFf, x.data(), out_norm.data(), kEps, want.data());
    int exact = 0;
    for (int i = 0; i < kHidden; ++i) {
        const double u = ulps(got[i], want[i], kBf16MantBits);
        if (u == 0.0) ++exact;
        expect(u <= kUlpTol, where("q2 lossless vs MXFP4 reference", i) + " is " + num(u) + " BF16 ulps out");
    }
    std::printf("q2 lossless vs MXFP4 reference: %d of %d outputs exact\n", exact, kHidden);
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
    test_route_sigmoid_tie();
    test_e2m1_codes_device();
    test_expert_forward();
    test_null_refusals();
    test_geometry_refusals();
    test_bound_refusals();
    test_bf16_matvec();
    test_moe_branch();
    test_attention_decode();
    test_rope();
    test_attention_branch();
    test_dense_ffn();
    test_layer_step();
    test_embed();
    test_argmax();
    test_lm_head();
    test_kv_cache();
    test_decode_step();
    test_verify_window();
    test_ergo_verifier_edges();
    test_spec_run_on_gpu();
    test_q2_dequant();
    test_q2_expert_forward();
    test_q2_lossless_device();
    if (g_fail) {
        std::printf("ergo_ops_gpu_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ergo_ops_gpu_test: all ok\n");
    return 0;
}
