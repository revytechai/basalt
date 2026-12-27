// src/models/ergo/kernels/ops_gpu_test.cu - Amazon Ergo CUDA kernels (kernels/ops.cu) against the CPU reference
// of src/models/ergo/ref_ops.hpp: every launcher on the same seeded inputs as the ref:: op it mirrors, the router's tie
// rule and its row shorter than top_k, one routed expert on the testdata blob, and each launcher's geometry refusals.
// A failure prints where and exits nonzero; the last line is "ergo_ops_gpu_test: all ok".
#include "models/ergo/kernels/ops.cuh"

#include "models/ergo/ref_ops.hpp"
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


#include "models/ergo/kernels/ops_gpu_test_layer.cuh"   // one layer, the embedding, the head, the caches, a decode step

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
