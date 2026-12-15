// src/models/ergo/ref_ops_test.cpp - Amazon Ergo CPU reference ops (CPU-only): every op checked against the numpy
// reference of tools/convert/ergo_reference.py over the golden inputs src/models/ergo/ref_ops_golden.py prints.
#include "models/ergo/ref_ops.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace basalt::models::ergo::ref;

namespace {
int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::string where(const char* what, int i) { return std::string(what) + " at index " + std::to_string(i); }

std::string num(double v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

    // the golden inputs and expected outputs: src/models/ergo/ref_ops_golden.py (numpy seed 7)
    static constexpr int kHidden = 64, kFf = 96, kNExpert = 16, kTopK = 4;
    static constexpr int kTieExpert = 6, kTieTopK = 3;
    static constexpr double kScaling = 2.0, kEps = 1e-06;
    // the expert blob (up then down, MXFP4) is ref_ops_golden.py's kBlob array, kept as raw bytes in testdata/
    static constexpr int kBlobBytes = 6528;
    static const float kX[64] = {
        -0.07861328f, -0.88671875f, 0.6328125f, -0.578125f, -1.171875f, -0.80078125f, 1.4453125f,
        0.21972656f, 1.15625f, -0.47851562f, 0.9375f, -0.6015625f, -0.15722656f, 2.484375f,
        0.765625f, -0.5f, -0.08496094f, 0.32617188f, 1.2109375f, -0.48828125f, -1.7421875f,
        -0.27929688f, 0.015380859f, 0.109375f, 1.3203125f, 0.31640625f, 0.8125f, -1.1015625f,
        0.8671875f, 2.09375f, 0.7734375f, 0.25390625f, 0.15429688f, 1.7890625f, -0.92578125f,
        -0.111328125f, 0.4609375f, 0.7421875f, -0.4375f, 0.30664062f, -0.27734375f, 0.12060547f,
        -0.13183594f, -1.140625f, -0.021118164f, 0.87890625f, -0.96875f, -0.24121094f, 0.6640625f,
        -1.0703125f, 0.18261719f, -1.0625f, 1.1328125f, 2.3125f, 2.015625f, -0.21875f,
        0.73828125f, 0.12109375f, 0.10205078f, 1.546875f, -1.3203125f, 1.0546875f, -0.049072266f,
        1.40625f,
    };
    static const float kOutNorm[64] = {
        0.18723337f, -0.672672f, 0.27714038f, 0.7359671f, 0.035763673f, 0.48803827f, -0.52167517f,
        -2.133884f, 0.9000236f, 0.69915974f, 0.14817838f, 0.06841056f, 1.0362958f, -0.45710674f,
        -0.7065341f, -0.18854988f, 1.1890972f, -1.3871129f, 1.19183f, -0.63925284f, -1.1007435f,
        1.2600619f, -0.09689009f, -1.3002343f, -0.35873306f, 0.93105245f, 1.1920742f, -0.4270987f,
        0.40632075f, 0.7140846f, -0.6446265f, 0.35503608f, -0.031877916f, -0.5360244f, -0.49214792f,
        0.06703448f, 0.029853487f, -0.56548995f, -0.4259451f, 1.1133373f, 0.21382713f, 0.88509434f,
        1.2018223f, 0.5888423f, 2.2708864f, -0.82530403f, 0.8084096f, -0.31814396f, 1.8557832f,
        1.7004402f, -1.9542112f, -0.9688662f, 0.6643129f, 0.7898672f, 0.7365642f, -0.070865326f,
        0.45512083f, 0.65302145f, -0.07787127f, 1.027302f, -2.2594972f, 0.63379353f, -1.0340526f,
        0.9586778f,
    };
    static const float kLogits[16] = {
        3.1139297f, 2.4528868f, -2.5763736f, 3.7612476f, -2.3782144f, 2.952398f, 3.0229893f, 0.9752665f,
        0.17045386f, -2.3965986f, 0.15574697f, -1.6750408f, -2.9929543f, -2.9744706f, 2.4093678f, 3.379227f,
    };
    static const float kBias[16] = {
        -0.3581312f, -0.48673895f, -0.2363673f, -0.365561f, -0.31137347f, 0.0833269f, -0.077705875f,
        -0.070770904f, -0.29438734f, 0.16458878f, -0.21048978f, -0.10085312f, -0.03658596f, 0.4044245f,
        -0.2536443f, 0.21866603f,
    };
    static const double kBf16In[16] = {
        0.0, 1.0, 1.00390625, 1.0039062500000002, 1.0039062499999998,
        1.01171875, -1.00390625, -1.01171875, 0.1, -3.7,
        1.5, 2.5, 1e-40, -1e-40, 1e+300,
        -1e+300,
    };
    static const double kBf16Want[16] = {
        0.0, 1.0, 1.0, 1.0078125,
        1.0, 1.015625, -1.0, -1.015625,
        0.10009765625, -3.703125, 1.5, 2.5,
        9.183549615799121e-41, -9.183549615799121e-41, INFINITY, -INFINITY,
    };
    static const double kRelu2In[8] = {
        -3.0, -0.5, 0.0, 0.25, 1.0, 2.5, 1e-10, 1e-08,
    };
    static const double kRelu2Want[8] = {
        0.0, 0.0, 0.0, 0.0625,
        1.0, 6.25, 1.0005576689441423e-20, 1.0018028073766061e-16,
    };
    static const double kGateBranch[9] = {
        1.5, -2.0, 0.25, 1.5, -2.0, 0.25, 1.5, -2.0, 0.25,
    };
    static const double kGateResidual[9] = {
        0.75, 3.0, -1.25, 0.75, 3.0, -1.25, 0.75, 3.0, -1.25,
    };
    static const double kGateW[9] = {
        -3.0, -3.0, -3.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0,
    };
    static const double kGateWant[9] = {
        0.8202948799121221, 2.9017725342279546, -1.2367369819485614, 1.399519052838329,
        1.598076211353316, -0.9575317547305482, 1.6570911724029949, -0.992228324967488,
        -0.14223977190996615,
    };
    static const int kRouteIdx[4] = {15, 5, 6, 14};
    static const double kRouteWeight[4] = {
        0.51171875, 0.5, 0.50390625, 0.484375,
    };
    static const float kTieLogits[6] = {
        0.5f, 1.0f, 1.0f, -2.0f, 1.0f, 0.25f,
    };
    static const float kTieBias[6] = {
        0.0f, 0.125f, 0.125f, 0.0f, 0.125f, 0.0f,
    };
    static const int kTieIdx[3] = {1, 2, 4};
    static const double kTieWeight[3] = {
        0.66796875, 0.66796875, 0.66796875,
    };
    static const float kUpRow0[64] = {
        -8.0f, 24.0f, 4.0f, -4.0f, 4.0f, 32.0f, 0.0f, 24.0f,
        -8.0f, 32.0f, -48.0f, -16.0f, -24.0f, -48.0f, 24.0f, 8.0f,
        16.0f, -32.0f, -48.0f, -8.0f, 16.0f, 0.0f, -8.0f, -4.0f,
        32.0f, 8.0f, -8.0f, -12.0f, -16.0f, -8.0f, -32.0f, 32.0f,
        -0.015625f, 0.03125f, -0.09375f, 0.0625f, 0.0234375f, 0.0625f, 0.015625f, 0.09375f,
        -0.015625f, 0.046875f, -0.0234375f, -0.046875f, 0.09375f, -0.0078125f, 0.046875f, 0.0078125f,
        0.0f, -0.0078125f, 0.046875f, 0.046875f, -0.0078125f, -0.03125f, 0.03125f, 0.015625f,
        0.0625f, -0.046875f, -0.015625f, 0.015625f, -0.015625f, 0.0234375f, 0.03125f, 0.046875f,
    };
    static const float kUpRowLast[64] = {
        0.75f, 3.0f, 1.0f, 0.25f, 3.0f, 2.0f, 2.0f, 0.0f, 3.0f, 0.0f, 0.25f, 0.5f, -0.75f,
        1.5f, 1.5f, 2.0f, 0.0f, 2.0f, -1.0f, 0.0f, 1.0f, 3.0f, 0.25f, 3.0f, 0.25f, -2.0f,
        2.0f, -0.5f, 0.5f, 0.75f, 1.0f, 0.5f, -12.0f, -24.0f, -2.0f, 2.0f, 0.0f, 0.0f, -6.0f,
        6.0f, 12.0f, -16.0f, 16.0f, 0.0f, -4.0f, 0.0f, -12.0f, -12.0f, 12.0f, 6.0f, -12.0f, 16.0f,
        24.0f, -12.0f, 8.0f, -2.0f, 0.0f, 12.0f, 12.0f, 24.0f, 2.0f, 2.0f, -6.0f, -8.0f,
    };
    static const float kDnRow0[96] = {
        0.0f, 0.0625f, -0.0625f, 0.0f, 0.0625f, -0.25f, 0.0f, -0.0625f, -0.375f, 0.0625f,
        0.375f, 0.0625f, -0.1875f, 0.125f, -0.375f, 0.0625f, -0.75f, -0.5f, 0.0625f, 0.375f,
        0.0625f, 0.125f, 0.25f, 0.125f, 0.75f, -0.125f, -0.0625f, 0.1875f, 0.0f, 0.25f,
        -0.25f, -0.0625f, 3.0f, 2.0f, 0.0f, 0.75f, -1.5f, 0.75f, -1.5f, -2.0f,
        0.0f, -1.5f, -1.5f, -3.0f, 0.0f, 1.0f, -2.0f, 1.5f, 0.5f, 3.0f,
        3.0f, 3.0f, -2.0f, -0.75f, 2.0f, -2.0f, 0.0f, -1.0f, 0.0f, 1.0f,
        -1.0f, -0.5f, -0.75f, 3.0f, 0.5f, -1.0f, 3.0f, 0.0f, 1.5f, -2.0f,
        3.0f, 3.0f, 6.0f, 0.0f, -0.5f, -0.5f, -4.0f, 6.0f, -2.0f, -4.0f,
        -3.0f, -1.0f, 0.5f, 3.0f, -6.0f, -1.5f, -1.0f, -4.0f, 1.5f, -3.0f,
        2.0f, -6.0f, 4.0f, -4.0f, -1.0f, -3.0f,
    };
    static const float kDnRowLast[96] = {
        -0.03125f, 0.03125f, -0.1875f, 0.03125f, 0.0625f, -0.375f, 0.125f, -0.03125f,
        -0.09375f, 0.0625f, 0.125f, -0.375f, 0.125f, -0.125f, 0.0f, -0.03125f,
        0.1875f, -0.375f, 0.0f, 0.0f, 0.25f, 0.375f, 0.03125f, -0.25f,
        0.03125f, -0.375f, 0.1875f, -0.25f, 0.125f, -0.0625f, 0.0f, -0.0625f,
        -0.09375f, 0.0078125f, -0.015625f, -0.03125f, 0.0625f, -0.015625f, 0.0078125f, 0.0078125f,
        0.0f, -0.03125f, -0.0234375f, 0.046875f, 0.0f, 0.046875f, -0.0234375f, 0.0f,
        0.046875f, 0.015625f, -0.0234375f, 0.0625f, 0.0625f, 0.0078125f, -0.0078125f, -0.0234375f,
        -0.09375f, -0.0625f, -0.015625f, 0.09375f, -0.015625f, -0.0078125f, 0.09375f, -0.0625f,
        0.125f, 0.1875f, -0.03125f, -0.1875f, -0.03125f, -0.046875f, 0.0f, -0.1875f,
        0.015625f, -0.015625f, -0.046875f, 0.1875f, 0.125f, -0.1875f, 0.015625f, 0.015625f,
        -0.015625f, 0.046875f, -0.015625f, -0.046875f, -0.0625f, -0.03125f, -0.1875f, 0.09375f,
        0.046875f, 0.0f, -0.03125f, 0.046875f, 0.0f, -0.0625f, -0.046875f, -0.0625f,
    };
    static const double kRmsWant[64] = {
        -0.01525409693928809, 0.6181537971220342, 0.18175324422301475, -0.4409480904814218,
        -0.043434089957295925, -0.4050187155876968, -0.7813925035937817, -0.48591541297706803,
        1.0784821196261223, -0.3467207651076458, 0.1439671626690312, -0.04264923248614492,
        -0.16885618050161588, -1.1769068497594912, -0.5606044511802687, 0.0977020265105518,
        -0.10469934287777148, -0.468884226275633, 1.4956961358158223, 0.32348193381835866,
        1.9874140309302333, -0.3647247697467773, -0.0015444266434521453, -0.1473828689852984,
        -0.49085752186971554, 0.30529979663838636, 1.0037694340776009, 0.487578671530213,
        0.36516515323414717, 1.549465185940074, -0.516702656801898, 0.09342286827283829,
        -0.005097466405551317, -0.9938420800713822, 0.4721840933676245, -0.007734112313752245,
        0.014260817731703642, -0.434956515482362, 0.1931252251283977, 0.35380483071467994,
        -0.061459427806676334, 0.110627699829189, -0.1642031102283183, -0.6960640150685419,
        -0.04970028610762767, -0.7517333801666997, -0.811615772637997, 0.07952945388331818,
        1.277154730810372, -1.8861632068037144, -0.36984561296879265, 1.0668419215259664,
        0.7798984079403721, 1.892967463186052, 1.5386068795601524, 0.016065312013484476,
        0.34822173029532616, 0.08195142214785422, -0.008235707428296568, 1.64687516887,
        3.0916893627690483, 0.6927538022328107, 0.052587928118901416, 1.3971483903592223,
    };
    static const double kExpertWant[64] = {
        -0.11279296875, 1.28125, -0.47265625, 1.0546875,
        -0.000728607177734375, 0.328125, 0.2333984375, 0.03759765625,
        0.00946044921875, -0.0341796875, 0.0029449462890625, -0.0908203125,
        -0.0194091796875, -0.77734375, -0.640625, 0.040771484375,
        -0.45703125, 0.5859375, 0.095703125, -0.49609375,
        0.2734375, -0.265625, 0.0238037109375, 0.81640625,
        0.0380859375, 0.7890625, -0.126953125, 0.012939453125,
        0.0595703125, 0.37109375, 0.51953125, 0.040283203125,
        0.00154876708984375, 1.03125, -0.080078125, 0.030517578125,
        0.0033111572265625, -0.037841796875, -1.7578125, 0.11669921875,
        0.1259765625, 0.041015625, 0.09130859375, -0.004241943359375,
        -1.6328125, 0.53515625, 0.0074462890625, -0.2236328125,
        0.41015625, 0.2451171875, -0.0211181640625, 0.26171875,
        -0.035400390625, -2.90625, 0.10498046875, -0.181640625,
        0.11181640625, 0.16796875, -0.055419921875, 0.16796875,
        0.109375, -0.0274658203125, 1.453125, 0.004486083984375,
    };

/// How many ulps of `want` (at `mant_bits` significant bits: BF16 is 8, float32 is 24) `got` is away; a `want`
/// of zero, or one whose ulp underflows, demands an exact match.
double ulps(double got, double want, int mant_bits) {
    const double a = std::fabs(want);
    if (!(a > 0.0)) return got == want ? 0.0 : INFINITY;
    const double u = std::ldexp(1.0, std::ilogb(a) - (mant_bits - 1));
    if (!(u > 0.0)) return got == want ? 0.0 : INFINITY;
    return std::fabs(got - want) / u;
}

template <typename T, std::size_t N>
constexpr int array_size(const T (&)[N]) {
    return (int) N;
}

void test_bf16_round() {
    for (int i = 0; i < array_size(kBf16In); ++i) {
        const float got = bf16_round(kBf16In[i]);
        expect((double) got == kBf16Want[i], where("bf16_round", i) + " of " + num(kBf16In[i]));
    }
    // a BF16 value is a fixed point of the rounding, and rounding twice cannot move a value off the grid
    expect(bf16_round(0.10009765625) == 0.10009765625f && bf16_round(bf16_round(0.1)) == bf16_round(0.1),
           "bf16_round is idempotent");
}

void test_rms_norm() {
    float out[kHidden];
    rms_norm(kX, kOutNorm, kHidden, kEps, out);
    for (int i = 0; i < kHidden; ++i) expect(ulps(out[i], kRmsWant[i], 24) <= 1.0, where("rms_norm", i));
}

void test_relu2() {
    for (int i = 0; i < array_size(kRelu2In); ++i)
        expect((double) relu2(kRelu2In[i]) == kRelu2Want[i], where("relu2", i) + " of " + num(kRelu2In[i]));
}

void test_residual_gate() {
    for (int i = 0; i < array_size(kGateW); ++i) {
        const float got = residual_gate(kGateBranch[i], kGateResidual[i], kGateW[i]);
        expect(ulps(got, kGateWant[i], 24) <= 1.0, where("residual_gate", i) + " of w " + num(kGateW[i]));
    }
}

void check_route(const float* logits, const float* bias, int n_expert, int top_k, const int* want_idx,
                 const double* want_weight, const char* what) {
    constexpr int kMaxTopK = kTopK > kTieTopK ? kTopK : kTieTopK;
    int idx[kMaxTopK];
    float weight[kMaxTopK];
    route(logits, bias, n_expert, top_k, kScaling, idx, weight);
    for (int i = 0; i < top_k; ++i) {
        expect(idx[i] == want_idx[i], where(what, i) + " index");
        expect(std::fabs((double) weight[i] - want_weight[i]) <= 1e-6 * std::fabs(want_weight[i]),
               where(what, i) + " weight");
    }
}

void test_route() { check_route(kLogits, kBias, kNExpert, kTopK, kRouteIdx, kRouteWeight, "route"); }

// three experts with the same score and bias: the stable order is the index order
void test_route_ties() {
    check_route(kTieLogits, kTieBias, kTieExpert, kTieTopK, kTieIdx, kTieWeight, "route tie");
}

/// The golden expert blob from testdata/ (ERGO_TESTDATA_DIR comes from cmake/ergo.cmake); empty when unreadable.
std::vector<uint8_t> load_blob() {
    std::ifstream f(std::string(ERGO_TESTDATA_DIR) + "/ref_ops_blob.bin", std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() != (size_t) kBlobBytes) b.clear();
    return b;
}

void expect_row(const uint8_t* blocks, int cols, const float* want, const char* what) {
    float row[kFf > kHidden ? kFf : kHidden];
    mxfp4_dequant_row(blocks, cols, row);
    for (int i = 0; i < cols; ++i) expect(row[i] == want[i], where(what, i));
}

void test_mxfp4_rows(const std::vector<uint8_t>& blob) {
    const size_t up_row = (size_t) (kHidden / kBlock * kBlockBytes), dn_row = (size_t) (kFf / kBlock * kBlockBytes);
    const uint8_t* down = blob.data() + (size_t) kFf * up_row;
    expect_row(blob.data(), kHidden, kUpRow0, "mxfp4 up row 0");
    expect_row(blob.data() + (size_t) (kFf - 1) * up_row, kHidden, kUpRowLast, "mxfp4 up last row");
    expect_row(down, kFf, kDnRow0, "mxfp4 down row 0");
    expect_row(down + (size_t) (kHidden - 1) * dn_row, kFf, kDnRowLast, "mxfp4 down last row");
}

void test_expert_forward(const std::vector<uint8_t>& blob) {
    float out[kHidden];
    expert_forward(blob.data(), kHidden, kFf, kX, kOutNorm, kEps, out);
    for (int i = 0; i < kHidden; ++i) {
        expect(out[i] == (float) kExpertWant[i], where("expert_forward (exact)", i));
        expect(bf16_round(out[i]) == out[i], where("expert_forward is BF16", i));
    }
}
}  // namespace

/// All 16 E2M1 codes at scale byte 127 (2^0), each in both nibbles of its byte, against the literal OCP MX values:
/// a wrong entry in kE2M1 fails here whatever the random blob happens to hit.
void test_e2m1_codes() {
    constexpr float kWant[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    constexpr uint8_t kUnitScale = 127;   // E8M0 2^(127 - 127)
    uint8_t blk[kBlockBytes];
    blk[0] = kUnitScale;
    for (int j = 0; j < kBlock / 2; ++j) blk[1 + j] = (uint8_t) (j | (j << 4));
    float out[kBlock];
    mxfp4_dequant_row(blk, kBlock, out);
    for (int j = 0; j < kBlock / 2; ++j) {
        expect(out[j] == kWant[j], where("e2m1 low nibble", j));
        expect(out[j + kBlock / 2] == kWant[j], where("e2m1 high nibble", j));
    }
}

/// Non-finite inputs: bf16_round keeps a NaN a NaN and an infinity that infinity, and relu2 lets a NaN through.
void test_nonfinite() {
    expect(std::isnan(bf16_round(std::nan(""))), "bf16_round(NaN) is NaN");
    expect(bf16_round(HUGE_VAL) == INFINITY, "bf16_round(+inf)");
    expect(bf16_round(-HUGE_VAL) == -INFINITY, "bf16_round(-inf)");
    expect(std::isnan(relu2(NAN)), "relu2(NaN) is NaN");
    expect(relu2(-INFINITY) == 0.0f, "relu2(-inf) is 0");
}

int main() {
    test_bf16_round();
    test_e2m1_codes();
    test_nonfinite();
    test_rms_norm();
    test_relu2();
    test_residual_gate();
    test_route();
    test_route_ties();
    const std::vector<uint8_t> blob = load_blob();
    expect(!blob.empty(), "testdata/ref_ops_blob.bin reads back with its expected size");
    if (!blob.empty()) {
        test_mxfp4_rows(blob);
        test_expert_forward(blob);
    }
    std::printf("ergo_ref_ops_test: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
