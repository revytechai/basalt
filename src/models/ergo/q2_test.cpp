// src/models/ergo/q2_test.cpp - Amazon Ergo (2823): the 2-bit warm tier on synthetic MXFP4 blocks: the block-aligned
// layout, the half-step round-trip bound, the nearest level, the code order, and the refusals.
#include "models/ergo/q2.hpp"
#include "models/ergo/q2_fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ergo = basalt::models::ergo;
namespace ref = basalt::models::ergo::ref;

int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

/// n random MXFP4 blocks: scale bytes in [lo, hi], random codes; every 7th block all zero, every 11th all +-6.
std::vector<uint8_t> random_blocks(size_t n, int lo, int hi, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> mx(n * (size_t) ref::kBlockBytes);
    for (size_t b = 0; b < n; ++b) {
        uint8_t* blk = mx.data() + b * (size_t) ref::kBlockBytes;
        blk[0] = (uint8_t) (lo + (int) (rng() % (unsigned) (hi - lo + 1)));
        for (int j = 1; j < ref::kBlockBytes; ++j)
            blk[j] = b % 7 == 3 ? 0 : b % 11 == 5 ? (uint8_t) 0x7F : (uint8_t) (rng() & 0xFF);
    }
    return mx;
}

/// The cache block's 2-bit copy is 9/17 of it, a whole number of 4 KiB pages, and Ergo's expert blob is whole copies.
void test_layout() {
    expect(ergo::kCacheBlockQ2Bytes == 36864, "a cache block's Q2 copy is 36,864 bytes");
    expect(ergo::kCacheBlockQ2Bytes % 4096 == 0, "the Q2 copy is 4 KiB aligned");
    constexpr uint64_t kUpRowQ2 = 8192 / 32 * 9, kDownRowQ2 = 4096 / 32 * 9;
    expect(16 * kUpRowQ2 == ergo::kCacheBlockQ2Bytes && 32 * kDownRowQ2 == ergo::kCacheBlockQ2Bytes,
           "the Q2 copy holds the same 16 up rows or 32 down rows");
    constexpr uint64_t kErgoBlob = 35651584;
    const uint64_t blocks = kErgoBlob / ergo::kCacheBlockBytes;
    expect(blocks * ergo::kCacheBlockQ2Bytes == 18874368, "an expert's Q2 copy is 18 MiB, whole blocks");
}

/// Every value within half a step of its level, the step at most the block's largest |value| (or the floor of the
/// scale), and no level of the four closer than the one chosen.
void test_round_trip() {
    constexpr size_t kN = 4096;   // one cache block of MXFP4 blocks: 4096 x 17 = 69,632 bytes
    const std::vector<uint8_t> mx = random_blocks(kN, 100, 150, 7u);
    std::vector<uint8_t> q2(kN * (size_t) ergo::kQ2BlockBytes, 0xEE);
    expect(ergo::mxfp4_to_q2(mx.data(), kN, q2.data()), "conversion of a cache block");
    expect(q2.size() == ergo::kCacheBlockQ2Bytes, "one cache block in, one Q2 copy out");
    std::vector<float> a((size_t) kN * ref::kBlock), b(a.size());
    ref::mxfp4_dequant_row(mx.data(), (int) a.size(), a.data());
    ergo::q2_dequant_row(q2.data(), (int) b.size(), b.data());
    int over = 0, not_nearest = 0, big_step = 0;
    double worst = 0.0;
    for (size_t blk = 0; blk < kN; ++blk) {
        const double step = std::ldexp(1.0, (int) q2[blk * ergo::kQ2BlockBytes] - 127);
        double amax = 0.0;
        for (int j = 0; j < ref::kBlock; ++j) amax = std::max(amax, (double) std::fabs(a[blk * ref::kBlock + j]));
        if (amax > 0.0 && step > amax) ++big_step;
        for (int j = 0; j < ref::kBlock; ++j) {
            const size_t i = blk * ref::kBlock + j;
            const double err = std::fabs((double) a[i] - (double) b[i]);
            worst = std::max(worst, amax > 0.0 ? err / amax : 0.0);
            if (err > step / 2) ++over;
            for (unsigned c = 0; c < 4; ++c)
                if (std::fabs((double) a[i] - ergo::q2_level(c) * step) < err) ++not_nearest;
        }
    }
    expect(over == 0, "every value within half a step (" + std::to_string(over) + " over)");
    expect(not_nearest == 0, "every value at its nearest level (" + std::to_string(not_nearest) + " not)");
    expect(big_step == 0, "the step is never above the block's largest |value|");
    expect(worst > 0.0 && worst <= 0.5, "the worst error is at most half the block's largest |value|");
    std::printf("q2 round trip: %zu blocks, worst error %.4f of the block's largest |value|\n", kN, worst);
}

/// A hand-made block: value j's code sits in byte 1 + j / 4 at bit 2 (j % 4), and each level comes out exactly.
void test_known_block() {
    uint8_t blk[17] = {127};          // scale 2^0
    blk[1] = 0x07;                    // value 0: +6, value 16: 0
    blk[2] = 0xF9;                    // value 1: -0.5, value 17: -6
    blk[3] = 0x02;                    // value 2: +1
    uint8_t q2[9] = {0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE};
    expect(ergo::mxfp4_to_q2(blk, 1, q2), "known block converts");
    expect(q2[0] == 129, "step 4 for a largest |value| of 6 (127 + 2)");
    float out[32];
    ergo::q2_dequant_row(q2, 32, out);
    expect(out[0] == 6.0f && out[17] == -6.0f, "+-6 at +-1.5 steps");
    expect(out[1] == -2.0f && out[2] == 2.0f && out[16] == 2.0f, "-0.5, +1 and 0 to the inner levels -2, +2, +2");
    expect((q2[1] & 3) == 3 && ((q2[1] >> 2) & 3) == 1 && ((q2[1] >> 4) & 3) == 2, "codes of values 0, 1, 2 in byte 1");
}

/// A step past E8M0 refuses the whole call and leaves the output untouched; null pointers refuse; all-zero gives
/// the smallest step.
void test_refusals() {
    std::vector<uint8_t> mx = random_blocks(4, 120, 130, 3u);
    mx[2 * ref::kBlockBytes] = 253;          // block 2: scale 2^126 with a code of 6 needs 2^128
    mx[2 * ref::kBlockBytes + 1] = 0x07;
    std::vector<uint8_t> q2(4 * (size_t) ergo::kQ2BlockBytes, 0xEE);
    expect(!ergo::mxfp4_to_q2(mx.data(), 4, q2.data()), "a step past E8M0 is refused");
    expect(std::all_of(q2.begin(), q2.end(), [](uint8_t v) { return v == 0xEE; }), "and nothing was written");
    std::vector<uint8_t> nan_scale = random_blocks(2, 120, 130, 5u);
    nan_scale[ref::kBlockBytes] = 255;       // block 1: E8M0's NaN scale, even with all-zero codes
    std::fill(nan_scale.begin() + ref::kBlockBytes + 1, nan_scale.begin() + 2 * ref::kBlockBytes, (uint8_t) 0);
    expect(!ergo::mxfp4_to_q2(nan_scale.data(), 2, q2.data()) &&
               std::all_of(q2.begin(), q2.end(), [](uint8_t v) { return v == 0xEE; }),
           "a NaN scale byte (255) is refused with nothing written");
    std::vector<uint8_t> edge(ref::kBlockBytes, 0);
    edge[0] = 254;
    edge[1] = 0x04;                          // value 0: 2, the largest that still fits at scale 254 (step byte 254)
    expect(ergo::mxfp4_to_q2(edge.data(), 1, q2.data()) && q2[0] == 254, "scale 254 with a 2 takes step byte 254");
    edge[1] = 0x05;                          // value 0: 3 needs step byte 255
    std::fill(q2.begin(), q2.end(), (uint8_t) 0xEE);
    expect(!ergo::mxfp4_to_q2(edge.data(), 1, q2.data()), "scale 254 with a 3 is refused");
    expect(!ergo::mxfp4_to_q2(nullptr, 1, q2.data()) && !ergo::mxfp4_to_q2(mx.data(), 1, nullptr), "null pointers refused");
    std::vector<uint8_t> tiny(ref::kBlockBytes, 0);
    tiny[0] = 1;
    tiny[1] = 0x01;                          // value 0: 0.5 at scale 2^-126 wants step byte -1: floored at 0
    std::fill(q2.begin(), q2.end(), (uint8_t) 0xEE);
    float tv[32];
    expect(ergo::mxfp4_to_q2(tiny.data(), 1, q2.data()) && q2[0] == 0, "a step below scale byte 0 is floored at 0");
    ergo::q2_dequant_row(q2.data(), 32, tv);
    expect(std::fabs((double) tv[0] - std::ldexp(1.0, -127)) <= std::ldexp(1.0, -128), "and still lands within half a step");
    const uint8_t zero[17] = {140};
    uint8_t z2[9] = {0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE};
    expect(ergo::mxfp4_to_q2(zero, 1, z2) && z2[0] == 0, "an all-zero block takes the smallest step");
    float out[32];
    ergo::q2_dequant_row(z2, 32, out);
    expect(std::all_of(out, out + 32, [](float v) { return std::fabs(v) <= std::ldexp(1.0f, -127); }),
           "and comes back within 2^-127 of zero");
}

/// An MXFP4 expert whose every value is already a Q2 level (codes +-0.5 and +-1.5 only, so each block's step is its
/// scale) converts losslessly, so the 2-bit expert must give ref::expert_forward's output bit for bit.
void test_lossless_expert() {
    constexpr int kHidden = 64, kFf = 96;
    const size_t blocks = (size_t) (kFf * kHidden + kHidden * kFf) / ref::kBlock;
    std::mt19937 rng(11u);
    const std::vector<uint8_t> mx = ergo::fixtures::lossless_mx_expert(blocks, 11u);
    expect(ergo::fixtures::lossless_round_trips(mx), "the lossless fixture round-trips every block exactly");
    std::vector<uint8_t> q2(blocks * (size_t) ergo::kQ2BlockBytes);
    expect(ergo::mxfp4_to_q2(mx.data(), blocks, q2.data()), "lossless expert converts");
    std::vector<float> x((size_t) kHidden), norm((size_t) kHidden), want((size_t) kHidden), got((size_t) kHidden, -9.0f);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (float& v : x) v = dist(rng);
    for (float& v : norm) v = dist(rng);
    ref::expert_forward(mx.data(), kHidden, kFf, x.data(), norm.data(), 1e-6, want.data());
    ergo::q2_expert_forward(q2.data(), kHidden, kFf, x.data(), norm.data(), 1e-6, got.data());
    expect(got == want, "a lossless 2-bit expert gives the MXFP4 expert's output bit for bit");
}

/// What the 2-bit copy costs one expert on random MXFP4 weights (every code, scales 110..130): the output's relative
/// L2 change and cosine against the MXFP4 expert, printed.  The seeds are fixed, so the measured 0.514 and 0.868 are
/// deterministic; the floors (rel < 0.57, cosine > 0.83, about 10% from the measured values) guard the quantiser's
/// rounding (layout bugs already fail test_lossless_expert, which is exact).  Real experts
/// are measured on the converted pack.
void test_q2_expert_cost() {
    constexpr int kHidden = 256, kFf = 512;
    const size_t blocks = (size_t) (2 * kFf * kHidden) / ref::kBlock;
    const std::vector<uint8_t> mx = random_blocks(blocks, 110, 130, 13u);
    std::vector<uint8_t> q2(blocks * (size_t) ergo::kQ2BlockBytes);
    expect(ergo::mxfp4_to_q2(mx.data(), blocks, q2.data()), "random expert converts");
    std::mt19937 rng(17u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x((size_t) kHidden), norm((size_t) kHidden, 1.0f), a((size_t) kHidden), b((size_t) kHidden);
    for (float& v : x) v = dist(rng);
    ref::expert_forward(mx.data(), kHidden, kFf, x.data(), norm.data(), 1e-6, a.data());
    ergo::q2_expert_forward(q2.data(), kHidden, kFf, x.data(), norm.data(), 1e-6, b.data());
    double dd = 0.0, aa = 0.0, bb = 0.0, ab = 0.0;
    for (int i = 0; i < kHidden; ++i) {
        dd += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
        ab += (double) a[i] * b[i];
    }
    const double rel = std::sqrt(dd / aa), cosine = ab / std::sqrt(aa * bb);
    expect(std::isfinite(rel) && rel > 0.0 && rel < 0.57 && cosine > 0.83,
           "the 2-bit expert's change is measurable and inside its floors (rel " + std::to_string(rel) + ", cosine " +
               std::to_string(cosine) + ")");
    std::printf("q2 expert cost (random weights, hidden %d, ff %d): relative L2 change %.4f, cosine %.4f\n", kHidden, kFf,
                rel, cosine);
}

}  // namespace

int main() {
    test_layout();
    test_round_trip();
    test_known_block();
    test_refusals();
    test_lossless_expert();
    test_q2_expert_cost();
    if (g_fail) {
        std::printf("ergo_q2_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ergo_q2_test: all ok\n");
    return 0;
}
