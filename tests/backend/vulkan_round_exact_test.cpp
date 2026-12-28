// tests/backend/vulkan_round_exact_test.cpp - the rounding ops of the Vulkan backend are bit-exact on ANY conforming driver, not only where the division is
// correctly rounded (#2901). Every op that turns f32 into int8 codes (quantize_q8_0, the int8 KV append, the W8A8 head's activation) divides: d = amax / 127,
// id = 1 / d (or x / scale), q = rint(x * id). Vulkan allows a few ulp on a division and a reciprocal, NVIDIA's compiler uses a fast reciprocal, and a value that sits on
// or within an ulp of a tie then rounds to the other code, so the same row gives another byte than the CPU engine's. The reference here is plain C++ (IEEE division,
// round half to even), with no engine kernels, so this runs on every build. The inputs are built to sit on and next to ties:
//   - ties exactly: d a power of two, x = (n + 0.5) d, so x * id is n + 0.5 for the correct id;
//   - near ties: for a random scale, x = (n + 0.5) / id and its neighbours at +-1, 2, 3 ulp, where an id one ulp off, or a product rounded the other way, changes the code;
//   - random rows over twenty binades, and blocks with a zero, a lone value and a value at the largest magnitude.
// A falsifier shows the inputs are discriminating: the same reference with the reciprocal one ulp off differs from the right one at many codes (the kind of difference
// a fast reciprocal makes), so a driver that does that fails this test. On a device with exact division (lavapipe) the test passes; on a driver with an inexact one it
// fails before the shaders compute the quotient by integer arithmetic.
#include "vulkan_test_util.hpp"

#include "kvqsa_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

using namespace vkt;

namespace {

float next_up(float f, int ulps) {
    for (int i = 0; i < std::abs(ulps); ++i) f = std::nextafter(f, ulps > 0 ? INFINITY : -INFINITY);
    return f;
}

// ---- the references: IEEE division, one multiply, round half to even
struct Q8Block { uint16_t d16; int8_t q[32]; };

Q8Block ref_q8(const float* x, float id_error_ulps = 0) {
    Q8Block b{};
    float amax = 0;
    for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    if (id_error_ulps != 0) id = next_up(id, (int) id_error_ulps);
    b.d16 = to_half(d);
    for (int j = 0; j < 32; ++j) b.q[j] = (int8_t) std::nearbyint(x[j] * id);
    return b;
}

// ---- the inputs
std::vector<float> make_rows(size_t blocks, uint32_t seed, int* ties_exact = nullptr, int* near_ties = nullptr) {
    std::mt19937 rng(seed);
    std::vector<float> x(blocks * 32, 0.0f);
    size_t b = 0;
    const auto put = [&](const std::vector<float>& v) { for (int j = 0; j < 32; ++j) x[b * 32 + j] = v[(size_t) j]; ++b; };
    // exact ties: d = 2^e, amax = 127 d, x = (n + 0.5) d
    for (int e = -12; e <= 12 && b < blocks; ++e) {
        std::vector<float> v(32);
        const float d = std::ldexp(1.0f, e);
        v[0] = 127.0f * d;
        for (int j = 1; j < 32; ++j) v[(size_t) j] = ((float) (rng() % 126) + 0.5f) * d * (rng() & 1 ? 1.0f : -1.0f);
        put(v);
        if (ties_exact) *ties_exact += 31;
    }
    // near ties: a random amax, id as the reference computes it, x = (n + 0.5) / id and its neighbours
    while (b < blocks * 3 / 5) {
        std::vector<float> v(32);
        const float amax = std::ldexp(1.0f + (float) (rng() % 8388608) / 8388608.0f, (int) (rng() % 30) - 15);
        const float d = amax / 127.0f, id = 1.0f / d;
        v[0] = amax;
        for (int j = 1; j < 32; ++j) {
            const float n = (float) (rng() % 126);
            float t = (n + 0.5f) / id;
            t = next_up(t, (int) (rng() % 7) - 3);
            if (std::fabs(t) > amax) t = amax;
            v[(size_t) j] = rng() & 1 ? t : -t;
        }
        put(v);
        if (near_ties) *near_ties += 31;
    }
    // random rows over twenty binades, with the odd zero and lone value
    while (b < blocks) {
        std::vector<float> v(32);
        const int kind = (int) (rng() % 8);
        const float scale = std::ldexp(1.0f, (int) (rng() % 40) - 20);
        for (int j = 0; j < 32; ++j) v[(size_t) j] = ((float) rng() / 4294967296.0f * 2.0f - 1.0f) * scale;
        if (kind == 0) std::fill(v.begin(), v.end(), 0.0f);
        if (kind == 1) { std::fill(v.begin(), v.end(), 0.0f); v[(size_t) (rng() % 32)] = scale; }
        if (kind == 2) v[(size_t) (rng() % 32)] = 60000.0f * (rng() & 1 ? 1.0f : -1.0f);
        put(v);
    }
    return x;
}

// groups of 64 for the KV cache: a block of the generator, then the same block at half size (so the group's amax and its ties are the block's)
std::vector<float> make_groups(size_t groups, uint32_t seed, int* ties, int* near) {
    const std::vector<float> blocks = make_rows(groups, seed, ties, near);
    std::vector<float> x(groups * 64);
    for (size_t g = 0; g < groups; ++g)
        for (int j = 0; j < 32; ++j) {
            x[g * 64 + (size_t) j] = blocks[g * 32 + (size_t) j];
            x[g * 64 + 32 + (size_t) j] = blocks[g * 32 + (size_t) j] * 0.5f;
        }
    return x;
}


// ---------------------------------------------------------------------------------------------------------------------------------- quantize_q8_0
void test_quantize(Device& dev) {
    if (!op_present(dev, dev.ops().quantize_q8_0 != nullptr, "quantize_q8_0")) return;
    const int rows = 64, n = 32 * 40;   // 2560 blocks
    const size_t blocks = (size_t) rows * n / 32;
    int ties = 0, near = 0;
    const std::vector<float> x = make_rows(blocks, 101, &ties, &near);
    Span sx = upload_floats(dev, x);
    Span sq = upload_bytes(dev, std::vector<uint8_t>(blocks * 34, 0xEE), Dtype::Q8_0, (uint64_t) rows * n);
    Span sr = upload_floats(dev, std::vector<float>(x.size(), -1.0f));
    const Outcome o = dev.ops().quantize_q8_0(dev, dev.queue(), sx, sq, sr, rows, n);
    CHECK_MSG(o.ok, "quantize_q8_0: %s", o.why.c_str());
    if (o.ok) {
        const std::vector<uint8_t> got = read_bytes(dev, sq, 0, blocks * 34);
        const std::vector<float> rounded = download_floats(dev, sr);
        size_t bad_blocks = 0, bad_codes = 0, bad_scales = 0, bad_rounded = 0;
        for (size_t b = 0; b < blocks; ++b) {
            const Q8Block r = ref_q8(&x[b * 32]);
            uint16_t d16;
            std::memcpy(&d16, &got[b * 34], 2);
            bool bad = false;
            if (d16 != r.d16) { ++bad_scales; bad = true; }
            for (int j = 0; j < 32; ++j) {
                if ((int8_t) got[b * 34 + 2 + (size_t) j] != r.q[j]) { ++bad_codes; bad = true; }
                const float want = from_half(r.d16) * (float) r.q[j];
                if (std::memcmp(&want, &rounded[b * 32 + (size_t) j], 4) != 0) ++bad_rounded;
            }
            bad_blocks += bad ? 1 : 0;
        }
        std::printf("quantize_q8_0: %zu blocks (%d values on exact ties, %d on or within 3 ulp of one): %zu blocks differ from the CPU bit pattern (%zu scales, %zu codes, %zu rounded values)\n", blocks, ties, near,
                    bad_blocks, bad_scales, bad_codes, bad_rounded);
        CHECK(bad_blocks == 0 && bad_rounded == 0);
    }
    // falsifier: a reciprocal one ulp off (what a fast reciprocal does) gives other codes on these very inputs, so a driver that did would fail the check above
    size_t other = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const Q8Block r = ref_q8(&x[b * 32]), w = ref_q8(&x[b * 32], 1), w2 = ref_q8(&x[b * 32], -1);
        for (int j = 0; j < 32; ++j) other += (r.q[j] != w.q[j] || r.q[j] != w2.q[j]) ? 1 : 0;
    }
    std::printf("quantize_q8_0 falsifier: with the reciprocal one ulp off, %zu of %zu codes change\n", other, (size_t) blocks * 32);
    CHECK_MSG(other > 20, "the inputs do not tell a reciprocal one ulp off from the right one (%zu codes)", other);
    for (const Span& s : {sx, sq, sr}) release(dev, s);
}

// ---------------------------------------------------------------------------------------------------------------------------------- the int8 KV append
struct KvShape { int kv, hd, page, cells; };
struct KvTally { size_t bad_groups = 0, bad_codes = 0, groups = 0; };

// the groups of 64 of one pool (K or V) against the CPU's scale and codes, added to the tally
void tally_kv_groups(KvTally& t, const KvShape& shape, const std::vector<float>& src, const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales) {
    const int kKv = shape.kv, kHd = shape.hd, kPage = shape.page, kCells = shape.cells;
    for (int cell = 0; cell < kCells; ++cell)
        for (int h = 0; h < kKv; ++h) {
            // the pool's row of this cell and kv head: [page][kv head][page_size][head_dim]
            const uint64_t row = ((uint64_t) (cell / kPage) * kKv + h) * kPage + cell % kPage;
            const float* in = &src[((size_t) cell * kKv + h) * kHd];
            for (int g = 0; g < kHd / 64; ++g) {
                ++t.groups;
                float amax = 0;
                for (int i = 0; i < 64; ++i) amax = std::fmax(amax, std::fabs(std::fmin(std::fmax(in[g * 64 + i], -65504.0f), 65504.0f)));
                const uint16_t sbits = amax > 0.0f ? to_half(std::fmin(amax / 127.0f, 65504.0f)) : 0;
                const float sf = from_half(sbits);
                const int qcap = sf > 0.0f ? (int) std::fmin(127.0f, std::floor(65504.0f / sf)) : 0;
                uint16_t got_bits;
                std::memcpy(&got_bits, &scales[(row * (kHd / 64) + (uint64_t) g) * 2], 2);
                bool bad = got_bits != sbits;
                for (int i = 0; i < 64; ++i) {
                    const float x = std::fmin(std::fmax(in[g * 64 + i], -65504.0f), 65504.0f);
                    int q = 0;
                    if (sf > 0.0f) q = std::max(-qcap, std::min(qcap, (int) std::nearbyint(x / sf)));
                    if ((int8_t) codes[row * kHd + (uint64_t) g * 64 + (uint64_t) i] != (int8_t) q) { ++t.bad_codes; bad = true; }
                }
                t.bad_groups += bad ? 1 : 0;
            }
        }
}

void test_kv_append(Device& dev) {
    if (!op_present(dev, dev.ops().kv_append != nullptr, "kv_append")) return;
    constexpr int kKv = 2, kHd = 64, kPage = 4, kRows = 16, kCalls = 24, kCells = kRows * kCalls;
    const uint64_t pages = kCells / kPage, page_vals = (uint64_t) kKv * kPage * kHd;
    const uint64_t vals = pages * page_vals;
    int ties = 0, near = 0;
    // the inputs: groups of 64 from the same generator (two blocks of 32 make a group); every group has its own amax
    const std::vector<float> kx = make_groups((size_t) kCells * kKv * kHd / 64, 202, &ties, &near), vx = make_groups((size_t) kCells * kKv * kHd / 64, 303, nullptr, nullptr);
    Span k = upload_bytes(dev, std::vector<uint8_t>(vals, 0), Dtype::U8, vals), v = upload_bytes(dev, std::vector<uint8_t>(vals, 0), Dtype::U8, vals);
    Span ks = upload_bytes(dev, std::vector<uint8_t>(vals / 64 * 2, 0), Dtype::F16, vals / 64), vs = upload_bytes(dev, std::vector<uint8_t>(vals / 64 * 2, 0), Dtype::F16, vals / 64);
    std::vector<int32_t> table((size_t) pages);
    for (size_t i = 0; i < table.size(); ++i) table[i] = (int32_t) i;
    Span st = upload_ints(dev, table);
    Outcome o;
    for (int c = 0; c < kCalls && o.ok; ++c) {
        std::vector<int32_t> pos((size_t) kRows);
        for (int r = 0; r < kRows; ++r) pos[(size_t) r] = c * kRows + r;
        std::vector<float> kc(kx.begin() + (size_t) c * kRows * kKv * kHd, kx.begin() + (size_t) (c + 1) * kRows * kKv * kHd);
        std::vector<float> vc(vx.begin() + (size_t) c * kRows * kKv * kHd, vx.begin() + (size_t) (c + 1) * kRows * kKv * kHd);
        Span sp = upload_ints(dev, pos), sk = upload_floats(dev, kc), sv = upload_floats(dev, vc);
        o = dev.ops().kv_append(dev, dev.queue(), {.k_pool = k, .v_pool = v, .k_scale = ks, .v_scale = vs, .page_table = st, .pos = sp, .kcur = sk, .vcur = sv, .rows = kRows, .n_head_kv = kKv, .head_dim = kHd, .page_size = kPage, .banks = nullptr});
        (void) dev.sync();
        for (const Span& s : {sp, sk, sv}) release(dev, s);
    }
    CHECK_MSG(o.ok, "kv_append int8: %s", o.why.c_str());
    if (o.ok) {
        const std::vector<uint8_t> kc = read_bytes(dev, k, 0, vals), vc = read_bytes(dev, v, 0, vals), kscale = read_bytes(dev, ks, 0, vals / 64 * 2), vscale = read_bytes(dev, vs, 0, vals / 64 * 2);
        KvTally tally;
        const KvShape shape{kKv, kHd, kPage, kCells};
        for (int which = 0; which < 2; ++which) tally_kv_groups(tally, shape, which ? vx : kx, which ? vc : kc, which ? vscale : kscale);
        const size_t bad_groups = tally.bad_groups, bad_codes = tally.bad_codes, groups = tally.groups;
        std::printf("kv_append int8: %zu groups of 64 (%d values on exact ties, %d near ones in K): %zu groups differ from the CPU bit pattern (%zu codes)\n", groups, ties, near, bad_groups, bad_codes);
        CHECK(bad_groups == 0);
    }
    for (const Span& s : {k, v, ks, vs, st}) release(dev, s);
}

// ---------------------------------------------------------------------------------------------------------------------------------- the W8A8 head
void test_head(Device& dev) {
    if (!op_present(dev, dev.ops().head_i8_w8a8 != nullptr, "head_i8_w8a8")) return;
    const int n_in = 256, rows = 8, ncols = 160;
    int ties = 0, near = 0;
    const std::vector<float> x = make_rows((size_t) ncols * n_in / 32, 404, &ties, &near);
    std::mt19937 rng(9);
    std::vector<int8_t> codes((size_t) rows * n_in);
    for (int8_t& c : codes) c = (int8_t) ((int) (rng() % 255) - 127);
    std::vector<float> sw((size_t) rows);
    for (float& s : sw) s = 1e-3f * (1.0f + (float) (rng() % 100) / 50.0f);
    std::vector<uint8_t> w(codes.size() + (size_t) rows * 4);
    std::memcpy(w.data(), codes.data(), codes.size());
    std::memcpy(w.data() + codes.size(), sw.data(), (size_t) rows * 4);
    Span sW = upload_bytes(dev, w, Dtype::U8, w.size()), sx = upload_floats(dev, x), sy = upload_floats(dev, std::vector<float>((size_t) ncols * rows, -1.0f));
    const Outcome o = dev.ops().head_i8_w8a8(dev, dev.queue(), sW, sx, sy, rows, n_in, ncols);
    CHECK_MSG(o.ok, "head_i8_w8a8: %s", o.why.c_str());
    if (o.ok) {
        const std::vector<float> got = download_floats(dev, sy);
        size_t bad = 0;
        for (int t = 0; t < ncols; ++t) {
            float amax = 0;
            for (int k = 0; k < n_in; ++k) amax = std::fmax(amax, std::fabs(x[(size_t) t * n_in + k]));
            const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
            std::vector<int> q((size_t) n_in);
            for (int k = 0; k < n_in; ++k) q[(size_t) k] = std::max(-127, std::min(127, (int) std::nearbyint(x[(size_t) t * n_in + k] * inv)));
            for (int r = 0; r < rows; ++r) {
                int64_t sum = 0;
                for (int k = 0; k < n_in; ++k) sum += (int64_t) q[(size_t) k] * codes[(size_t) r * n_in + k];
                const float want = (float) sum * s * sw[(size_t) r];
                if (std::memcmp(&want, &got[(size_t) t * rows + r], 4) != 0) ++bad;
            }
        }
        std::printf("head_i8_w8a8: %d columns of %d (%d values on exact ties, %d near): %zu of %d logits differ from the CPU bit pattern\n", ncols, n_in, ties, near, bad, ncols * rows);
        CHECK(bad == 0);
    }
    for (const Span& s : {sW, sx, sy}) release(dev, s);
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    std::printf("device %s\n", dev.desc().name.c_str());
    // ref_q8 is the NEON build's rule (id = 1 / d); an x86 build's card follows the AVX2 one by default, so the card is set to this reference's
    // (quant_align_vulkan_test holds both rules to the host's own quantizer)
    dev.set_q8_rule(VulkanDevice::kQ8RuleReciprocal);
    test_quantize(dev);
    test_kv_append(dev);
    test_head(dev);
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work");
    return finish("vulkan_round_exact_test");
}
