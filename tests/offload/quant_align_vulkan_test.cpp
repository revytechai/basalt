// tests/offload/quant_align_vulkan_test.cpp - the card and the host round an expert's activations to the same bytes (#2901). MoeHandoff
// hands a layer's pairs to the card and to HostExperts, and a pair must take the same input wherever it runs; for every expert format
// HostExperts serves, the device's quantizer is held byte for byte to the host's REAL one (the CPU engine's kernels, not a model of them):
//   - NVFP4 and MXFP8: the host rounds the input rows with native_quant_act and the hidden rows with native_quant_h, both ggml's Q8_0
//     from_float of this build (fp16 d, codes rounded to nearest, a tie to even); the card's quantize_q8_0 must give the same block bytes and
//     the same dequantised values. The two CPU builds differ in ONE step: NEON takes id = 1 / d, AVX2 takes id = 127 / amax. The card is
//     held to this build's rule, and to the other build's through a scalar copy of its arithmetic (single IEEE operations, the same bits as
//     the vector ones), so an x86 host's card is checked on this arm64 host too.
//   - STQ (PAIR1): the host prepares a matrix's input with stq_prep (H (suh * x), d = amax / 16384, q15 codes rounded to nearest even);
//     the card's stq_prep must give the same codes and the same fp32 d.
// The inputs sit on and beside rounding ties (exact ties, ties within a few ulp) and are random over many binades. Falsifiers show they
// discriminate: the other build's Q8_0 rule, and an STQ reciprocal one ulp off, each give other codes on them.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/compiler.hpp"
#include "vulkan_test.hpp"

#include <cmath>
#include <cstring>
#include <random>

using namespace vkt;
namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int kQ8 = 32;            // values a Q8_0 block
constexpr int kQ8Bytes = 34;       // fp16 d and 32 codes
constexpr int kEmbd = 256, kFf = 128, kRows = 24;
constexpr int kStqN = 512, kStqRows = 32, kStqCall = 16;

float ulps(float f, int n) {
    for (int i = 0; i < std::abs(n); ++i) f = std::nextafter(f, n > 0 ? INFINITY : -INFINITY);
    return f;
}

// rows of n values: exact ties, near ties, a zero block, a lone value, random over many binades
std::vector<float> tie_rows(int rows, int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::uniform_int_distribution<int> code(-126, 125), binade(-40, 40), off(-3, 3);
    std::vector<float> x((size_t) rows * n);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < n / kQ8; ++b) {
            float* v = &x[(size_t) r * n + (size_t) b * kQ8];
            const int kind = (r * 7 + b) % 5;
            const float scale = std::ldexp(1.0f, binade(rng));
            if (kind == 0) {   // d a power of two: x = (n + 1/2) d is a tie under either rule
                for (int j = 0; j < kQ8; ++j) v[j] = ((float) code(rng) + 0.5f) * scale;
                v[0] = 127.0f * scale;
            } else if (kind == 1) {   // a random amax: (n + 1/2) / id and its neighbours
                const float amax = scale * (1.0f + std::fabs(u(rng)));
                const float id = 1.0f / (amax / 127.0f);
                for (int j = 0; j < kQ8; ++j) v[j] = ulps(((float) code(rng) + 0.5f) / id, off(rng));
                v[5] = amax;
            } else if (kind == 2) {   // the same against 127 / amax
                const float amax = scale * (1.0f + std::fabs(u(rng)));
                const float id = 127.0f / amax;
                for (int j = 0; j < kQ8; ++j) v[j] = ulps(((float) code(rng) + 0.5f) / id, off(rng));
                v[9] = -amax;
            } else if (kind == 3) {
                for (int j = 0; j < kQ8; ++j) v[j] = u(rng) * std::ldexp(1.0f, binade(rng) / 4) * scale;
            } else {   // a zero block, or one lone value
                for (int j = 0; j < kQ8; ++j) v[j] = 0.0f;
                if (b % 2) v[17] = -scale;
            }
        }
    return x;
}

// the other CPU build's Q8_0 block, from its own single operations: NEON id = 1 / (amax / 127), AVX2 id = 127 / amax; d fp16, ties to even
void q8_rule_block(const float* v, bool avx2, uint8_t* out) {
    float amax = 0.0f;
    for (int j = 0; j < kQ8; ++j) amax = std::fmax(amax, std::fabs(v[j]));
    const float d = amax / 127.0f;
    const float id = avx2 ? (amax != 0.0f ? 127.0f / amax : 0.0f) : (d != 0.0f ? 1.0f / d : 0.0f);
    const uint16_t dh = to_half(d);
    std::memcpy(out, &dh, 2);
    for (int j = 0; j < kQ8; ++j) out[2 + j] = (uint8_t) (int8_t) std::nearbyint(v[j] * id);
}

struct Q8Out {
    std::vector<uint8_t> bytes;
    std::vector<float> values;
    bool ok = false;
};

// the device's quantize_q8_0 of rows [rows][n]: the blocks and the dequantised values
Q8Out device_q8(VulkanDevice& dev, const std::vector<float>& x, int rows, int n) {
    Q8Out r;
    const uint64_t total = (uint64_t) rows * n, bytes = total / kQ8 * kQ8Bytes;
    Span sx = upload_floats(dev, x);
    Buffer qb;
    if (!dev.alloc((bytes + 3) / 4 * 4, false, qb).ok) return r;
    Span sq{qb, 0, total, Dtype::Q8_0};
    Span sr = upload_floats(dev, std::vector<float>(total, -7.0f));
    const Outcome o = dev.ops().quantize_q8_0(dev, dev.queue(), sx, sq, sr, rows, n);
    CHECK_MSG(o.ok, "quantize_q8_0: %s", o.why.c_str());
    if (o.ok) {
        r.bytes.resize((size_t) bytes);
        r.ok = dev.sync().ok && dev.download(qb, 0, r.bytes.data(), bytes, dev.queue()).ok;
        r.values = download_floats(dev, sr);
    }
    dev.free(sx.buf);
    dev.free(qb);
    dev.free(sr.buf);
    return r;
}

// first differing block of two Q8_0 byte runs, or -1
long first_block(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        if (a[i] != b[i]) return (long) (i / kQ8Bytes);
    return a.size() == b.size() ? -1 : 0;
}

long count_blocks(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    long n = 0;
    for (size_t k = 0; k + kQ8Bytes <= a.size() && k + kQ8Bytes <= b.size(); k += kQ8Bytes) n += std::memcmp(&a[k], &b[k], kQ8Bytes) != 0;
    return n;
}

// the host's own rounding of rows through the engine's entry for this format: input rows (gate/up) or hidden rows (down)
void host_q8(const cpu::NativeFmt& f, bool hidden, const std::vector<float>& x, int rows, int n, std::vector<uint8_t>& bytes, std::vector<float>& values) {
    const size_t row_bytes = (size_t) n / kQ8 * kQ8Bytes;
    bytes.assign((size_t) rows * row_bytes, 0);
    values.assign((size_t) rows * n, 0.0f);
    std::vector<uint8_t> buf(std::max<size_t>(hidden ? f.h_bytes : f.act_bytes, row_bytes) + 64);
    for (int r = 0; r < rows; ++r) {
        if (hidden) cpu::native_quant_h(f, x.data() + (size_t) r * n, buf.data());
        else cpu::native_quant_act(f, x.data() + (size_t) r * n, buf.data());
        std::memcpy(&bytes[(size_t) r * row_bytes], buf.data(), row_bytes);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(buf.data(), values.data() + (size_t) r * n, n);
    }
}

void check_q8_format(VulkanDevice& dev, const char* name, int type) {
    cpu::NativeFmt f;
    std::string err;
    CHECK_MSG(cpu::native_fmt(type, type, kEmbd, kFf, f, err, 0.0f), "%s: native_fmt: %s", name, err.c_str());
    CHECK_MSG(f.gu_act == GGML_TYPE_Q8_0 && f.d_act == GGML_TYPE_Q8_0, "%s: the host's activations are not Q8_0", name);
    for (const bool hidden : {false, true}) {
        const int n = hidden ? kFf : kEmbd;
        const std::vector<float> x = tie_rows(kRows, n, hidden ? 31u : 17u);
        std::vector<uint8_t> want;
        std::vector<float> want_v;
        host_q8(f, hidden, x, kRows, n, want, want_v);
        const Q8Out got = device_q8(dev, x, kRows, n);
        if (!got.ok) { CHECK_MSG(false, "%s: no device output", name); continue; }
        const long fb = first_block(got.bytes, want);
        // the same bits, or NaN on both (a block whose fp16 d overflows: the default NaN's sign is the architecture's own)
        const auto same_value = [](float a, float b) { return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b)); };
        bool values_same = got.values.size() == want_v.size();
        for (size_t i = 0; values_same && i < want_v.size(); ++i) values_same = same_value(got.values[i], want_v[i]);
        CHECK_MSG(fb < 0, "%s %s rows: the card's Q8_0 blocks differ from the host's in %ld of %zu blocks (first: block %ld)", name,
                  hidden ? "hidden" : "input", count_blocks(got.bytes, want), want.size() / kQ8Bytes, fb);
        long nv = 0, first_v = -1;
        for (size_t i = 0; i < want_v.size(); ++i)
            if (!same_value(got.values[i], want_v[i])) { if (first_v < 0) first_v = (long) i; ++nv; }
        CHECK_MSG(values_same, "%s %s rows: the card's rounded values differ from the host's at %ld of %zu (first %ld: card %a, host %a)", name,
                  hidden ? "hidden" : "input", nv, want_v.size(), first_v, first_v < 0 ? 0.0 : (double) got.values[(size_t) first_v],
                  first_v < 0 ? 0.0 : (double) want_v[(size_t) first_v]);
        std::printf("%s %s rows (%d x %d): blocks %s, values %s\n", name, hidden ? "hidden" : "input", kRows, n, fb < 0 ? "byte-equal" : "DIFFER",
                    values_same ? "bit-equal" : "DIFFER");
    }
}

// the card under either CPU build's rule against that rule's arithmetic; and the two rules differ on these inputs (the falsifier)
void check_q8_rules(VulkanDevice& dev) {
    const std::vector<float> x = tie_rows(kRows, kEmbd, 53u);
    const size_t blocks = x.size() / kQ8;
    std::vector<uint8_t> neon(blocks * kQ8Bytes), avx2(blocks * kQ8Bytes);
    for (size_t b = 0; b < blocks; ++b) {
        q8_rule_block(&x[b * kQ8], false, &neon[b * kQ8Bytes]);
        q8_rule_block(&x[b * kQ8], true, &avx2[b * kQ8Bytes]);
    }
    const long apart = count_blocks(neon, avx2);
    CHECK_MSG(apart > 0, "falsifier: the NEON and the AVX2 rules agree on every block, so the inputs do not tell them apart");
    std::printf("the NEON and AVX2 rules differ in %ld of %zu blocks of these inputs\n", apart, blocks);
    const uint32_t mine = dev.q8_rule();
    CHECK_MSG(mine == (basalt::platform::kArm64 ? VulkanDevice::kQ8RuleReciprocal : VulkanDevice::kQ8RuleRatio),
              "the card's default Q8_0 rule %u is not this build's CPU rule", mine);
    for (const uint32_t rule : {VulkanDevice::kQ8RuleReciprocal, VulkanDevice::kQ8RuleRatio}) {
        dev.set_q8_rule(rule);
        const Q8Out got = device_q8(dev, x, kRows, kEmbd);
        const std::vector<uint8_t>& want = rule == VulkanDevice::kQ8RuleRatio ? avx2 : neon;
        const long fb = got.ok ? first_block(got.bytes, want) : 0;
        CHECK_MSG(got.ok && fb < 0, "the card under the %s rule differs from it in %ld blocks (first: block %ld)", rule == VulkanDevice::kQ8RuleRatio ? "AVX2" : "NEON",
                  got.ok ? count_blocks(got.bytes, want) : -1L, fb);
        std::printf("the card under the %s rule: %s\n", rule == VulkanDevice::kQ8RuleRatio ? "AVX2 (127 / amax)" : "NEON (1 / d)", got.ok && fb < 0 ? "byte-equal" : "DIFFER");
    }
    dev.set_q8_rule(mine);
}

std::vector<uint8_t> f16_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) { const uint16_t h = to_half(v[i]); std::memcpy(b.data() + 2 * i, &h, 2); }
    return b;
}

// the card's codes and scales against the host's, bit for bit
void stq_compare(VulkanDevice& dev, const Span& sqi, const Span& sd, const std::vector<cpu::Exl3Act>& want, cpu::Exl3Isa isa) {
    const std::vector<int32_t> qi = download_ints(dev, sqi);
    const std::vector<float> d = download_floats(dev, sd);
    long codes = 0, scales = 0;
    for (int t = 0; t < kStqRows; ++t) {
        for (int i = 0; i < kStqN; ++i) codes += qi[(size_t) t * kStqN + i] != (int) want[(size_t) t].qi[i];
        for (int b = 0; b < kStqN / cpu::kExl3Had; ++b) {
            scales += std::memcmp(&d[(size_t) t * (kStqN / cpu::kExl3Had) + b], &want[(size_t) t].d[b], 4) != 0;
        }
    }
    CHECK_MSG(codes == 0, "STQ: the card's q15 codes differ from the host's at %ld of %d", codes, kStqRows * kStqN);
    CHECK_MSG(scales == 0, "STQ: the card's fp32 d differs from the host's in %ld blocks", scales);
    std::printf("STQ stq_prep (%d x %d, host %s): codes %s (%ld differ), scales %s\n", kStqRows, kStqN, cpu::exl3_isa_name(isa),
                codes == 0 ? "equal" : "DIFFER", codes, scales == 0 ? "bit-equal" : "DIFFER");
}

// the falsifier: a scalar copy of the prep (the same butterflies, then 16384 / amax) reproduces the host's codes, and the same with the
// reciprocal one ulp off does not, so a card whose division is a few ulp off fails the comparison on these inputs
void stq_falsifier(const std::vector<float>& x, const std::vector<float>& suh, const std::vector<cpu::Exl3Act>& want) {
    long copy_off = 0, ulp_off = 0;
    const float had = 1.0f / std::sqrt((float) cpu::kExl3Had);
    for (int t = 0; t < kStqRows; ++t)
        for (int b = 0; b < kStqN / cpu::kExl3Had; ++b) {
            float v[cpu::kExl3Had];
            for (int i = 0; i < cpu::kExl3Had; ++i) v[i] = x[(size_t) t * kStqN + b * cpu::kExl3Had + i] * from_half(to_half(suh[(size_t) (b * cpu::kExl3Had + i)]));
            for (int len = 1; len < cpu::kExl3Had; len <<= 1)
                for (int i = 0; i < cpu::kExl3Had; i += 2 * len)
                    for (int j = i; j < i + len; ++j) {
                        const float a = v[j], c = v[j + len];
                        v[j] = a + c;
                        v[j + len] = a - c;
                    }
            float amax = 0.0f;
            for (float& f : v) { f *= had; amax = std::fmax(amax, std::fabs(f)); }
            if (amax < cpu::kExl3MinAmax) continue;
            const float inv = 16384.0f / amax, inv_off = ulps(inv, 1);
            for (int i = 0; i < cpu::kExl3Had; ++i) {
                const int16_t h = want[(size_t) t].qi[b * cpu::kExl3Had + i];
                copy_off += (int) std::nearbyint(v[i] * inv) != h;
                ulp_off += (int) std::nearbyint(v[i] * inv_off) != h;
            }
        }
    CHECK_MSG(copy_off == 0, "STQ falsifier: the scalar copy of the prep differs from the host's codes at %ld places", copy_off);
    CHECK_MSG(ulp_off > 0, "STQ falsifier: a reciprocal one ulp off gives the host's codes everywhere, so the inputs do not discriminate");
    std::printf("STQ falsifier: the scalar copy matches the host (%ld differ); a reciprocal one ulp off differs at %ld codes\n", copy_off, ulp_off);
}

// STQ: the host's stq_prep (this build's kernels) against the card's
void check_stq(VulkanDevice& dev) {
    if (!op_present(dev, dev.ops().stq_prep != nullptr, "stq_prep")) return;
    std::mt19937 rng(71);
    std::uniform_real_distribution<float> su(0.004f, 0.02f);
    std::vector<float> suh((size_t) kStqN);
    for (float& s : suh) s = (rng() & 1) ? su(rng) : -su(rng);
    const std::vector<uint8_t> suh_b = f16_bytes(suh);
    std::vector<float> x = tie_rows(kStqRows, kStqN, 97u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> uu(-1.f, 1.f);
    for (int t = 0; t < kStqRows / 2; ++t)   // rows the way hidden states look (normal, one dominant component), and flat ones whose codes fill the range
        for (int i = 0; i < kStqN; ++i) x[(size_t) t * kStqN + i] = t % 2 ? uu(rng) : (i == 70 ? 40.0f + (float) t : nd(rng));
    const cpu::Exl3Isa isa = cpu::exl3_isa();
    std::vector<cpu::Exl3Act> want((size_t) kStqRows);
    for (int t = 0; t < kStqRows; ++t) cpu::stq_prep(isa, x.data() + (size_t) t * kStqN, suh_b.data(), kStqN, want[(size_t) t]);
    Span sx = upload_floats(dev, x);
    Buffer sb;
    CHECK(dev.alloc(suh_b.size(), false, sb).ok);
    CHECK(dev.upload(sb, 0, suh_b.data(), suh_b.size(), dev.queue()).ok);
    Span ssuh{sb, 0, (uint64_t) kStqN, Dtype::F16};
    Span sqi = upload_ints(dev, std::vector<int32_t>((size_t) kStqRows * kStqN, -7));
    Span sd = upload_floats(dev, std::vector<float>((size_t) kStqRows * (kStqN / cpu::kExl3Had), -7.0f));
    Outcome o;
    for (int t0 = 0; t0 < kStqRows && o.ok; t0 += kStqCall) {   // the op takes up to 16 tokens a call
        const Span px{sx.buf, (uint64_t) t0 * kStqN, (uint64_t) kStqCall * kStqN, Dtype::F32};
        const Span pq{sqi.buf, (uint64_t) t0 * kStqN, (uint64_t) kStqCall * kStqN, Dtype::I32};
        const Span pd{sd.buf, (uint64_t) t0 * (kStqN / cpu::kExl3Had), (uint64_t) kStqCall * (kStqN / cpu::kExl3Had), Dtype::F32};
        o = dev.ops().stq_prep(dev, dev.queue(), px, ssuh, pq, pd, kStqN, kStqCall);
    }
    CHECK_MSG(o.ok, "stq_prep: %s", o.why.c_str());
    if (o.ok) {
        stq_compare(dev, sqi, sd, want, isa);
        stq_falsifier(x, suh, want);
    }
    for (Span* s : {&sx, &ssuh, &sqi, &sd}) dev.free(s->buf);
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    check_q8_format(dev, "NVFP4", GGML_TYPE_NVFP4);
    check_q8_format(dev, "MXFP8", GGML_TYPE_MXFP8);
    check_q8_rules(dev);
    check_stq(dev);
    return finish("quant_align_vulkan_test");
}
