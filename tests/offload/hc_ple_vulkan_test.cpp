// tests/offload/hc_ple_vulkan_test.cpp - the hyper-connection read and write and the per-layer n-gram block on a Vulkan device (lavapipe in
// the host build), against a double-precision CPU reference written here from the equations of the op table's comments. The FP8 matrices
// of the read come out of a synthetic pack through the offload pack reader (the hc_fp8 records it parses), so the read is run on exactly
// the bytes and offsets the reader reports. Each op has a named tolerance and falsifiers: the reference of a wrong reading of the same
// equations must be told apart from the device's output by a wide margin.
//   hc_ple_vulkan_test hc_read | hc_write | shared_write | ple_block | ple_chain
#include "synthetic_pack.hpp"
#include "basalt/offload/ple_rows.hpp"
#include "ref_helpers.hpp"
#include "vulkan_test.hpp"

#include <cmath>
#include <functional>
#include <string>

using namespace vkt;
using basalt::offload::PleRows;
using basalt::offload::PleRowsOptions;

namespace {

// |got - ref| over the largest |ref|: the chain is f32 end to end (a norm, two projections whose f32 sums run in a fixed tree, a sigmoid)
constexpr double kHcTol = 5e-6;
constexpr double kHcWriteTol = 1e-6;   // one product and one add in f32 against double
constexpr double kPleTol = 5e-6;
constexpr double kFalsifierFactor = 100;   // a wrong reading must sit this many tolerances away

uint64_t dispatch_count(Device& d) { return static_cast<VulkanDevice&>(d).dispatch_commands(); }

using reftest::bf16_bits;
using reftest::bf16_span;
using reftest::bf16_value;
using reftest::e4m3_ref;
using reftest::upload_bytes;
Span zeros(Device& d, size_t n, float fill = -7.0f) { return upload_floats(d, std::vector<float>(n, fill)); }

double max_abs(const std::vector<double>& a) {
    double m = 0;
    for (double x : a) m = std::max(m, std::fabs(x));
    return m;
}
double rel_err(const std::vector<float>& got, const std::vector<double>& ref) {
    double worst = 0, scale = std::max(max_abs(ref), 1e-30);
    for (size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, std::fabs((double) got[i] - ref[i]) / scale);
    return worst;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

// ------------------------------------------------------------------------------------------------------------------ hyper-connection

struct HcCase {
    int n, hc, lr;
    std::vector<float> R, w_norm;
    std::vector<uint8_t> down_codes, up_codes;
    std::vector<uint16_t> down_scales, up_scales, w_inject;
};

HcCase make_hc_case(int n, int hc, int lr, uint32_t seed) {
    HcCase c;
    c.n = n; c.hc = hc; c.lr = lr;
    std::mt19937 rng(seed);
    c.R = random_floats((size_t) hc * n, -2.0f, 2.0f, seed + 1);
    c.w_norm = random_floats((size_t) hc * n, 0.5f, 1.5f, seed + 2);
    const auto codes = [&](size_t count) {
        std::vector<uint8_t> v(count);
        for (uint8_t& b : v) {   // exponents up to 10 (values to 15): no NaN code, no huge values
            const int e = (int) (rng() % 11), m = (int) (rng() % 8);
            b = (uint8_t) (((rng() & 1) << 7) | (e << 3) | m);
        }
        return v;
    };
    const auto scales = [&](size_t rows, int K) {
        std::vector<uint16_t> v(rows);
        for (uint16_t& s : v) s = bf16_bits((0.5f + (float) (rng() % 1000) / 1000.0f) / (4.0f * std::sqrt((float) K)));
        return v;
    };
    c.down_codes = codes((size_t) lr * hc * n);
    c.down_scales = scales((size_t) lr, hc * n);
    c.up_codes = codes((size_t) hc * n * lr);
    c.up_scales = scales((size_t) hc * n, lr);
    const std::vector<float> wi = random_floats((size_t) hc * hc * n, -0.05f, 0.05f, seed + 3);
    for (float f : wi) c.w_inject.push_back(bf16_bits(f));
    return c;
}

// the two matrices go through a pack: written by the offload test writer, read back by the offload reader, bytes cut by its records
struct HcPack {
    std::vector<uint8_t> down_codes, up_codes, down_scales, up_scales;
    bool ok = false;
};
HcPack through_pack(const fs::path& dir, const HcCase& c) {
    using namespace synth;
    HcPack out;
    Spec spec;
    spec.hc = {{"blk.0.hc_attn_down.weight", (uint64_t) c.lr, (uint64_t) c.hc * c.n}, {"blk.0.hc_attn_up.weight", (uint64_t) c.hc * c.n, (uint64_t) c.lr}};
    uint64_t total = 0;
    const std::vector<HcPlace> at = hc_layout(spec.hc, total);
    std::string data(total, '\0');
    std::memcpy(&data[at[0].codes], c.down_codes.data(), c.down_codes.size());
    std::memcpy(&data[at[0].scales], c.down_scales.data(), c.down_scales.size() * 2);
    std::memcpy(&data[at[1].codes], c.up_codes.data(), c.up_codes.size());
    std::memcpy(&data[at[1].scales], c.up_scales.data(), c.up_scales.size() * 2);
    spec.hc_data = data;
    Pack pack;
    std::string err;
    if (!open_spec(dir, spec, kTiny, pack, err, ("hc" + std::to_string(c.n) + ".basalt").c_str())) {
        std::printf("FAIL: the pack of the hyper-connection matrices does not open: %s\n", err.c_str());
        ++g_fail;
        return out;
    }
    const basalt::offload::PackSection* sec = pack.section("hc_fp8");
    if (sec == nullptr || pack.hc_fp8.size() != 2) { std::printf("FAIL: the reader found %zu matrices\n", pack.hc_fp8.size()); ++g_fail; return out; }
    // the reader's records: name, rows, cols, codes, scales (inside the section)
    for (const auto& m : pack.hc_fp8) {
        std::vector<uint8_t>& codes = m.name.find("down") != std::string::npos ? out.down_codes : out.up_codes;
        std::vector<uint8_t>& scales = m.name.find("down") != std::string::npos ? out.down_scales : out.up_scales;
        std::string e;
        const bool a = basalt::offload::read_span(sec->span, m.codes, m.rows * m.cols, codes, e);
        const bool b = basalt::offload::read_span(sec->span, m.scales, m.rows * 2, scales, e);
        if (!a || !b) { std::printf("FAIL: read_span: %s\n", e.c_str()); ++g_fail; return out; }
    }
    out.ok = true;
    return out;
}

struct HcRef {
    std::vector<double> xn, lo, mixed, inject;
};
enum class HcVariant { True, SiluOutside, NoRowScale, SumNotMean, E4m3Acts };

// the nearest E4M3 value (ties to the even code), found by looking at all of them: no arithmetic of the op's under test
double nearest_e4m3(double x) {
    double best = 0;
    int best_code = 0;
    double best_d = 1e300;
    for (int c = 0; c < 128; ++c) {
        if ((c & 0x7F) == 0x7F) continue;   // the NaN code
        const double v = e4m3_ref((uint8_t) c), d = std::fabs(std::fabs(x) - v);
        if (d < best_d - 1e-18 || (std::fabs(d - best_d) <= 1e-18 && (c & 1) == 0 && (best_code & 1) == 1)) { best_d = d; best = v; best_code = c; }
    }
    return x < 0 ? -best : best;
}
// a vector rounded through E4M3 in groups, each with the scale max / 448
void e4m3_round_groups(std::vector<double>& x, size_t group) {
    for (size_t at = 0; at < x.size(); at += group) {
        double mx = 0;
        for (size_t i = at; i < std::min(x.size(), at + group); ++i) mx = std::max(mx, std::fabs(x[i]));
        const double scale = mx / 448.0;
        for (size_t i = at; i < std::min(x.size(), at + group); ++i) x[i] = scale > 0 ? nearest_e4m3(x[i] / scale) * scale : 0.0;
    }
}
HcRef hc_reference(const HcCase& c, HcVariant v, float eps = 1e-6f) {
    const int n = c.n, hc = c.hc, lr = c.lr;
    HcRef r;
    r.xn.resize((size_t) hc * n);
    for (int s = 0; s < hc; ++s) {
        double ss = 0;
        for (int d = 0; d < n; ++d) ss += (double) c.R[(size_t) s * n + d] * c.R[(size_t) s * n + d];
        const double rs = 1.0 / std::sqrt(ss / n + eps);
        for (int d = 0; d < n; ++d) r.xn[(size_t) s * n + d] = c.R[(size_t) s * n + d] * rs * c.w_norm[(size_t) s * n + d];
    }
    r.lo.resize(lr);
    std::vector<double> xin = r.xn;
    if (v == HcVariant::E4m3Acts) e4m3_round_groups(xin, 512);
    for (int k = 0; k < lr; ++k) {
        double dot = 0;
        for (int i = 0; i < hc * n; ++i) dot += e4m3_ref(c.down_codes[(size_t) k * hc * n + i]) * xin[i];
        const double scale = v == HcVariant::NoRowScale ? 1.0 : (double) bf16_value(c.down_scales[k]);
        dot *= scale;
        r.lo[k] = v == HcVariant::SiluOutside ? silu(dot) / hc : silu(dot / hc);
    }
    r.mixed.assign(n, 0.0);
    std::vector<double> lin = r.lo;
    if (v == HcVariant::E4m3Acts) e4m3_round_groups(lin, (size_t) lr);
    for (int s = 0; s < hc; ++s)
        for (int d = 0; d < n; ++d) {
            const size_t row = (size_t) s * n + d;
            double dot = 0;
            for (int k = 0; k < lr; ++k) dot += e4m3_ref(c.up_codes[row * lr + k]) * lin[k];
            dot *= v == HcVariant::NoRowScale ? 1.0 : (double) bf16_value(c.up_scales[row]);
            r.mixed[d] += r.xn[row] * sigmoid(dot);
        }
    for (int d = 0; d < n; ++d) r.mixed[d] = v == HcVariant::SumNotMean ? r.mixed[d] : r.mixed[d] / hc;
    r.inject.assign(hc, 0.0);
    for (int s = 0; s < hc; ++s)
        for (int i = 0; i < hc * n; ++i) r.inject[s] += (double) bf16_value(c.w_inject[(size_t) s * hc * n + i]) * r.xn[i];
    return r;
}

// the fused read (the four per-stream norms in one dispatch, scale + silu in one) against the unfused one (a dispatch each): the same bits, and the dispatches a read makes
void check_fused_read(Device& dev, const basalt::backend::HcReadArgs& a, int n, int hc, int lr) {
    basalt::backend::HcReadArgs fu = a, un = a;
    fu.fuse = true;
    un.fuse = false;
    Span sc_u = zeros(dev, basalt::backend::hc_read_scratch_floats(n, hc, lr)), mu = zeros(dev, n), iu = zeros(dev, hc);
    Span sc_f = zeros(dev, basalt::backend::hc_read_scratch_floats(n, hc, lr)), mf = zeros(dev, n), iff = zeros(dev, hc);
    un.scratch = sc_u; un.mixed = mu; un.inject = iu;
    fu.scratch = sc_f; fu.mixed = mf; fu.inject = iff;
    const uint64_t d0 = dispatch_count(dev);
    CHECK(dev.ops().hc_read(dev, dev.queue(), un).ok);
    const uint64_t d1 = dispatch_count(dev);
    CHECK(dev.ops().hc_read(dev, dev.queue(), fu).ok);
    const uint64_t d2 = dispatch_count(dev);
    const std::vector<float> mm_u = download_floats(dev, mu), ii_u = download_floats(dev, iu), mm_f = download_floats(dev, mf), ii_f = download_floats(dev, iff);
    std::printf("hc_read fused against unfused (n %d): %llu dispatches against %llu; mixed and inject %s, bit for bit\n", n, (unsigned long long) (d2 - d1), (unsigned long long) (d1 - d0),
                std::memcmp(mm_u.data(), mm_f.data(), mm_u.size() * 4) == 0 && std::memcmp(ii_u.data(), ii_f.data(), ii_u.size() * 4) == 0 ? "the same" : "DIFFER");
    CHECK(std::memcmp(mm_u.data(), mm_f.data(), mm_u.size() * 4) == 0 && std::memcmp(ii_u.data(), ii_f.data(), ii_u.size() * 4) == 0);
    CHECK_MSG(d1 - d0 == 10 && d2 - d1 == 6, "a read is %llu dispatches unfused (expect 10) and %llu fused (expect 6)", (unsigned long long) (d1 - d0),
              (unsigned long long) (d2 - d1));
    for (Span* x : {&sc_u, &mu, &iu, &sc_f, &mf, &iff}) dev.free(x->buf);
}

// the diagnostic: E4M3-rounded activations into the two products, against a reference that rounds by looking at every E4M3 value; the plain run is far from it
void check_e4m3_read(Device& dev, const HcCase& c, const basalt::backend::HcReadArgs& a, int n, int hc, const std::vector<float>& gm) {
    basalt::backend::HcReadArgs e = a;
    Span mixed3 = zeros(dev, n), inject3 = zeros(dev, hc);
    e.mixed = mixed3; e.inject = inject3; e.act_e4m3 = true;
    const Outcome eo = dev.ops().hc_read(dev, dev.queue(), e);
    CHECK_MSG(eo.ok, "hc_read act_e4m3: %s", eo.why.c_str());
    if (eo.ok) {
        const std::vector<float> g3 = download_floats(dev, mixed3);
        const HcRef er = hc_reference(c, HcVariant::E4m3Acts);
        const double e_near = rel_err(g3, er.mixed), e_plain = rel_err(gm, er.mixed);
        std::printf("hc_read with E4M3 activations (n %d): worst rel %.3g against the rounding reference; the unrounded read is %.3g away from it\n", n, e_near, e_plain);
        CHECK_MSG(e_near <= 2e-3, "E4M3 read %.3g > 2e-3", e_near);
        CHECK_MSG(e_plain > 5 * e_near, "the unrounded read is as close as the rounded one (%.3g, %.3g): the rounding is not visible here", e_plain, e_near);
    }
    dev.free(mixed3.buf);
    dev.free(inject3.buf);
}

// A stage of the E4M3 diagnostic fails (a recording is open: the copy the diagnostic makes cannot run): the read must fail, and the
// scratch of the caller must still be the caller's (the diagnostic frees its own copies, never the caller's buffers).
void check_failed_stage_keeps_the_callers_scratch(Device& dev, const basalt::backend::HcReadArgs& a) {
    VulkanDevice& vdev = static_cast<VulkanDevice&>(dev);
    basalt::backend::HcReadArgs e = a;
    e.act_e4m3 = true;
    const uint64_t live_before = vdev.live_buffers();
    CHECK(dev.record_begin(dev.queue()).ok);
    const Outcome o = dev.ops().hc_read(dev, dev.queue(), e);
    CHECK_MSG(!o.ok, "hc_read with a recording open must be refused (the copy the E4M3 diagnostic makes cannot run)");
    Binding b;
    CHECK_MSG(vdev.binding_of(a.scratch.buf, b).ok, "the scratch of the caller was freed by the read that failed");
    CHECK_MSG(vdev.live_buffers() == live_before, "the read that failed freed %llu of the caller's buffers",
              (unsigned long long) (live_before - vdev.live_buffers()));
    std::unique_ptr<Recording> rec;
    CHECK(dev.record_end(dev.queue(), rec).ok);
    rec.reset();
}

// `tokens` rows in one call: each row's mixed and inject are the single-token read's, bit for bit (three different stacks)
void check_tokens_in_one_call(Device& dev, const HcCase& c, const basalt::backend::HcReadArgs& a, int n, int hc, int lr) {
    constexpr int T = 3;
    std::vector<float> R3;
    for (int t = 0; t < T; ++t)
        for (size_t i = 0; i < c.R.size(); ++i) R3.push_back(c.R[i] * (1.0f + 0.25f * (float) t) + 0.01f * (float) t * (float) ((i * 7) % 11));
    Span sR3 = upload_floats(dev, R3), sc3 = zeros(dev, basalt::backend::hc_read_scratch_floats(n, hc, lr, T)), sm3 = zeros(dev, (size_t) n * T), si3 = zeros(dev, (size_t) hc * T);
    basalt::backend::HcReadArgs t3 = a;
    t3.R = sR3; t3.scratch = sc3; t3.mixed = sm3; t3.inject = si3; t3.tokens = T;
    const Outcome to = dev.ops().hc_read(dev, dev.queue(), t3);
    CHECK_MSG(to.ok, "hc_read tokens %d: %s", T, to.why.c_str());
    if (to.ok) {
        const std::vector<float> m3 = download_floats(dev, sm3), i3 = download_floats(dev, si3);
        int differ = 0;
        for (int t = 0; t < T; ++t) {
            basalt::backend::HcReadArgs one = a;
            Span r1 = upload_floats(dev, std::vector<float>(R3.begin() + (long) t * hc * n, R3.begin() + (long) (t + 1) * hc * n)), m1 = zeros(dev, n), i1 = zeros(dev, hc);
            one.R = r1; one.mixed = m1; one.inject = i1;
            CHECK(dev.ops().hc_read(dev, dev.queue(), one).ok);
            const std::vector<float> gm1 = download_floats(dev, m1), gi1 = download_floats(dev, i1);
            differ += std::memcmp(gm1.data(), m3.data() + (size_t) t * n, (size_t) n * 4) != 0;
            differ += std::memcmp(gi1.data(), i3.data() + (size_t) t * hc, (size_t) hc * 4) != 0;
            for (Span* x : {&r1, &m1, &i1}) dev.free(x->buf);
        }
        std::printf("hc_read over %d tokens in one call (n %d): %d of %d rows' outputs differ from the single-token read's bits\n", T, n, differ, 2 * T);
        CHECK(differ == 0);
        CHECK(std::memcmp(m3.data(), m3.data() + n, (size_t) n * 4) != 0);   // the rows are different rows
    }
    basalt::backend::HcReadArgs bad3 = t3;
    bad3.act_e4m3 = true;
    CHECK(!dev.ops().hc_read(dev, dev.queue(), bad3).ok);
    bad3 = t3;
    bad3.scratch.count = basalt::backend::hc_read_scratch_floats(n, hc, lr);   // one token's scratch for three
    CHECK(!dev.ops().hc_read(dev, dev.queue(), bad3).ok);
    for (Span* x : {&sR3, &sc3, &sm3, &si3}) dev.free(x->buf);
}

int mode_hc_read(Device& dev, const fs::path& dir) {
    if (!op_present(dev, dev.ops().hc_read != nullptr, "hc_read")) return 1;
    struct Shape { int n, hc, lr; const char* what; };
    for (const Shape s : {Shape{512, 4, 64, "the synthetic pack's width"}, Shape{2048, 4, 256, "Qwen4-35B-A3B's widths"}}) {
        const HcCase c = make_hc_case(s.n, s.hc, s.lr, 100 + (uint32_t) s.n);
        const HcPack hp = through_pack(dir, c);
        if (!hp.ok) return 1;
        CHECK(hp.down_codes == c.down_codes && hp.up_codes == c.up_codes);   // the reader's records cut exactly the bytes put in
        Span R = upload_floats(dev, c.R), wn = upload_floats(dev, c.w_norm);
        Span dc = upload_bytes(dev, hp.down_codes), uc = upload_bytes(dev, hp.up_codes);
        Span ds = upload_bytes(dev, hp.down_scales, Dtype::BF16, hp.down_scales.size() / 2), us = upload_bytes(dev, hp.up_scales, Dtype::BF16, hp.up_scales.size() / 2);
        Span wi = bf16_span(dev, c.w_inject);
        Span scratch = zeros(dev, basalt::backend::hc_read_scratch_floats(s.n, s.hc, s.lr)), mixed = zeros(dev, s.n), inject = zeros(dev, s.hc);
        basalt::backend::HcReadArgs a;
        a.R = R; a.w_norm = wn; a.down_codes = dc; a.down_scales = ds; a.up_codes = uc; a.up_scales = us; a.w_inject = wi;
        a.scratch = scratch; a.mixed = mixed; a.inject = inject; a.n_embd = s.n; a.hc = s.hc; a.hc_lr = s.lr;
        const Outcome o = dev.ops().hc_read(dev, dev.queue(), a);
        CHECK_MSG(o.ok, "hc_read (%s): %s", s.what, o.why.c_str());
        if (!o.ok) continue;
        const std::vector<float> gm = download_floats(dev, mixed), gi = download_floats(dev, inject);
        const HcRef ref = hc_reference(c, HcVariant::True);
        const double em = rel_err(gm, ref.mixed), ei = rel_err(gi, ref.inject);
        std::printf("hc_read (%s, n %d hc %d lr %d): mixed worst rel %.3g, inject worst rel %.3g (tolerance %.3g)\n", s.what, s.n, s.hc, s.lr, em, ei, kHcTol);
        CHECK_MSG(em <= kHcTol, "mixed %.3g > %.3g", em, kHcTol);
        CHECK_MSG(ei <= kHcTol, "inject %.3g > %.3g", ei, kHcTol);
        // falsifiers: the same equations read wrongly are far from the device
        for (HcVariant v : {HcVariant::SiluOutside, HcVariant::NoRowScale, HcVariant::SumNotMean}) {
            const HcRef w = hc_reference(c, v);
            const double e = rel_err(gm, w.mixed);
            CHECK_MSG(e > kFalsifierFactor * kHcTol, "hc_read: wrong reading %d is only %.3g from the device", (int) v, e);
        }
        check_e4m3_read(dev, c, a, s.n, s.hc, gm);
        check_failed_stage_keeps_the_callers_scratch(dev, a);
        check_fused_read(dev, a, s.n, s.hc, s.lr);
        // without an injection matrix the injection is left alone and the mixed row is the same
        basalt::backend::HcReadArgs b = a;
        b.w_inject = Span{};
        Span mixed2 = zeros(dev, s.n), inject2 = zeros(dev, s.hc, 5.0f);
        b.mixed = mixed2; b.inject = inject2;
        CHECK(dev.ops().hc_read(dev, dev.queue(), b).ok);
        const std::vector<float> gm2 = download_floats(dev, mixed2), gi2 = download_floats(dev, inject2);
        CHECK(std::memcmp(gm.data(), gm2.data(), gm.size() * 4) == 0);
        CHECK(gi2[0] == 5.0f && gi2[s.hc - 1] == 5.0f);
        check_tokens_in_one_call(dev, c, a, s.n, s.hc, s.lr);
        // refusals
        basalt::backend::HcReadArgs bad = a;
        bad.scratch.count = 10;
        const Outcome r1 = dev.ops().hc_read(dev, dev.queue(), bad);
        CHECK(!r1.ok && has(r1.why, "scratch") && has(r1.why, "10"));
        bad = a;
        bad.hc_lr = 63;   // K of the up projection must be a multiple of 4
        CHECK(!dev.ops().hc_read(dev, dev.queue(), bad).ok);
        for (Span* t : {&R, &wn, &dc, &uc, &ds, &us, &wi, &scratch, &mixed, &inject, &mixed2, &inject2}) dev.free(t->buf);
    }
    return 0;
}

// The shared expert's tail and the stack write in one dispatch, against the four ops it replaces (scale 0.5, hc_write of the shared expert's gate over a zero row, add of the routed experts', the
// stack's hc_write): every output bit the same, over one token and several, with tied and zero values, in place and not, and one dispatch where there were four.
int mode_shared_write(Device& dev) {
    if (!op_present(dev, dev.ops().shared_write != nullptr, "shared_write")) return 1;
    const OpTable& t = dev.ops();
    for (const int n : {512, 2048})
        for (const int T : {1, 3}) {
            const int hc = 4;
            std::vector<float> R = random_floats((size_t) T * hc * n, -2, 2, 31), sh = random_floats((size_t) T * n, -2, 2, 32), sl = random_floats((size_t) T, -6, 6, 33), ex = random_floats((size_t) T * n, -2, 2, 34),
                               inj = random_floats((size_t) T * hc, -6, 6, 35);
            for (int i = 0; i < n && i < 40; ++i) { sh[(size_t) i] = 0.0f; ex[(size_t) i] = (i % 2) ? -0.0f : 0.0f; }   // zeros of both signs: the 0.0 base and the sums of zeros are kept
            if (n > 40) sh[40] = -0.0f;
            // the unfused path: scale, hc_write over a zero row, add, hc_write
            Span sR = upload_floats(dev, R), ssh = upload_floats(dev, sh), ssl = upload_floats(dev, sl), sex = upload_floats(dev, ex), sinj = upload_floats(dev, inj), zero = zeros(dev, (size_t) T * n, 0.0f), shg = zeros(dev, (size_t) T * n),
                 out_u = zeros(dev, (size_t) T * hc * n), out_f = zeros(dev, (size_t) T * hc * n);
            const uint64_t d0 = dispatch_count(dev);
            CHECK(t.scale(dev, dev.queue(), ssh, 0.5f).ok);
            basalt::backend::HcWriteArgs w1;
            w1.R = zero; w1.block_out = ssh; w1.inject = ssl; w1.out = shg; w1.n_embd = n; w1.hc = 1; w1.tokens = T;
            CHECK(t.hc_write(dev, dev.queue(), w1).ok);
            CHECK(t.add(dev, dev.queue(), shg, sex).ok);
            basalt::backend::HcWriteArgs w2;
            w2.R = sR; w2.block_out = shg; w2.inject = sinj; w2.out = out_u; w2.n_embd = n; w2.hc = hc; w2.tokens = T;
            CHECK(t.hc_write(dev, dev.queue(), w2).ok);
            const uint64_t d1 = dispatch_count(dev);
            // the fused op on the original (unscaled) shared output
            Span ssh0 = upload_floats(dev, sh);
            basalt::backend::SharedWriteArgs a;
            a.R = sR; a.sh = ssh0; a.sl = ssl; a.experts = sex; a.inject = sinj; a.out = out_f; a.n_embd = n; a.hc = hc; a.tokens = T;
            const Outcome o = t.shared_write(dev, dev.queue(), a);
            const uint64_t d2 = dispatch_count(dev);
            CHECK_MSG(o.ok, "shared_write n %d tokens %d: %s", n, T, o.why.c_str());
            if (o.ok) {
                const std::vector<float> gu = download_floats(dev, out_u), gf = download_floats(dev, out_f);
                size_t differ = 0;
                for (size_t i = 0; i < gu.size(); ++i) differ += std::memcmp(&gu[i], &gf[i], 4) != 0;
                std::printf("shared_write n %d tokens %d: %zu of %zu values differ from the four ops' bits; %llu dispatches against %llu\n", n, T, differ, gu.size(), (unsigned long long) (d2 - d1),
                            (unsigned long long) (d1 - d0));
                CHECK(differ == 0);
                CHECK(d2 - d1 == 1 && d1 - d0 == 4);
                // in place gives the same bits
                Span sR2 = upload_floats(dev, R);
                basalt::backend::SharedWriteArgs b = a;
                b.R = sR2; b.out = sR2;
                CHECK(t.shared_write(dev, dev.queue(), b).ok);
                const std::vector<float> gi = download_floats(dev, sR2);
                CHECK(std::memcmp(gi.data(), gf.data(), gf.size() * 4) == 0);
                dev.free(sR2.buf);
            }
            // a wrong span is refused with its name
            basalt::backend::SharedWriteArgs bad = a;
            bad.experts.count = 3;
            const Outcome bo = t.shared_write(dev, dev.queue(), bad);
            CHECK(!bo.ok && has(bo.why, "experts"));
            for (Span* x : {&sR, &ssh, &ssl, &sex, &sinj, &zero, &shg, &out_u, &out_f, &ssh0}) dev.free(x->buf);
        }
    return 0;
}

int mode_hc_write(Device& dev) {
    if (!op_present(dev, dev.ops().hc_write != nullptr, "hc_write")) return 1;
    for (const int n : {512, 2048}) {
        const int hc = 4;
        const std::vector<float> R = random_floats((size_t) hc * n, -2, 2, 7), blk = random_floats(n, -2, 2, 8), inj = random_floats(hc, -6, 6, 9);
        Span sR = upload_floats(dev, R), sb = upload_floats(dev, blk), si = upload_floats(dev, inj), out = zeros(dev, (size_t) hc * n);
        basalt::backend::HcWriteArgs a;
        a.R = sR; a.block_out = sb; a.inject = si; a.out = out; a.n_embd = n; a.hc = hc;
        CHECK_MSG(dev.ops().hc_write(dev, dev.queue(), a).ok, "hc_write");
        const std::vector<float> got = download_floats(dev, out);
        std::vector<double> ref((size_t) hc * n), no_two(ref), no_div(ref);
        for (int c = 0; c < hc; ++c)
            for (int d = 0; d < n; ++d) {
                const size_t i = (size_t) c * n + d;
                ref[i] = R[i] + (double) blk[d] * 2 * sigmoid(inj[c] / hc);
                no_two[i] = R[i] + (double) blk[d] * sigmoid(inj[c] / hc);
                no_div[i] = R[i] + (double) blk[d] * 2 * sigmoid(inj[c]);
            }
        const double e = rel_err(got, ref);
        std::printf("hc_write n %d: worst rel %.3g (tolerance %.3g)\n", n, e, kHcWriteTol);
        CHECK_MSG(e <= kHcWriteTol, "hc_write %.3g > %.3g", e, kHcWriteTol);
        CHECK(rel_err(got, no_two) > kFalsifierFactor * kHcWriteTol);   // the 2 that centres the gate on 1
        CHECK(rel_err(got, no_div) > kFalsifierFactor * kHcWriteTol);   // the division by hc inside the sigmoid
        // a zero injection is a plain residual add: 2 * sigmoid(0) is exactly 1
        Span zi = upload_floats(dev, std::vector<float>(hc, 0.0f)), out0 = zeros(dev, (size_t) hc * n);
        a.inject = zi; a.out = out0;
        CHECK(dev.ops().hc_write(dev, dev.queue(), a).ok);
        const std::vector<float> g0 = download_floats(dev, out0);
        bool plain = true;
        for (int c = 0; c < hc; ++c)
            for (int d = 0; d < n; ++d) plain = plain && g0[(size_t) c * n + d] == R[(size_t) c * n + d] + blk[d];
        CHECK_MSG(plain, "hc_write with a zero injection is not R + block_out bit for bit");
        // in place gives the same bits
        a.inject = si; a.out = sR;
        CHECK(dev.ops().hc_write(dev, dev.queue(), a).ok);
        const std::vector<float> inplace = download_floats(dev, sR);
        CHECK(std::memcmp(inplace.data(), got.data(), got.size() * 4) == 0);
        const Outcome bad = dev.ops().hc_write(dev, dev.queue(), [&] { auto b = a; b.block_out.count = 3; return b; }());
        CHECK(!bad.ok && has(bad.why, "block_out") && has(bad.why, "3"));
        {   // `tokens` rows in one call: the single-token write's bits on each
            constexpr int T = 3;
            const std::vector<float> R3 = random_floats((size_t) hc * n * T, -2, 2, 21), b3 = random_floats((size_t) n * T, -2, 2, 22), i3 = random_floats((size_t) hc * T, -6, 6, 23);
            Span sR3 = upload_floats(dev, R3), sb3 = upload_floats(dev, b3), si3 = upload_floats(dev, i3), o3 = zeros(dev, (size_t) hc * n * T);
            basalt::backend::HcWriteArgs w3 = a;
            w3.R = sR3; w3.block_out = sb3; w3.inject = si3; w3.out = o3; w3.tokens = T;
            CHECK(dev.ops().hc_write(dev, dev.queue(), w3).ok);
            const std::vector<float> g3 = download_floats(dev, o3);
            int differ = 0;
            for (int t = 0; t < T; ++t) {
                basalt::backend::HcWriteArgs one = a;
                Span r1 = upload_floats(dev, std::vector<float>(R3.begin() + (long) t * hc * n, R3.begin() + (long) (t + 1) * hc * n)), b1 = upload_floats(dev, std::vector<float>(b3.begin() + (long) t * n, b3.begin() + (long) (t + 1) * n));
                Span i1 = upload_floats(dev, std::vector<float>(i3.begin() + (long) t * hc, i3.begin() + (long) (t + 1) * hc)), o1 = zeros(dev, (size_t) hc * n);
                one.R = r1; one.block_out = b1; one.inject = i1; one.out = o1;
                CHECK(dev.ops().hc_write(dev, dev.queue(), one).ok);
                const std::vector<float> g1 = download_floats(dev, o1);
                differ += std::memcmp(g1.data(), g3.data() + (size_t) t * hc * n, (size_t) hc * n * 4) != 0;
                for (Span* x : {&r1, &b1, &i1, &o1}) dev.free(x->buf);
            }
            std::printf("hc_write over %d tokens in one call (n %d): %d of %d rows differ from the single-token write's bits\n", T, n, differ, T);
            CHECK(differ == 0);
            for (Span* x : {&sR3, &sb3, &si3, &o3}) dev.free(x->buf);
        }
        for (Span* t : {&sR, &sb, &si, &out, &zi, &out0}) dev.free(t->buf);
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------------------------------------- PLE

constexpr int kHist = basalt::backend::kPleHistoryRows;

struct PleCase {
    int n, hc, D;
    std::vector<float> emb, hidden, hist, gk, gq, gc;
    std::vector<uint16_t> key_w, value_w, conv_h;    // bf16, bf16, f16 bits
    std::vector<float> conv_f;                      // the f16 values
};

PleCase make_ple_case(int n, int hc, uint32_t seed) {
    PleCase c;
    c.n = n; c.hc = hc; c.D = n * hc;
    c.emb = random_floats(n, -1, 1, seed);
    c.hidden = random_floats((size_t) c.D, -2, 2, seed + 1);
    c.hist = random_floats((size_t) c.D * kHist, -3, 3, seed + 2);
    c.gk = random_floats((size_t) c.D, 0.5f, 1.5f, seed + 3);
    c.gq = random_floats((size_t) c.D, 0.5f, 1.5f, seed + 4);
    c.gc = random_floats((size_t) c.D, 0.5f, 1.5f, seed + 5);
    const float w = 1.0f / std::sqrt((float) n);
    for (float f : random_floats((size_t) c.D * n, -w, w, seed + 6)) c.key_w.push_back(bf16_bits(f));
    for (float f : random_floats((size_t) n * n, -w, w, seed + 7)) c.value_w.push_back(bf16_bits(f));
    c.conv_f = random_floats((size_t) c.D * 4, -0.6f, 0.6f, seed + 8);
    for (float& f : c.conv_f) { c.conv_h.push_back(to_half(f)); f = from_half(c.conv_h.back()); }
    return c;
}

enum class PleVariant { True, ConvReadsGated, PlainSigmoid, HistoryTransposed };
struct PleRef { std::vector<double> key, value, gate, gated, normalized, conv, result; };

PleRef ple_reference(const PleCase& c, PleVariant v) {
    const int n = c.n, hc = c.hc, D = c.D;
    PleRef r;
    r.key.assign(D, 0.0);
    for (int o = 0; o < D; ++o) {
        double s = 0;
        for (int i = 0; i < n; ++i) s += (double) bf16_value(c.key_w[(size_t) o * n + i]) * c.emb[i];
        r.key[o] = s;
    }
    r.value.assign(n, 0.0);
    for (int o = 0; o < n; ++o) {
        double s = 0;
        for (int i = 0; i < n; ++i) s += (double) bf16_value(c.value_w[(size_t) o * n + i]) * c.emb[i];
        r.value[o] = s;
    }
    const auto grouped = [&](const std::vector<double>& x, const std::vector<float>& gamma) { return reftest::grouped_rms(x, gamma, hc, n); };
    const std::vector<double> nk = grouped(r.key, c.gk);
    std::vector<double> hid(c.hidden.begin(), c.hidden.end());
    const std::vector<double> nq = grouped(hid, c.gq);
    r.gate.assign(hc, 0.0);
    for (int g = 0; g < hc; ++g) {
        const double s = reftest::scaled_dot(nk, nq, g, n);
        r.gate[g] = v == PleVariant::PlainSigmoid ? sigmoid(s) : sigmoid(reftest::signed_sqrt(s));
    }
    r.gated.resize((size_t) D);
    for (int g = 0; g < hc; ++g)
        for (int d = 0; d < n; ++d) r.gated[(size_t) g * n + d] = r.value[d] * r.gate[g];
    r.normalized = grouped(r.gated, c.gc);
    r.conv.resize((size_t) D);
    r.result.resize((size_t) D);
    for (int ch = 0; ch < D; ++ch) {
        double sum = 0;
        for (int k = 0; k < 4; ++k) {
            double x;
            if (k == 3) x = v == PleVariant::ConvReadsGated ? r.gated[ch] : r.normalized[ch];
            else x = v == PleVariant::HistoryTransposed ? c.hist[(size_t) (3 * k) * D + ch] : c.hist[(size_t) ch * kHist + 3 * k];
            sum += x * c.conv_f[(size_t) ch * 4 + k];
        }
        r.conv[ch] = silu(sum);
        r.result[ch] = c.hidden[ch] + (r.gated[ch] + r.conv[ch]);
    }
    return r;
}

struct PleDev {
    Span emb, hidden, hist, key_w, value_w, gk, gq, gc, conv_w, scratch, result;
    basalt::backend::PleBlockArgs args;
};
PleDev upload_ple(Device& dev, const PleCase& c, const std::vector<float>* emb_override = nullptr) {
    PleDev p;
    p.emb = upload_floats(dev, emb_override ? *emb_override : c.emb);
    p.hidden = upload_floats(dev, c.hidden);
    p.hist = upload_floats(dev, c.hist);
    p.key_w = bf16_span(dev, c.key_w);
    p.value_w = bf16_span(dev, c.value_w);
    p.gk = upload_floats(dev, c.gk); p.gq = upload_floats(dev, c.gq); p.gc = upload_floats(dev, c.gc);
    std::vector<uint8_t> raw(c.conv_h.size() * 2);
    std::memcpy(raw.data(), c.conv_h.data(), raw.size());
    p.conv_w = upload_bytes(dev, raw, Dtype::F16, c.conv_h.size());
    p.scratch = zeros(dev, basalt::backend::ple_scratch_floats(c.n, c.hc));
    p.result = zeros(dev, (size_t) c.D);
    basalt::backend::PleBlockArgs& a = p.args;
    // the op's arguments hold the device's own buffers: the table says which span goes where
    const std::pair<Span*, Span> buffers[] = {{&a.emb, p.emb}, {&a.hidden, p.hidden}, {&a.hist, p.hist}, {&a.key_w, p.key_w}, {&a.value_w, p.value_w},
                                              {&a.norm_key, p.gk}, {&a.norm_query, p.gq}, {&a.norm_conv, p.gc}, {&a.conv_w, p.conv_w}, {&a.scratch, p.scratch},
                                              {&a.result, p.result}};
    for (const auto& [to, from] : buffers) *to = from;
    a.n_embd = c.n;
    a.hc = c.hc;
    return p;
}
void free_ple(Device& dev, PleDev& p) {
    for (Span* t : {&p.emb, &p.hidden, &p.hist, &p.key_w, &p.value_w, &p.gk, &p.gq, &p.gc, &p.conv_w, &p.scratch, &p.result}) dev.free(t->buf);
}
int mode_ple_block(Device& dev) {
    if (!op_present(dev, dev.ops().ple_block != nullptr, "ple_block")) return 1;
    using namespace basalt::backend;
    for (const int n : {512, 2048}) {
        const int hc = 4;
        const PleCase c = make_ple_case(n, hc, 40 + (uint32_t) n);
        PleDev p = upload_ple(dev, c);
        p.args.advance = true;
        const Outcome o = dev.ops().ple_block(dev, dev.queue(), p.args);
        CHECK_MSG(o.ok, "ple_block n %d: %s", n, o.why.c_str());
        if (!o.ok) continue;
        const PleRef ref = ple_reference(c, PleVariant::True);
        const std::vector<float> all = download_floats(dev, p.scratch), res = download_floats(dev, p.result);
        const auto part = [&](uint64_t at, uint64_t count) { return std::vector<float>(all.begin() + (long) at, all.begin() + (long) (at + count)); };
        struct Stage { const char* name; std::vector<float> got; const std::vector<double>* ref; };
        const Stage stages[] = {{"key", part(ple_scratch_key(n, hc), (uint64_t) c.D), &ref.key},
                                {"value", part(ple_scratch_value(n, hc), (uint64_t) n), &ref.value},
                                {"gate", part(ple_scratch_gate(n, hc), (uint64_t) hc), &ref.gate},
                                {"gated", part(ple_scratch_gated(n, hc), (uint64_t) c.D), &ref.gated},
                                {"normalized", part(ple_scratch_normalized(n, hc), (uint64_t) c.D), &ref.normalized},
                                {"conv", part(ple_scratch_conv(n, hc), (uint64_t) c.D), &ref.conv},
                                {"result", res, &ref.result}};
        for (const Stage& s : stages) {
            const double e = rel_err(s.got, *s.ref);
            std::printf("ple_block n %d %-10s worst rel %.3g (tolerance %.3g)\n", n, s.name, e, kPleTol);
            CHECK_MSG(e <= kPleTol, "ple_block n %d: %s %.3g > %.3g", n, s.name, e, kPleTol);
        }
        // falsifiers
        const std::pair<PleVariant, const char*> wrong[] = {{PleVariant::ConvReadsGated, "the convolution reads gated, not normalized"},
                                                            {PleVariant::PlainSigmoid, "a plain sigmoid for the gate"},
                                                            {PleVariant::HistoryTransposed, "the history read channel-fastest"}};
        for (const auto& [v, what] : wrong) {
            const PleRef w = ple_reference(c, v);
            const double e = rel_err(res, w.result);
            CHECK_MSG(e > kFalsifierFactor * kPleTol, "ple_block n %d: %s is only %.3g from the device", n, what, e);
        }
        // the history moved one row on: row r took row r + 1, the last row is `normalized`
        const std::vector<float> hist = download_floats(dev, p.hist);
        bool shifted = true;
        for (int ch = 0; ch < c.D; ++ch)
            for (int r = 0; r + 1 < kHist; ++r) shifted = shifted && hist[(size_t) ch * kHist + r] == c.hist[(size_t) ch * kHist + r + 1];
        CHECK_MSG(shifted, "the history rows did not move one on");
        std::vector<float> last(c.D);
        for (int ch = 0; ch < c.D; ++ch) last[ch] = hist[(size_t) ch * kHist + kHist - 1];
        CHECK(rel_err(last, ref.normalized) <= kPleTol);
        // without `advance` the history stays; with the result written over hidden the bits are the same
        PleDev q = upload_ple(dev, c);
        q.args.advance = false;
        q.args.result = q.hidden;
        CHECK(dev.ops().ple_block(dev, dev.queue(), q.args).ok);
        const std::vector<float> h2 = download_floats(dev, q.hist), r2 = download_floats(dev, q.hidden);
        CHECK(std::memcmp(h2.data(), c.hist.data(), h2.size() * 4) == 0);
        CHECK(std::memcmp(r2.data(), res.data(), res.size() * 4) == 0);
        // refusals
        PleBlockArgs bad = p.args;
        bad.hist.count = 8;
        const Outcome r1 = dev.ops().ple_block(dev, dev.queue(), bad);
        CHECK(!r1.ok && has(r1.why, "hist") && has(r1.why, "8"));
        free_ple(dev, p);
        free_ple(dev, q);
    }
    return 0;
}

// the whole path of one token: the hash, the rows from the pack's table (both I/O paths), the device decode of the rows, and the block
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

// a window of rows in one call against the same rows one call each: the results, every part of the scratch and the history after them, bit for bit
int mode_ple_rows(Device& dev) {
    using namespace basalt::backend;
    if (!op_present(dev, dev.ops().ple_block != nullptr && dev.ops().matvec_tokens != nullptr, "ple_block and matvec_tokens")) return 1;
    const int n = 128, hc = 4;
    const PleCase c = make_ple_case(n, hc, 91);
    const uint64_t D = (uint64_t) c.D, N = (uint64_t) n;
    const auto at = [](const Span& s, uint64_t first, uint64_t count) { Span r = s; r.offset += first; r.count = count; return r; };
    for (const int T : {2, 10, 64}) {   // the history holds 9 rows: fewer, one more, and many
        PleDev one = upload_ple(dev, c), all = upload_ple(dev, c);
        const std::vector<float> emb = random_floats((size_t) T * n, -1, 1, 500 + (uint32_t) T), hidden = random_floats((size_t) T * c.D, -2, 2, 600 + (uint32_t) T);
        Span e = upload_floats(dev, emb), h1 = upload_floats(dev, hidden), hT = upload_floats(dev, hidden), scratch = zeros(dev, (size_t) T * ple_scratch_floats(n, hc));
        const struct { const char* name; uint64_t at, count; } parts[] = {{"key", ple_scratch_key(n, hc), D}, {"value", ple_scratch_value(n, hc), N}, {"gate", ple_scratch_gate(n, hc), (uint64_t) hc},
            {"gated", ple_scratch_gated(n, hc), D}, {"normalized", ple_scratch_normalized(n, hc), D}, {"conv", ple_scratch_conv(n, hc), D}};
        std::vector<std::vector<float>> want(sizeof parts / sizeof parts[0]);
        for (int t = 0; t < T; ++t) {
            PleBlockArgs a = one.args;
            a.emb = at(e, (uint64_t) t * N, N); a.hidden = at(h1, (uint64_t) t * D, D); a.result = a.hidden; a.advance = true;
            CHECK(dev.ops().ple_block(dev, dev.queue(), a).ok);
            for (size_t p = 0; p < want.size(); ++p) {
                const std::vector<float> v = download_floats(dev, at(one.scratch, parts[p].at, parts[p].count));
                want[p].insert(want[p].end(), v.begin(), v.end());
            }
        }
        PleBlockArgs a = all.args;
        a.emb = e; a.hidden = hT; a.result = hT; a.scratch = scratch; a.advance = true; a.tokens = T;
        const Outcome o = dev.ops().ple_block(dev, dev.queue(), a);
        CHECK_MSG(o.ok, "%d rows: %s", T, o.why.c_str());
        for (size_t p = 0; p < want.size(); ++p)
            CHECK_MSG(same_bits(download_floats(dev, at(scratch, (uint64_t) T * parts[p].at, (uint64_t) T * parts[p].count)), want[p]), "%d rows: %s differs from the rows one by one", T, parts[p].name);
        CHECK_MSG(same_bits(download_floats(dev, hT), download_floats(dev, h1)), "%d rows: the result differs from the rows one by one", T);
        CHECK_MSG(same_bits(download_floats(dev, all.hist), download_floats(dev, one.hist)) && !same_bits(download_floats(dev, all.hist), c.hist), "%d rows: the history after them differs", T);
        a.advance = false;
        CHECK_MSG(!dev.ops().ple_block(dev, dev.queue(), a).ok, "%d rows that leave no history to each other were taken", T);
        for (Span* s : {&e, &h1, &hT, &scratch}) dev.free(s->buf);
        free_ple(dev, one);
        free_ple(dev, all);
    }
    return 0;
}

int mode_ple_chain(Device& dev, const fs::path& dir) {
    if (!op_present(dev, dev.ops().ple_block != nullptr && dev.ops().iq4nl_dequant_rows != nullptr, "ple_block and iq4nl_dequant_rows")) return 1;
    using namespace synth;
    Pack pack;
    std::string err;
    if (!open_spec(dir, Spec{}, kTiny, pack, err)) { std::printf("FAIL: %s\n", err.c_str()); ++g_fail; return 1; }
    const int n = 512, hc = 4;   // 16 rows of 32 values = the tiny model's hidden size
    const PleCase c = make_ple_case(n, hc, 77);
    const int32_t tok = 21, prev[2] = {-1, 9};
    for (basalt::offload::PleIo mode : {basalt::offload::PleIo::Ram, basalt::offload::PleIo::Direct}) {
        PleRows rows;
        PleRowsOptions opt;
        opt.mode = mode;
        if (!rows.open(pack, opt, err)) { std::printf("direct reads unavailable here (%s): memory path only\n", err.c_str()); continue; }
        uint32_t ids[16];
        basalt::offload::ple_rows(&tok, prev, 1, pack.ple_consts, ids);
        std::vector<uint8_t> raw((size_t) 16 * rows.row_bytes());
        CHECK(rows.read(ids, 16, raw.data(), err));
        // the device decodes the sixteen rows (the table of this token, ids 0..15) ...
        Span table = upload_bytes(dev, raw);
        Span idx = upload_ints(dev, [] { std::vector<int32_t> v(16); for (int i = 0; i < 16; ++i) v[i] = i; return v; }());
        Span emb = zeros(dev, (size_t) n);
        const Outcome od = dev.ops().iq4nl_dequant_rows(dev, dev.queue(), table, idx, emb, 16, rows.dim());
        CHECK_MSG(od.ok, "iq4nl_dequant_rows: %s", od.why.c_str());
        const std::vector<float> dev_emb = download_floats(dev, emb);
        // ... and the host decode of the same rows gives the same values
        std::vector<float> host_emb((size_t) n);
        CHECK(rows.embed(&tok, prev, 1, pack.ple_consts, host_emb.data(), err));
        CHECK_MSG(std::memcmp(dev_emb.data(), host_emb.data(), (size_t) n * 4) == 0, "the device's rows differ from the host decode");
        // the block over the device's embedding equals the block over the host's
        PleDev a = upload_ple(dev, c, &dev_emb), b = upload_ple(dev, c, &host_emb);
        a.args.emb = emb;
        CHECK(dev.ops().ple_block(dev, dev.queue(), a.args).ok);
        CHECK(dev.ops().ple_block(dev, dev.queue(), b.args).ok);
        const std::vector<float> ra = download_floats(dev, a.result), rb = download_floats(dev, b.result);
        CHECK(std::memcmp(ra.data(), rb.data(), ra.size() * 4) == 0);
        PleCase with_host = c;
        with_host.emb = host_emb;
        CHECK(rel_err(rb, ple_reference(with_host, PleVariant::True).result) <= kPleTol);
        std::printf("ple chain via %s: rows -> device decode -> block agree\n", rows.mode() == basalt::offload::PleIo::Ram ? "memory" : "direct reads");
        for (Span* t : {&table, &idx, &emb}) dev.free(t->buf);
        free_ple(dev, a);
        free_ple(dev, b);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    open_or_skip(e);
    Device& dev = *e.dev;
    synth::TempDir d;
    if (mode == "hc_read") mode_hc_read(dev, d.path);
    else if (mode == "hc_write") mode_hc_write(dev);
    else if (mode == "shared_write") mode_shared_write(dev);
    else if (mode == "ple_block") mode_ple_block(dev);
    else if (mode == "ple_rows") mode_ple_rows(dev);
    else if (mode == "ple_chain") mode_ple_chain(dev, d.path);
    else { std::printf("usage: hc_ple_vulkan_test hc_read | hc_write | shared_write | ple_block | ple_rows | ple_chain\n"); return 2; }
    return finish(("hc_ple_vulkan_test " + mode).c_str());
}
