// src/backend/vulkan/vk_ops_hc.cpp - the hyper-connection read and write and the per-layer n-gram block. Each is a short chain: the
// projections and norms are the device's own ops (rms_norm_rows, matvec_fp8_rows, matvec_bf16, scale, silu), and the arithmetic that
// is new is in shaders/hc_mix.comp, hc_write.comp, ple_gate.comp and ple_conv.comp. The chain is built on the table's ops, so a window or
// a format those ops take is taken here too.
#include "vk_ops_common.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace basalt::backend::vulkan_detail {

namespace {

constexpr float kE4M3Max = 448.0f;   // the largest finite value of the E4M3 format

using namespace ops_detail;

struct HcMixPush { uint32_t n, hc, xn_offset, gate_offset, mixed_offset, tokens; };
struct HcWritePush { uint32_t n, hc, r_offset, block_offset, inject_offset, out_offset, tokens; };
struct NormPush { uint32_t n, rows, x_offset, w_offset, o_offset; float eps; uint32_t w_period; };   // rms_norm_rows.comp
struct PleGatePush {
    uint32_t n, hc, key_offset, value_offset, gate_offset, gated_offset, normalized_offset, hidden_offset, nk_offset, nq_offset, nc_offset;
    float eps, inv_sqrt_n;
};
struct PleConvPush { uint32_t d, gated_offset, normalized_offset, conv_offset, hist_offset, w_offset, hidden_offset, result_offset, advance, rows; };   // rows: the ROWS form alone

constexpr int kMaxStreams = 16;
constexpr float kNormEps = 1e-6f;   // the n-gram block's norms (the read's is the caller's)

Span part(const Span& s, uint64_t at, uint64_t count) {
    Span t = s;
    t.offset += at;
    t.count = count;
    return t;
}

Outcome need_ops(Device& d, const char* op, bool ok) {
    if (!ok) return {false, std::string(op) + ": the device lacks an op the chain is built on (" + d.desc().name + ")"};
    return {};
}

// the value rounded to the nearest E4M3 (ties to even, saturating at 448), as a float
float e4m3_round(float v) {
    if (!(v == v)) return v;
    const float m = std::fabs(v);
    if (m >= kE4M3Max) return v < 0 ? -kE4M3Max : kE4M3Max;
    if (m == 0.0f) return v;
    int e = 0;
    std::frexp(m, &e);          // m = f * 2^e, f in [0.5, 1)
    e -= 1;                     // m in [2^e, 2^(e+1))
    if (e < -6) e = -6;         // the subnormal step is 2^-9 whatever the exponent
    const float step = std::ldexp(1.0f, e - 3);
    float r = std::nearbyint(m / step) * step;
    if (r > kE4M3Max) r = kE4M3Max;
    return v < 0 ? -r : r;
}

// rows of `count` values in groups of `group` (one scale max / 448 each) rounded through E4M3 and back
void e4m3_groups(std::vector<float>& x, size_t group) {
    for (size_t at = 0; at < x.size(); at += group) {
        const size_t n = std::min(group, x.size() - at);
        float mx = 0;
        for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(x[at + i]));
        const float scale = mx > 0 ? mx / kE4M3Max : 0.0f, inv = scale > 0 ? 1.0f / scale : 0.0f;
        for (size_t i = 0; i < n; ++i) x[at + i] = e4m3_round(x[at + i] * inv) * scale;
    }
}

// a copy of `src` rounded as above, in a new buffer (the caller frees it)
Outcome rounded_copy(Device& d, Queue& q, const Span& src, uint64_t count, size_t group, Span& out) {
    std::vector<float> v((size_t) count);
    Outcome o = d.sync();
    if (o.ok) o = d.download(src.buf, src.offset * 4, v.data(), count * 4, q);
    if (!o.ok) return o;
    e4m3_groups(v, group);
    Buffer b;
    o = d.alloc(count * 4, false, b);
    if (!o.ok) return o;
    o = d.upload(b, 0, v.data(), count * 4, q);
    if (o.ok) out = Span{b, 0, count, Dtype::F32};
    else d.free(b);   // the caller frees only what it was given
    return o;
}

// hc_read's norms: one rms_norm_rows a stream for a single token without fusion; otherwise ONE dispatch over the rows of [token][stream]: row r takes the gamma of stream r % hc, the same arithmetic
// a row at a time (the form the batched read always had)
Outcome hc_read_norms(Device& d, Queue& q, const HcReadArgs& a, const Span& xn) {
    VulkanDevice& dev = vk(d);
    const uint64_t n = (uint64_t) a.n_embd, hc = (uint64_t) a.hc, T = (uint64_t) a.tokens, D = hc * n;
    const OpTable& t = dev.ops();
    Outcome o;
    if (T == 1 && !a.fuse) {
        for (uint64_t c = 0; c < hc && o.ok; ++c) o = t.rms_norm_rows(d, q, part(a.R, c * n, n), part(a.w_norm, c * n, n), 1, a.n_embd, a.eps, part(xn, c * n, n));
        return o;
    }
    Binding nb[3];
    o = check_span(dev, "hc_read", "R", a.R, D * T, nb[0]);
    if (o.ok) o = check_span(dev, "hc_read", "w_norm", a.w_norm, D, nb[1]);
    if (o.ok) o = check_span(dev, "hc_read", "xn", xn, D * T, nb[2]);
    if (!o.ok) return o;
    const NormPush np{(uint32_t) n, (uint32_t) (hc * T), (uint32_t) a.R.offset, (uint32_t) a.w_norm.offset, (uint32_t) xn.offset, a.eps, (uint32_t) hc};
    uint32_t gx = 0, gy = 0;
    row_groups(hc * T, gx, gy);
    return dev.dispatch(vq(q), ShaderId::RmsNormRows, nb, 3, &np, sizeof np, gx, gy);
}

// hc_read's scale(1/hc) and silu over the rank vector: with fusion one dispatch (the same two operations on each element, in the same order), else the two ops
Outcome hc_read_scale_silu(Device& d, Queue& q, const HcReadArgs& a, const Span& lo) {
    VulkanDevice& dev = vk(d);
    const OpTable& t = dev.ops();
    if (!a.fuse) {
        Outcome o = t.scale(d, q, lo, 1.0f / (float) a.hc);   // the division by hc is inside the silu
        return o.ok ? t.silu(d, q, lo) : o;
    }
    Binding fb;
    Outcome o = check_span(dev, "hc_read", "rank vector", lo, (uint64_t) a.hc_lr * (uint64_t) a.tokens, fb);
    if (!o.ok) return o;
    struct ScaleSiluPush { uint32_t count, offset; float factor; };
    const uint64_t count = (uint64_t) a.hc_lr * (uint64_t) a.tokens;
    const ScaleSiluPush sp{(uint32_t) count, (uint32_t) lo.offset, 1.0f / (float) a.hc};   // the division by hc is inside the silu
    return dev.dispatch(vq(q), ShaderId::ScaleSilu, &fb, 1, &sp, sizeof sp, groups_for(count), 1);
}

// hc_read's geometry and the spans it reads and writes, before any op of the table is asked for
Outcome check_hc_read(VulkanDevice& dev, const HcReadArgs& a) {
    if (a.n_embd <= 0 || a.hc <= 0 || a.hc > kMaxStreams || a.hc_lr <= 0) return {false, "hc_read: n_embd, hc (1 to 16) and hc_lr must be positive"};
    const uint64_t n = (uint64_t) a.n_embd, hc = (uint64_t) a.hc, lr = (uint64_t) a.hc_lr, D = hc * n;
    if (a.tokens < 1) return {false, "hc_read: tokens must be at least 1"};
    if (a.tokens > 1 && a.act_e4m3) return {false, "hc_read: act_e4m3 is the single-token diagnostic"};
    const uint64_t T = (uint64_t) a.tokens;
    if (D % 4 != 0 || lr % 4 != 0) return {false, "hc_read: hc * n_embd (" + std::to_string(D) + ") and hc_lr (" + std::to_string(lr) + ") must be multiples of 4"};
    Binding b[2];
    Outcome o = check_span(dev, "hc_read", "R", a.R, D * T, b[0]);
    if (o.ok) o = check_span(dev, "hc_read", "w_norm", a.w_norm, D, b[0]);
    if (o.ok) o = check_span(dev, "hc_read", "scratch", a.scratch, hc_read_scratch_floats(a.n_embd, a.hc, a.hc_lr, a.tokens), b[0]);
    if (o.ok) o = check_span(dev, "hc_read", "mixed", a.mixed, n * T, b[1]);
    if (o.ok && a.w_inject.count != 0) o = check_span(dev, "hc_read", "inject", a.inject, hc * T, b[1]);
    return o;
}

// hc_read's two products and the injection (`o` is the outcome so far): down (norms to rank vector), scale and silu, up (rank vector to gate), then w_inject against the norms. With act_e4m3 the
// products read E4M3-rounded copies (the diagnostic, single token), which are freed once the products have run.
Outcome hc_read_products(Device& d, Queue& q, const HcReadArgs& a, const Span& xn, const Span& lo, const Span& gate, Outcome o) {
    const OpTable& t = vk(d).ops();
    const uint64_t D = (uint64_t) a.hc * (uint64_t) a.n_embd, lr = (uint64_t) a.hc_lr, T = (uint64_t) a.tokens;
    const bool inject = a.w_inject.count != 0;
    Span xr = xn, lr_in = lo;
    Span temp_x, temp_l;
    if (o.ok && a.act_e4m3) {
        o = rounded_copy(d, q, xn, D, 512, xr);
        if (o.ok) temp_x = xr;   // only a copy that was made is let go below: a copy that failed leaves xr as it was (the caller's own span)
    }
    if (o.ok) o = T == 1 ? t.matvec_fp8_rows(d, q, a.down_codes, a.down_scales, xr, lo, a.hc_lr, (int) D) : t.matvec_tokens(d, q, MatvecTokensArgs{.kind = MatvecKind::Fp8, .w = a.down_codes, .scales = a.down_scales, .x = xr, .y = lo, .rows = a.hc_lr, .K = (int) D, .tokens = a.tokens});
    if (o.ok) o = hc_read_scale_silu(d, q, a, lo);
    if (o.ok && a.act_e4m3) {
        o = rounded_copy(d, q, lo, lr, (size_t) lr, lr_in);
        if (o.ok) temp_l = lr_in;
    }
    if (o.ok) o = T == 1 ? t.matvec_fp8_rows(d, q, a.up_codes, a.up_scales, lr_in, gate, (int) D, a.hc_lr) : t.matvec_tokens(d, q, MatvecTokensArgs{.kind = MatvecKind::Fp8, .w = a.up_codes, .scales = a.up_scales, .x = lr_in, .y = gate, .rows = (int) D, .K = a.hc_lr, .tokens = a.tokens});
    if (a.act_e4m3) {   // the products read their inputs by now: wait, then let the copies go
        (void) d.sync();
        for (Span* s : {&temp_x, &temp_l}) if (s->buf.bytes != 0) d.free(s->buf);
    }
    if (o.ok && inject) o = T == 1 ? t.matvec_bf16(d, q, a.w_inject, xn, a.inject, a.hc, (int) D) : t.matvec_tokens(d, q, MatvecTokensArgs{.kind = MatvecKind::Bf16, .w = a.w_inject, .scales = Span{}, .x = xn, .y = a.inject, .rows = a.hc, .K = (int) D, .tokens = a.tokens});
    return o;
}

Outcome op_hc_read(Device& d, Queue& q, const HcReadArgs& a) {
    VulkanDevice& dev = vk(d);
    Outcome o = check_hc_read(dev, a);
    if (!o.ok) return o;
    const uint64_t n = (uint64_t) a.n_embd, hc = (uint64_t) a.hc, lr = (uint64_t) a.hc_lr, D = hc * n, T = (uint64_t) a.tokens;
    const bool inject = a.w_inject.count != 0;
    const OpTable& t = dev.ops();
    o = need_ops(d, "hc_read", t.rms_norm_rows && t.matvec_fp8_rows && t.scale && t.silu && (!inject || t.matvec_bf16) && (a.tokens == 1 || t.matvec_tokens));
    if (!o.ok) return o;
    Binding sb;
    o = check_span(dev, "hc_read", "scratch", a.scratch, hc_read_scratch_floats(a.n_embd, a.hc, a.hc_lr, a.tokens), sb);
    if (!o.ok) return o;
    const Span xn = part(a.scratch, 0, D * T), lo = part(a.scratch, D * T, lr * T), gate = part(a.scratch, (D + lr) * T, D * T);
    o = hc_read_norms(d, q, a, xn);
    o = hc_read_products(d, q, a, xn, lo, gate, o);   // after a failed norm the steps are skipped and only the diagnostic's clean-up runs, as before
    if (!o.ok) return {false, "hc_read: " + o.why};
    Binding mb;
    o = check_span(dev, "hc_read", "mixed", a.mixed, n * T, mb);
    if (!o.ok) return o;
    const Binding bind[2] = {sb, mb};
    const HcMixPush pc{(uint32_t) n, (uint32_t) hc, (uint32_t) (a.scratch.offset), (uint32_t) (a.scratch.offset + (D + lr) * T), (uint32_t) a.mixed.offset, (uint32_t) T};
    return dev.dispatch(vq(q), ShaderId::HcMix, bind, 2, &pc, sizeof pc, groups_for(n * T), 1);
}

Outcome op_hc_write(Device& d, Queue& q, const HcWriteArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.n_embd <= 0 || a.hc <= 0 || a.hc > kMaxStreams) return {false, "hc_write: n_embd and hc (1 to 16) must be positive"};
    if (a.tokens < 1) return {false, "hc_write: tokens must be at least 1"};
    const uint64_t n = (uint64_t) a.n_embd, hc = (uint64_t) a.hc, T = (uint64_t) a.tokens;
    Binding b[4];
    const Outcome o = check_spans(dev, "hc_write", {{"R", a.R, hc * n * T}, {"block_out", a.block_out, n * T}, {"inject", a.inject, hc * T}, {"out", a.out, hc * n * T}}, b);
    if (!o.ok) return o;
    const HcWritePush pc{(uint32_t) n, (uint32_t) hc, (uint32_t) a.R.offset, (uint32_t) a.block_out.offset, (uint32_t) a.inject.offset, (uint32_t) a.out.offset, (uint32_t) T};
    return dev.dispatch(vq(q), ShaderId::HcWrite, b, 4, &pc, sizeof pc, groups_for(hc * n * T), 1);
}

Outcome op_shared_write(Device& d, Queue& q, const SharedWriteArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.n_embd <= 0 || a.hc <= 0 || a.hc > kMaxStreams || a.tokens < 1) return {false, "shared_write: n_embd, hc (1 to 16) and tokens must be positive"};
    const uint64_t n = (uint64_t) a.n_embd, hc = (uint64_t) a.hc, T = (uint64_t) a.tokens;
    Binding b[6];
    const Outcome o = check_spans(dev, "shared_write", {{"R", a.R, hc * n * T}, {"sh", a.sh, n * T}, {"sl", a.sl, T}, {"experts", a.experts, n * T}, {"inject", a.inject, hc * T}, {"out", a.out, hc * n * T}}, b);
    if (!o.ok) return o;
    struct SharedWritePush { uint32_t n, hc, tokens, r_offset, sh_offset, sl_offset, ex_offset, inject_offset, out_offset; };
    const SharedWritePush pc{(uint32_t) n, (uint32_t) hc, (uint32_t) T, (uint32_t) a.R.offset, (uint32_t) a.sh.offset, (uint32_t) a.sl.offset, (uint32_t) a.experts.offset,
                             (uint32_t) a.inject.offset, (uint32_t) a.out.offset};
    return dev.dispatch(vq(q), ShaderId::SharedWrite, b, 6, &pc, sizeof pc, groups_for(hc * n * T), 1);
}

/// The ple block's bindings: the gate's and the convolution's.
struct PleBindings {
    Binding gb[5], cb[5];
};

/// The checks of the call's shape: the widths and the tokens.
Outcome check_ple_shape(const PleBlockArgs& a) {
    if (a.n_embd <= 0 || a.hc <= 0 || a.hc > kMaxStreams) return {false, "ple_block: n_embd and hc (1 to 16) must be positive"};
    if (a.tokens < 1 || (a.tokens > 1 && !a.advance)) return {false, "ple_block: tokens must be at least 1, and more than one needs advance (each row reads the history the one before left)"};
    return {};
}

/// The checks of the call's spans: the embedding, the history, the norms, the weights, the scratch and the result.
Outcome check_ple_spans(VulkanDevice& dev, const PleBlockArgs& a, PleBindings& b) {
    const uint64_t n = (uint64_t) a.n_embd, hc = (uint64_t) a.hc, D = hc * n, T = (uint64_t) a.tokens;
    Outcome o = check_span(dev, "ple_block", "emb", a.emb, T * n, b.gb[1]);
    if (o.ok) o = check_span(dev, "ple_block", "hidden", a.hidden, T * D, b.gb[1]);
    if (o.ok) o = check_span(dev, "ple_block", "hist", a.hist, D * kPleHistoryRows, b.cb[1]);
    if (o.ok) o = check_span(dev, "ple_block", "norm_key", a.norm_key, D, b.gb[2]);
    if (o.ok) o = check_span(dev, "ple_block", "norm_query", a.norm_query, D, b.gb[3]);
    if (o.ok) o = check_span(dev, "ple_block", "norm_conv", a.norm_conv, D, b.gb[4]);
    if (o.ok) o = check_span(dev, "ple_block", "conv_w", a.conv_w, D * 4, b.cb[2], kF16);
    if (o.ok) o = check_span(dev, "ple_block", "scratch", a.scratch, T * ple_scratch_floats(a.n_embd, a.hc), b.gb[0]);
    if (o.ok) o = check_span(dev, "ple_block", "result", a.result, T * D, b.cb[4]);
    return o;
}

/// The key and the value of the block: the embedding against the two weight matrices.
Outcome ple_products(Device& d, Queue& q, const PleBlockArgs& a) {
    const OpTable& t = vk(d).ops();
    const uint64_t n = (uint64_t) a.n_embd, hc = (uint64_t) a.hc, D = hc * n, T = (uint64_t) a.tokens;
    const bool rows = a.tokens > 1;
    const auto product = [&](const Span& w, uint64_t slot, uint64_t out) {
        const Span y = part(a.scratch, slot * T, T * out);
        return rows ? t.matvec_tokens(d, q, MatvecTokensArgs{.kind = MatvecKind::Bf16, .w = w, .scales = Span{}, .x = a.emb, .y = y, .rows = (int) out, .K = a.n_embd, .tokens = a.tokens})
                    : t.matvec_bf16(d, q, w, a.emb, y, (int) out, a.n_embd);
    };
    Outcome o = product(a.key_w, ple_scratch_key(a.n_embd, a.hc), D);
    if (o.ok) o = product(a.value_w, ple_scratch_value(a.n_embd, a.hc), n);
    if (!o.ok) return {false, "ple_block: " + o.why};
    return {};
}

/// The offset of one part of the block's scratch, in floats from the scratch's base: the part's slot (its place in a token's scratch) times the tokens of the call.
uint32_t ple_scratch_at(const PleBlockArgs& a, uint64_t tokens, uint64_t slot) { return (uint32_t) (a.scratch.offset + slot * tokens); }

/// The gate of the block: the key and the value of the embedding.
Outcome ple_gate(VulkanDevice& dev, Queue& q, const PleBlockArgs& a, PleBindings& b) {
    const uint64_t n = (uint64_t) a.n_embd, hc = (uint64_t) a.hc, T = (uint64_t) a.tokens;
    const bool rows = a.tokens > 1;
    b.cb[0] = b.gb[0];
    b.cb[3] = b.gb[1];
    const PleGatePush gp{(uint32_t) n, (uint32_t) hc, ple_scratch_at(a, T, ple_scratch_key(a.n_embd, a.hc)), ple_scratch_at(a, T, ple_scratch_value(a.n_embd, a.hc)),
                         ple_scratch_at(a, T, ple_scratch_gate(a.n_embd, a.hc)), ple_scratch_at(a, T, ple_scratch_gated(a.n_embd, a.hc)),
                         ple_scratch_at(a, T, ple_scratch_normalized(a.n_embd, a.hc)), (uint32_t) a.hidden.offset, (uint32_t) a.norm_key.offset,
                         (uint32_t) a.norm_query.offset, (uint32_t) a.norm_conv.offset, kNormEps, 1.0f / std::sqrt((float) a.n_embd)};
    return dev.dispatch(vq(q), rows ? ShaderId::PleGateRows : ShaderId::PleGate, b.gb, 5, &gp, sizeof gp, (uint32_t) hc, (uint32_t) T);
}

/// The convolution of the block: the taps of the history and the normalized row.
Outcome ple_conv(VulkanDevice& dev, Queue& q, const PleBlockArgs& a, PleBindings& b) {
    const uint64_t hc = (uint64_t) a.hc, n = (uint64_t) a.n_embd, D = hc * n, T = (uint64_t) a.tokens;
    const bool rows = a.tokens > 1;
    b.cb[0] = b.gb[0];
    const PleConvPush cp{(uint32_t) D, ple_scratch_at(a, T, ple_scratch_gated(a.n_embd, a.hc)), ple_scratch_at(a, T, ple_scratch_normalized(a.n_embd, a.hc)),
                         ple_scratch_at(a, T, ple_scratch_conv(a.n_embd, a.hc)), (uint32_t) a.hist.offset, (uint32_t) a.conv_w.offset, (uint32_t) a.hidden.offset,
                         (uint32_t) a.result.offset, a.advance ? 1u : 0u, (uint32_t) T};
    if (rows) return dev.dispatch(vq(q), ShaderId::PleConvRows, b.cb, 5, &cp, sizeof cp, groups_for(D), 1);
    return dev.dispatch(vq(q), ShaderId::PleConv, b.cb, 5, &cp, sizeof cp - sizeof cp.rows, groups_for(D), 1);
}

Outcome op_ple_block(Device& d, Queue& q, const PleBlockArgs& a) {
    VulkanDevice& dev = vk(d);
    if (Outcome o = check_ple_shape(a); !o.ok) return o;
    PleBindings b;
    if (Outcome o = check_ple_spans(dev, a, b); !o.ok) return o;
    const OpTable& t = dev.ops();
    if (Outcome o = need_ops(d, "ple_block", t.matvec_bf16 != nullptr && t.matvec_tokens != nullptr); !o.ok) return o;
    if (Outcome o = ple_products(d, q, a); !o.ok) return o;
    if (Outcome o = ple_gate(dev, vq(q), a, b); !o.ok) return o;
    return ple_conv(dev, vq(q), a, b);
}

}  // namespace

void fill_hc_ops(OpTable& t) {
    t.hc_read = op_hc_read;
    t.hc_write = op_hc_write;
    t.shared_write = op_shared_write;
    t.ple_block = op_ple_block;
}

}  // namespace basalt::backend::vulkan_detail
