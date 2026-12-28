// tests/offload/forward_vulkan_test.cpp - T6f: a forward pass and the sampler over a synthetic tiny model of Qwen4-35B-A3B's kind (tests/offload/
// tiny_model.hpp), on a Vulkan device (lavapipe in the host build), against a reference in double, greedy over a prompt and ten generated tokens.
// Four layers in the real 3:1 order (three gated delta-net layers and one sparse-attention layer with its indexer and selection), the hyper-connections
// of both halves of every layer and the final mixer, the per-layer n-gram block at layer 1 (the hash and the rows from a synthetic pack's table, through the
// offload reader), the mixture-of-experts half with its experts split between the card and the host (MoeHandoff), the int8 head and the sampler.
// The token path is the engine's: embedding broadcast to the streams; per layer the n-gram block (layer 1), the first half, the second half; the final mixer,
// the output norm, the head, the pick. Teacher forcing: each step feeds both the device's own token, and the reference's argmax must be that token.
#include <cstdlib>
#include <cstring>
#include "basalt/backend/sampler_reference.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/offload/host_experts.hpp"
#include "basalt/offload/moe_handoff.hpp"
#include "basalt/offload/ple_rows.hpp"
#include "mxfp8_blobs.hpp"
#include "ref_experts.hpp"
#include "synthetic_pack.hpp"
#include "tiny_model.hpp"

using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace off = basalt::offload;
using namespace tiny;

namespace {

// |got - ref| over the largest |ref|, a logit vector and a layer's stack: f32 through four layers of norms, BF16 and FP8 rows, a recurrence, a selection
// and the experts, against double. The head rounds its row to int8 in both (the reference takes the device's row).
// (observed on lavapipe: 5e-8 and 5e-7; the bound leaves room for another driver's fused multiply-adds and exponent)
constexpr double kLogitTol = 1e-4;
constexpr double kStackTol = 1e-4;
constexpr double kMixerTol = kStackTol;   // the final mixer reads the stack: its row is held to the same bound
constexpr double kFalsifierFactor = 20;
constexpr int kPrompt = 4, kGenerate = 10, kSteps = kPrompt + kGenerate;
constexpr int kPromptIds[kPrompt] = {17, 201, 33, 5};

Span bf16_span(Device& d, const std::vector<uint16_t>& v) {
    std::vector<uint8_t> raw(v.size() * 2);
    std::memcpy(raw.data(), v.data(), raw.size());
    return upload_bytes(d, raw, Dtype::BF16, v.size());
}
Span zeros(Device& d, size_t n, float fill = 0.0f) { return upload_floats(d, std::vector<float>(n, fill)); }
Span izeros(Device& d, size_t n) { return upload_ints(d, std::vector<int32_t>(n, 0)); }

// the synthetic pack: the hyper-connection matrices of every half of every layer and the final mixer, and the n-gram table
struct HcNames { std::string down, up; };
HcNames hc_names(int l, int half) { return {"blk." + std::to_string(l) + (half ? ".hc_ffn_down.weight" : ".hc_attn_down.weight"), "blk." + std::to_string(l) + (half ? ".hc_ffn_up.weight" : ".hc_attn_up.weight")}; }

// every matrix the pack's hc_fp8 section holds, read back into the codes and scales of the set it belongs to
bool read_hc_back(synth::Pack& pack, Weights& w) {
    const off::PackSection* sec = pack.section("hc_fp8");
    for (const off::Fp8Matrix& m : pack.hc_fp8) {
        HcSet* set = nullptr;
        bool down = false;
        for (int l = 0; l < LAYERS && set == nullptr; ++l)
            for (int half = 0; half < 2 && set == nullptr; ++half) {
                const HcNames n = hc_names(l, half);
                if (m.name == n.down || m.name == n.up) { set = &w.layer[(size_t) l].hc[half]; down = m.name == n.down; }
            }
        if (set == nullptr) { set = &w.final_hc; down = m.name == "hc_out.down.weight"; }
        std::vector<uint8_t>& codes = down ? set->down_back : set->up_back;
        std::vector<uint8_t>& scales = down ? set->down_scales_raw : set->up_scales_raw;
        std::string e;
        if (sec == nullptr || !off::read_span(sec->span, m.codes, m.rows * m.cols, codes, e) || !off::read_span(sec->span, m.scales, m.rows * 2, scales, e)) {
            std::printf("FAIL: read_span: %s\n", e.c_str());
            ++g_fail;
            return false;
        }
    }
    return true;
}

bool through_pack(const fs::path& dir, Weights& w, synth::Pack& pack) {
    using namespace synth;
    Spec spec;
    spec.hc.clear();   // the default list is the reader test's two matrices
    std::vector<const HcSet*> sets;
    hc_matrix_list(w, "hc_out.down.weight", "hc_out.up.weight", spec.hc, sets);
    uint64_t total = 0;
    const std::vector<HcPlace> at = hc_layout(spec.hc, total);
    std::string data(total, '\0');
    place_hc_sets(data, at, sets);
    spec.hc_data = data;
    std::string err;
    if (!open_spec(dir, spec, kTiny, pack, err, "model.basalt")) {
        std::printf("FAIL: the pack does not open: %s\n", err.c_str());
        ++g_fail;
        return false;
    }
    if (!read_hc_back(pack, w)) return false;
    for (int l = 0; l < LAYERS; ++l)
        for (int half = 0; half < 2; ++half) {
            const HcSet& h = w.layer[(size_t) l].hc[half];
            CHECK_MSG(h.down_back == h.down_codes && h.up_back == h.up_codes, "layer %d half %d: %zu/%zu bytes back (%zu/%zu put in)", l, half, h.down_back.size(), h.up_back.size(), h.down_codes.size(), h.up_codes.size());
        }
    return true;
}

struct Trace {
    bool ok = true;
    std::string why;
    std::vector<int> tokens;                           // the token fed at each step
    std::vector<std::vector<float>> logits;            // per step
    std::vector<std::vector<std::vector<float>>> stacks;   // [step][layer] the stack after the layer
    std::vector<std::vector<std::vector<float>>> xn2;      // [step][layer] the normed row the experts read
    std::vector<std::vector<float>> head_in;           // per step
    std::vector<std::vector<int32_t>> ids;             // per step: the sparse layer's selected cells (device)
    std::vector<std::vector<float>> ple_emb;           // per step: the sixteen decoded rows
    std::vector<int> sampled, ref_sampled;
    off::HandoffReport report;
};

struct DevHc { Span w_norm, dc, ds, uc, us, wi, scratch, mixed, inject; };

// the selection's count: written by the host before the select (the first form of this test), or by qsa_block_topk on the device (the way the model adapter runs)
bool g_counts_on_device = false;

struct LayerD {
    DevHc hc[2];
    Span wr, wsg, wsu, wsd, wsgate;
    Span gamma, dt, ssm_a, conv_w, wqkv, wz, wa, wb, wout, state, hist;   // the delta-net
    Span q_norm, k_norm, iq_norm, ik_norm, wq, wk, wv, wo, wiq, wik;      // the sparse attention
    Span kpool, vpool, page_table, tail, dead, pooled, block_pos, sel, steps, scores, partials;
};

Span sub(const Span& s, uint64_t at, uint64_t count) {
    Span r = s;
    r.offset += at;
    r.count = count;
    return r;
}

// one run of the model's forward pass on the device: the experts' homes, stream, handoff and host, the weights and the token's scratch on the card, then a step at a time. The members the
// steps share are named as the locals of the one function this was; every piece below is one section of it.
struct DeviceRun {
    Trace& tr;
    VulkanDevice& dev;
    const OpTable& t;
    Queue& q;
    const Weights& w;
    const cpu::NativeFmt& f;
    const std::vector<float>& rope;
    synth::Pack& pack;
    off::PleRows& ple;
    Outcome o;
    std::unique_ptr<off::ExpertHomes> homes;
    std::unique_ptr<off::ExpertStream> stream;
    std::unique_ptr<off::MoeHandoff> handoff;
    std::unique_ptr<off::HostExperts> host;
    off::HostHooks hooks;
    std::vector<Span> all;   // everything to free
    std::vector<LayerD> L;
    DevHc fin;
    Span embed, head, pkey, pval, pgk, pgq, pgc, pconv, phist, pscratch, ropet;
    // the token's scratch
    Span R, emb_row, ple_emb, tok_id, pos_id, logits_r, blockout, qkv, z, hh, gate, beta, y, idx_raw, kcur, kn, vcur, qfull, qcur, qn, qi_raw, qi, attn, attn_g;
    Span g1, u1, hsh, sh, sl, zero_n, shg, logits, tok_out, sampled, history;
    // the step in hand
    std::vector<int32_t> hist_tokens;
    int token = kPromptIds[0];
    int pos = 0;
    int32_t steps_v[4] = {0, 0, 0, 0};
    int32_t width = 0;
    std::vector<std::vector<float>> stacks, xn2s;
    std::vector<int32_t> step_ids;

    DeviceRun(Trace& trace, VulkanDevice& d, const OpTable& table, const Weights& weights, const cpu::NativeFmt& fmt, const std::vector<float>& rope_table, synth::Pack& p, off::PleRows& rows)
        : tr(trace), dev(d), t(table), q(d.queue()), w(weights), f(fmt), rope(rope_table), pack(p), ple(rows) {}

    void fail(const std::string& why) { tr.ok = false; tr.why = why; }
    Span keep(Span s) { all.push_back(s); return s; }

    bool open_experts(int card_slots, bool zero_rows);
    DevHc make_hc(const HcSet& s);
    void upload_layers();
    void upload_head_and_ple();
    void alloc_scratch();
    Outcome hc_read(const DevHc& d, const Span& mixed_out, bool inject);
    Outcome hc_write(const Span& base, const Span& block, const Span& inject, const Span& dst, int n, int hc);
    void delta_block(LayerD& d, const Span& xn);
    void sparse_block(LayerD& d, const Span& xn);
    void norm_and_rope(const Span& in, const Span& gamma, int heads, int dim, const Span& out);
    void sparse_keys(LayerD& d, const Span& xn);
    void sparse_queries(LayerD& d, const Span& xn);
    void sparse_attend(LayerD& d);
    void experts_half(int l, LayerD& d, const Span& xn2);
    void layer(int l);
    bool host_inputs(int step);
    bool head_and_sample(int step);
    bool step(int step);
    void finish();
};

bool DeviceRun::open_experts(int card_slots, bool zero_rows) {
    off::Spec spec;
    spec.n_layers = LAYERS;
    spec.n_expert = E;
    spec.card_slots = card_slots;
    spec.homes = off::ExpertHomes::plan(off::Budgets::all_in_ram(E, card_slots));
    spec.expert_bytes.assign((size_t) LAYERS * E, f.bytes);
    homes = std::make_unique<off::ExpertHomes>(spec);
    stream = std::make_unique<off::ExpertStream>(dev, *homes);
    o = stream->open();
    if (!o.ok) { fail(o.why); return false; }
    for (int l = 0; l < LAYERS; ++l)
        for (int x = 0; x < E; ++x) std::memcpy(stream->ram_ptr(l, x), w.layer[(size_t) l].blobs[(size_t) x].data(), f.bytes);
    if (!(o = stream->seed()).ok) { fail(o.why); return false; }
    off::HandoffConfig cfg;
    cfg.rows_max = 1;
    cfg.k = TOP;
    cfg.n_embd = N;
    cfg.n_ff = FF;
    cfg.n_expert = E;
    cfg.fmt = ExpertFormat::Mxfp8;
    cfg.blob_bytes = f.bytes;
    cfg.zero_rows_for_test = zero_rows;
    cfg.serialize = std::getenv("BASALT_TEST_SERIALIZE") != nullptr;   // a diagnostic for a driver where the placements part: idle the device after each card op
    handoff = std::make_unique<off::MoeHandoff>(dev, *homes, *stream, cfg);
    if (!(o = handoff->open()).ok) { fail(o.why); return false; }
    off::HostExpertsSpec hs;
    hs.fmt = ExpertFormat::Mxfp8;
    hs.n_embd = N;
    hs.n_ff = FF;
    hs.rows_max = 1;
    hs.workers = 2;
    host = std::make_unique<off::HostExperts>(*stream, hs);
    if (!(o = host->open()).ok) { fail(o.why); return false; }
    hooks = host->hooks();
    return true;
}

DevHc DeviceRun::make_hc(const HcSet& s) {
    DevHc d;
    d.w_norm = keep(upload_floats(dev, s.w_norm));
    d.dc = keep(upload_bytes(dev, s.down_back, Dtype::U8, s.down_back.size()));
    d.uc = keep(upload_bytes(dev, s.up_back, Dtype::U8, s.up_back.size()));
    d.ds = keep(upload_bytes(dev, s.down_scales_raw, Dtype::BF16, s.down_scales_raw.size() / 2));
    d.us = keep(upload_bytes(dev, s.up_scales_raw, Dtype::BF16, s.up_scales_raw.size() / 2));
    if (!s.w_inject.empty()) d.wi = keep(bf16_span(dev, s.w_inject));
    d.scratch = keep(zeros(dev, basalt::backend::hc_read_scratch_floats(N, HC, LR)));
    d.mixed = keep(zeros(dev, N));
    d.inject = keep(zeros(dev, HC));
    return d;
}

// the weights on the device: every layer's
void DeviceRun::upload_layers() {
    L.resize((size_t) LAYERS);
    const std::vector<int32_t> perm = {5, 2, 7, 0, 6, 1, 4, 3};   // a permuted page table: logical page -> physical page
    const auto bf = [&](const std::vector<uint16_t>& v) { return keep(bf16_span(dev, v)); };   // a BF16 matrix on the device, kept
    const auto fl = [&](const std::vector<float>& v) { return keep(upload_floats(dev, v)); };
    for (int l = 0; l < LAYERS; ++l) {
        const LayerW& x = w.layer[(size_t) l];
        LayerD& d = L[(size_t) l];
        d.hc[0] = make_hc(x.hc[0]);
        d.hc[1] = make_hc(x.hc[1]);
        d.wr = bf(x.wr); d.wsg = bf(x.wsg.bf); d.wsu = bf(x.wsu.bf);
        d.wsd = bf(x.wsd.bf); d.wsgate = bf(x.wsgate);
        if (!is_qsa(l)) {
            d.gamma = fl(x.gamma); d.dt = fl(x.dt); d.ssm_a = fl(x.ssm_a);
            d.conv_w = fl(x.conv_w);
            d.wqkv = bf(x.wqkv.bf); d.wz = bf(x.wz.bf); d.wa = bf(x.wa);
            d.wb = bf(x.wb); d.wout = bf(x.wout.bf);
            d.state = keep(zeros(dev, (size_t) S * HV * S)); d.hist = keep(zeros(dev, (size_t) C * 3));
        } else {
            d.q_norm = fl(x.q_norm); d.k_norm = fl(x.k_norm);
            d.iq_norm = fl(x.iq_norm); d.ik_norm = fl(x.ik_norm);
            d.wq = bf(x.wq.bf); d.wk = bf(x.wk.bf); d.wv = bf(x.wv.bf);
            d.wo = bf(x.wo.bf); d.wiq = bf(x.wiq.bf); d.wik = bf(x.wik.bf);
            const uint64_t pool = (uint64_t) (MAXC / PAGE) * NKV * PAGE * HD;
            d.kpool = keep(upload_bytes(dev, std::vector<uint8_t>(pool * 2, 0), Dtype::F16, pool));
            d.vpool = keep(upload_bytes(dev, std::vector<uint8_t>(pool * 2, 0), Dtype::F16, pool));
            d.page_table = keep(upload_ints(dev, perm));
            d.tail = keep(zeros(dev, (size_t) (IBLK - 1) * IDX)); d.dead = keep(zeros(dev, IDX));
            d.pooled = keep(zeros(dev, (size_t) (MAXC / IBLK + 2) * IDX));   // the score op reads max_blocks = max_cells / idx_block + 2 rows
            d.block_pos = keep(izeros(dev, 1));
            d.sel = keep(izeros(dev, 1 + WIDTH)); d.steps = keep(izeros(dev, 4));
            d.scores = keep(zeros(dev, (size_t) MAXC / IBLK + 2));
            d.partials = keep(zeros(dev, basalt::backend::qsa_attend_scratch_floats(1, WIDTH, 64, NH, HD)));
        }
    }
}

// the final mixer, the head, the n-gram block's weights and the rope table
void DeviceRun::upload_head_and_ple() {
    fin = make_hc(w.final_hc);
    std::vector<uint8_t> embed_raw(w.embed.size() * 2);
    std::memcpy(embed_raw.data(), w.embed.data(), embed_raw.size());
    embed = keep(upload_bytes(dev, embed_raw, Dtype::F16, w.embed.size()));
    std::vector<uint8_t> plane((size_t) VOCAB * N + (size_t) VOCAB * 4);
    std::memcpy(plane.data(), w.head_codes.data(), (size_t) VOCAB * N);
    std::memcpy(plane.data() + (size_t) VOCAB * N, w.head_scales.data(), (size_t) VOCAB * 4);
    head = keep(upload_bytes(dev, plane, Dtype::U8, plane.size()));
    pkey = keep(bf16_span(dev, w.ple_key)), pval = keep(bf16_span(dev, w.ple_value));
    pgk = keep(upload_floats(dev, w.ple_gk)), pgq = keep(upload_floats(dev, w.ple_gq)), pgc = keep(upload_floats(dev, w.ple_gc));
    std::vector<uint8_t> pc_raw(w.ple_conv_h.size() * 2);
    std::memcpy(pc_raw.data(), w.ple_conv_h.data(), pc_raw.size());
    pconv = keep(upload_bytes(dev, pc_raw, Dtype::F16, w.ple_conv_h.size()));
    phist = keep(zeros(dev, (size_t) D * basalt::backend::kPleHistoryRows));
    pscratch = keep(zeros(dev, basalt::backend::ple_scratch_floats(N, HC)));
    ropet = keep(upload_floats(dev, rope));
}

// the token's scratch
void DeviceRun::alloc_scratch() {
    R = keep(zeros(dev, D)), emb_row = keep(zeros(dev, N)), ple_emb = keep(zeros(dev, N)), tok_id = keep(izeros(dev, 1)), pos_id = keep(izeros(dev, 1));
    logits_r = keep(zeros(dev, E)), blockout = keep(zeros(dev, N));
    qkv = keep(zeros(dev, C)), z = keep(zeros(dev, VD)), hh = keep(zeros(dev, C)), gate = keep(zeros(dev, HV)), beta = keep(zeros(dev, HV)), y = keep(zeros(dev, VD));
    idx_raw = keep(zeros(dev, IDX)), kcur = keep(zeros(dev, NKV * HD)), kn = keep(zeros(dev, NKV * HD)), vcur = keep(zeros(dev, NKV * HD));
    qfull = keep(zeros(dev, NH * 2 * HD)), qcur = keep(zeros(dev, NH * HD)), qn = keep(zeros(dev, NH * HD));
    qi_raw = keep(zeros(dev, INH * IDX)), qi = keep(zeros(dev, INH * IDX)), attn = keep(zeros(dev, NH * HD)), attn_g = keep(zeros(dev, NH * HD));
    g1 = keep(zeros(dev, FF)), u1 = keep(zeros(dev, FF)), hsh = keep(zeros(dev, FF)), sh = keep(zeros(dev, N)), sl = keep(zeros(dev, 1)), zero_n = keep(zeros(dev, N));
    shg = keep(zeros(dev, N)), logits = keep(zeros(dev, VOCAB)), tok_out = keep(izeros(dev, 1)), sampled = keep(izeros(dev, 1));
    history = keep(izeros(dev, kSteps));
}

Outcome DeviceRun::hc_read(const DevHc& d, const Span& mixed_out, bool inject) {
    basalt::backend::HcReadArgs a;
    a.R = R; a.w_norm = d.w_norm; a.down_codes = d.dc; a.down_scales = d.ds; a.up_codes = d.uc; a.up_scales = d.us;
    if (inject) a.w_inject = d.wi;
    a.scratch = d.scratch; a.mixed = mixed_out; a.inject = d.inject; a.n_embd = N; a.hc = HC; a.hc_lr = LR; a.eps = EPS;
    return t.hc_read(dev, q, a);
}

Outcome DeviceRun::hc_write(const Span& base, const Span& block, const Span& inject, const Span& dst, int n, int hc) {
    basalt::backend::HcWriteArgs a;
    a.R = base; a.block_out = block; a.inject = inject; a.out = dst; a.n_embd = n; a.hc = hc;
    return t.hc_write(dev, q, a);
}

// the gated delta-net block of a layer's first half
void DeviceRun::delta_block(LayerD& d, const Span& xn) {
    if (o.ok) o = t.matvec_bf16(dev, q, d.wqkv, xn, qkv, C, N);
    if (o.ok) o = t.matvec_bf16(dev, q, d.wz, xn, z, VD, N);
    if (o.ok) o = t.gdn_alpha_beta(dev, q, {.x = xn, .w_alpha = d.wa, .w_beta = d.wb, .dt = d.dt, .ssm_a = d.ssm_a, .gate = gate, .beta = beta, .rows = 1, .n_embd = N, .h_v = HV});
    if (o.ok) o = t.gdn_conv_silu_l2(dev, q, {.history = d.hist, .qkv = qkv, .conv_w = d.conv_w, .h = hh, .rows = 1, .channels = C, .head_dim = S, .l2_groups = 2 * HK, .eps = EPS});
    if (o.ok) o = t.gdn_step_norm(dev, q, {.state = d.state, .h = hh, .gate = gate, .beta = beta, .z = z, .gamma = d.gamma, .y = y, .rows = 1, .h_k = HK, .h_v = HV, .head_dim = S, .eps = EPS});
    if (o.ok) o = t.matvec_bf16(dev, q, d.wout, y, blockout, N, VD);
}

// the sparse-attention block of a layer's first half: the key and value appended, the queries, the indexer's scores and selection, the attention over the selected cells
void DeviceRun::sparse_block(LayerD& d, const Span& xn) {
    sparse_keys(d, xn);
    sparse_queries(d, xn);
    sparse_attend(d);
}

// the rows' per-head RMS norm into `out`, then the rotary embedding of `out` at the step's position
void DeviceRun::norm_and_rope(const Span& in, const Span& gamma, int heads, int dim, const Span& out) {
    if (o.ok) o = t.rms_norm_rows(dev, q, in, gamma, heads, dim, EPS, out);
    if (o.ok) o = t.rope(dev, q, {.x = out, .table = ropet, .positions = pos_id, .rows = 1, .n_heads = heads, .head_dim = dim, .n_rot = NROT, .neox = true});
}

void DeviceRun::sparse_keys(LayerD& d, const Span& xn) {
    if (o.ok) o = t.matvec_bf16(dev, q, d.wik, xn, idx_raw, IDX, N);
    if (o.ok) o = t.matvec_bf16(dev, q, d.wk, xn, kcur, NKV * HD, N);
    if (o.ok) o = t.matvec_bf16(dev, q, d.wv, xn, vcur, NKV * HD, N);
    norm_and_rope(kcur, d.k_norm, NKV, HD, kn);
    if (o.ok) o = t.kv_append(dev, q, {.k_pool = d.kpool, .v_pool = d.vpool, .k_scale = Span{}, .v_scale = Span{}, .page_table = d.page_table, .pos = pos_id, .kcur = kn, .vcur = vcur, .rows = 1, .n_head_kv = NKV, .head_dim = HD, .page_size = PAGE, .banks = nullptr});
    if (o.ok) o = t.idx_key_append_pool(dev, q, {.raw = idx_raw, .pos = pos_id, .pos_base = 0, .gamma = d.ik_norm, .eps = EPS, .tail = d.tail, .dead = d.dead, .pooled = d.pooled, .block_pos = d.block_pos, .rope_table = ropet, .rows = 1, .idx_dim = IDX, .idx_block = IBLK, .n_rot = NROT, .max_cells = MAXC});
}

void DeviceRun::sparse_queries(LayerD& d, const Span& xn) {
    if (o.ok) o = t.matvec_bf16(dev, q, d.wq, xn, qfull, NH * 2 * HD, N);
    for (int h = 0; h < NH && o.ok; ++h) o = dev.copy_async(q, qcur.buf, (uint64_t) h * HD * 4, qfull.buf, (uint64_t) h * 2 * HD * 4, (uint64_t) HD * 4);   // the first half of each row
    norm_and_rope(qcur, d.q_norm, NH, HD, qn);
    if (o.ok) o = t.matvec_bf16(dev, q, d.wiq, xn, qi_raw, INH * IDX, N);
    norm_and_rope(qi_raw, d.iq_norm, INH, IDX, qi);
}

void DeviceRun::sparse_attend(LayerD& d) {
    if (o.ok) o = dev.upload(d.steps.buf, 0, steps_v, 16, q);
    if (o.ok && !g_counts_on_device) o = dev.upload(d.sel.buf, 0, &width, 4, q);
    if (o.ok) o = t.qsa_block_scores(dev, q, {.pooled = d.pooled, .dead = d.dead, .q_idx = qi, .steps = d.steps, .scores = d.scores, .nq = 1, .max_blocks = MAXC / IBLK + 2, .pooled_stride = IDX, .idx_n_head = INH, .idx_dim = IDX, .idx_block = IBLK});
    if (o.ok) o = t.qsa_block_topk(dev, q, {.scores = d.scores, .steps = d.steps, .ids = sub(d.sel, 1, WIDTH), .nq = 1, .max_blocks = MAXC / IBLK + 2, .cap = WIDTH, .idx_block = IBLK, .counts = g_counts_on_device ? sub(d.sel, 0, 1) : Span{}});
    if (o.ok) {
        basalt::backend::QsaAttendArgs a;
        a.q = qn; a.k = d.kpool; a.v = d.vpool; a.page_table = d.page_table; a.sel = d.sel; a.partials = d.partials; a.out = attn;
        a.n_q = 1; a.n_head = NH; a.n_head_kv = NKV; a.head_dim = HD; a.page_size = PAGE; a.cap = WIDTH; a.chunk = 64; a.scale = 0.125f; a.int8 = false;
        o = t.qsa_attend_splitk(dev, q, a);
        if (o.ok) o = t.qsa_merge(dev, q, a);
    }
    if (o.ok) o = t.qsa_gate_apply(dev, q, attn, qfull, attn_g, NH, HD);
    if (o.ok) o = t.matvec_bf16(dev, q, d.wo, attn_g, blockout, N, NH * HD);
    if (o.ok) step_ids = download_ints(dev, d.sel);
}

// a layer's second half after the router: the experts through the handoff, the shared expert, and both written back into the stack
void DeviceRun::experts_half(int l, LayerD& d, const Span& xn2) {
    if (o.ok) o = t.matvec_bf16(dev, q, d.wr, xn2, logits_r, E, N);
    if (o.ok) o = handoff->begin(l, logits_r, xn2, 1);
    if (o.ok) o = handoff->serve(l, hooks);
    if (o.ok) o = handoff->finish();
    if (o.ok) o = t.matvec_bf16(dev, q, d.wsg, xn2, g1, FF, N);
    if (o.ok) o = t.matvec_bf16(dev, q, d.wsu, xn2, u1, FF, N);
    if (o.ok) o = t.swiglu(dev, q, g1, u1, hsh, FF);
    if (o.ok) o = t.matvec_bf16(dev, q, d.wsd, hsh, sh, N, FF);
    if (o.ok) o = t.matvec_bf16(dev, q, d.wsgate, xn2, sl, 1, N);
    if (o.ok) o = t.scale(dev, q, sh, 0.5f);   // exact: hc_write's 2 sigmoid(x) then gives sh * sigmoid(x)
    if (o.ok) o = hc_write(zero_n, sh, sl, shg, N, 1);
    if (o.ok) o = t.add(dev, q, shg, handoff->output());
    if (o.ok) o = hc_write(R, shg, d.hc[1].inject, R, N, HC);
}

void DeviceRun::layer(int l) {
    LayerD& d = L[(size_t) l];
    if (l == PLE_LAYER && o.ok) {
        basalt::backend::PleBlockArgs a;
        a.emb = ple_emb; a.hidden = R; a.hist = phist; a.key_w = pkey; a.value_w = pval; a.norm_key = pgk; a.norm_query = pgq; a.norm_conv = pgc;
        a.conv_w = pconv; a.scratch = pscratch; a.result = R; a.n_embd = N; a.hc = HC; a.advance = true;
        o = t.ple_block(dev, q, a);
    }
    // ---- the first half
    if (o.ok) o = hc_read(d.hc[0], d.hc[0].mixed, true);
    const Span& xn = d.hc[0].mixed;   // the read's output goes straight into the block
    if (!is_qsa(l)) delta_block(d, xn);
    else sparse_block(d, xn);
    if (o.ok) o = hc_write(R, blockout, d.hc[0].inject, R, N, HC);
    // ---- the second half
    if (o.ok) o = hc_read(d.hc[1], d.hc[1].mixed, true);
    const Span& xn2 = d.hc[1].mixed;
    if (o.ok) xn2s.push_back(download_floats(dev, xn2));
    experts_half(l, d, xn2);
    if (o.ok) stacks.push_back(download_floats(dev, R));
}

// the host: the n-gram rows of the token (the hash, then the table's rows through the offload reader) and the step's integers, then the embedding on every stream
bool DeviceRun::host_inputs(int step) {
    if (step < kPrompt) token = kPromptIds[step];
    tr.tokens.push_back(token);
    hist_tokens.push_back(token);
    pos = step;
    std::vector<float> emb16((size_t) N);
    const int32_t prev[2] = {pos >= 2 ? hist_tokens[(size_t) pos - 2] : off::kPleNullToken, pos >= 1 ? hist_tokens[(size_t) pos - 1] : off::kPleNullToken};
    std::string err;
    if (!ple.embed(&token, prev, 1, pack.ple_consts, emb16.data(), err)) { fail(err); return false; }
    tr.ple_emb.push_back(emb16);
    const int32_t one_pos = pos;
    steps_v[0] = pos; steps_v[1] = pos + 1; steps_v[2] = (pos + 1) / IBLK; steps_v[3] = std::min((pos + 1) / IBLK * IBLK, ITOPK) + (pos + 1) % IBLK;
    width = steps_v[3];
    o = dev.upload(ple_emb.buf, 0, emb16.data(), (size_t) N * 4, q);
    if (o.ok) o = dev.upload(tok_id.buf, 0, &token, 4, q);
    if (o.ok) o = dev.upload(pos_id.buf, 0, &one_pos, 4, q);
    // ---- the embedding on every stream
    if (o.ok) o = t.embed_gather(dev, q, embed, tok_id, emb_row, 1, N);
    for (int s = 0; s < HC && o.ok; ++s) o = dev.copy_async(q, R.buf, (uint64_t) s * N * 4, emb_row.buf, 0, (uint64_t) N * 4);
    return true;
}

// the final mixer, the output norm, the head and the pick; then the sampler against its reference on the device's own logits
bool DeviceRun::head_and_sample(int step) {
    if (o.ok) o = hc_read(fin, fin.mixed, false);
    const Span& head_in = fin.mixed;   // the head reads the final mixer's output directly
    if (o.ok) o = t.head_i8_w8a8(dev, q, head, head_in, logits, VOCAB, N, 1);
    if (o.ok) o = t.argmax(dev, q, logits, tok_out, VOCAB);
    if (!o.ok) { fail("step " + std::to_string(step) + ": " + o.why); return false; }
    tr.stacks.push_back(stacks);
    tr.xn2.push_back(xn2s);
    tr.ids.push_back(step_ids);
    tr.head_in.push_back(download_floats(dev, head_in));
    tr.logits.push_back(download_floats(dev, logits));
    const std::vector<int32_t> next = download_ints(dev, tok_out);
    // the sampler against its reference on the device's own logits: temperature, top-k, top-p and a seed
    SamplerParams sp;
    sp.top_k = 20; sp.top_p = 0.9f; sp.temperature = 0.8f; sp.seed = 7; sp.counter = (uint64_t) step;
    std::vector<int32_t> hist_dev(hist_tokens.begin(), hist_tokens.end());
    o = dev.upload(history.buf, 0, hist_dev.data(), hist_dev.size() * 4, q);
    if (o.ok) o = t.sample(dev, q, {.logits = logits, .history = sub(history, 0, hist_dev.size()), .out = sampled, .rows = 1, .n_vocab = VOCAB, .n_history = (int) hist_dev.size(), .params = sp});
    if (!o.ok) { fail("sample: " + o.why); return false; }
    tr.sampled.push_back(download_ints(dev, sampled)[0]);
    tr.ref_sampled.push_back(basalt::backend::sample_reference(tr.logits.back().data(), VOCAB, hist_dev.data(), (int) hist_dev.size(), sp, 0));
    if (step >= kPrompt - 1) token = next[0];
    return true;
}

// one token through every layer; false: the run failed (tr says why)
bool DeviceRun::step(int s) {
    if (!host_inputs(s)) return false;
    stacks.clear();
    xn2s.clear();
    step_ids.clear();
    for (int l = 0; l < LAYERS && o.ok; ++l) layer(l);
    return head_and_sample(s);
}

void DeviceRun::finish() {
    tr.report = handoff->report();
    (void) dev.sync();
    for (Span& s : all) dev.free(s.buf);
}

// the ops the model's forward needs of a device, by what they do
bool has_block_ops(const OpTable& t) { return t.hc_read && t.hc_write && t.ple_block && t.matvec_bf16 && t.rms_norm_rows && t.swiglu && t.scale && t.add && t.rope; }
bool has_attention_ops(const OpTable& t) {
    return t.gdn_alpha_beta && t.gdn_conv_silu_l2 && t.gdn_step_norm && t.kv_append && t.idx_key_append_pool && t.qsa_block_scores && t.qsa_block_topk && t.qsa_attend_splitk &&
           t.qsa_merge && t.qsa_gate_apply;   // the sparse layer's attention merges the split's partials before the gate: without it the layer cannot run
}
bool has_head_ops(const OpTable& t) { return t.embed_gather && t.head_i8_w8a8 && t.argmax && t.sample; }

Trace run_device(int card_slots, bool zero_rows, const Weights& w, const cpu::NativeFmt& f, const std::vector<float>& rope, synth::Pack& pack, off::PleRows& ple, bool without_merge = false) {
    Trace tr;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    OpTable broken = dev.ops();
    const OpTable* t = &dev.ops();
    if (without_merge) {   // the device's own table, without the one op the sparse layer's attention needs
        broken.qsa_merge = nullptr;
        t = &broken;
    }
    const bool supported = has_block_ops(*t) && has_attention_ops(*t) && has_head_ops(*t);
    if (!supported) {
        if (!without_merge) op_present(dev, false, "the ops of the model");   // the device's own table: the test cannot run without them
        tr.ok = false;
        tr.why = "the op table has not every op the model's forward needs";
        return tr;
    }
    {
        DeviceRun run(tr, dev, *t, w, f, rope, pack, ple);
        if (!run.open_experts(card_slots, zero_rows)) return tr;
        run.upload_layers();
        run.upload_head_and_ple();
        run.alloc_scratch();
        for (int step = 0; step < kSteps && tr.ok; ++step)
            if (!run.step(step)) break;
        run.finish();
    }
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return tr;
}

// the engine's CPU expert pool over the device's own normed rows, every expert of every layer in RAM: the routed rows of the reference
struct RefExperts : RefExpertsBase {
    RefExperts(const Weights& w, const cpu::NativeFmt& f) {
        open_or_skip(env);
        off::HostExpertsSpec hs;
        hs.fmt = ExpertFormat::Mxfp8;
        hs.n_embd = N;
        hs.n_ff = FF;
        hs.rows_max = 1;
        hs.workers = 2;
        open_all_in_ram(LAYERS, E, [&](int, int) { return (size_t) f.bytes; }, [&](int l, int x) -> const std::vector<uint8_t>& { return w.layer[(size_t) l].blobs[(size_t) x]; }, hs);
    }
};

struct Result {
    double worst_logit = 0, worst_stack = 0, worst_head = 0;
    int ids_wrong = 0, argmax_wrong = 0;
    double min_margin = 1e30;
    std::vector<std::vector<double>> logits;
};

// the sparse layer's selected cells: the device's list (count first) against the reference's
bool same_selection(const std::vector<int32_t>& d, const std::vector<int>& last_ids) {
    const int count = d.empty() ? 0 : d[0];
    bool same = count == (int) last_ids.size();
    for (int i = 0; same && i < count; ++i) same = d[(size_t) i + 1] == last_ids[(size_t) i];
    return same;
}

// the greedy pick: the reference's argmax is the token the device chose, with a margin
void tally_greedy_pick(Result& r, const std::vector<double>& lg, const Trace& dev, int step) {
    int best = 0;
    r.min_margin = std::min(r.min_margin, greedy_margin(lg, best));
    if (step >= kPrompt - 1 && step + 1 < kSteps && dev.tokens[(size_t) step + 1] != best) ++r.argmax_wrong;
}

// the reference over the tokens the device fed, with the device's normed rows for the experts and the head
// `head_from_device`: the reference scores the device's own final mixer row instead of its own (a diagnostic: the head's int8 rounding reads the device's row); the reference's own row is
// always compared with the device's, so a final mixer that returns the wrong row is caught either way
Result reference_run(const Weights& w, const std::vector<float>& rope, RefExperts& ex, const Trace& dev, bool select_all, bool skip_ple, bool compare_ids,
                     bool head_from_device) {
    Result r;
    RefModel m(w, rope);
    m.select_all = select_all;
    m.skip_ple = skip_ple;
    int step = 0;
    m.experts = experts_on_device_rows(ex, step, dev.xn2);
    for (step = 0; step < kSteps; ++step) {
        std::vector<std::vector<float>> xn2s;
        const std::vector<double> lg = forward_ref(m, dev.tokens[(size_t) step], step, dev.ple_emb[(size_t) step], &xn2s, head_from_device ? &dev.head_in[(size_t) step] : nullptr);
        r.logits.push_back(lg);
        r.worst_logit = std::max(r.worst_logit, rel_err(dev.logits[(size_t) step], lg));
        // the reference's own final mixer against the device's: the row the head read, which the reference computes for itself
        r.worst_head = std::max(r.worst_head, rel_err(dev.head_in[(size_t) step], m.last_head_in));
        for (int l = 0; l < LAYERS; ++l) r.worst_stack = std::max(r.worst_stack, rel_err(dev.stacks[(size_t) step][(size_t) l], m.after_layer[(size_t) l]));
        if (compare_ids && !same_selection(dev.ids[(size_t) step], m.last_ids)) ++r.ids_wrong;
        tally_greedy_pick(r, lg, dev, step);
    }
    return r;
}

// what one run of the forward needs besides its placement
struct Fixture {
    const Weights& w;
    const cpu::NativeFmt& f;
    const std::vector<float>& rope;
    synth::Pack& pack;
    off::PleRows& ple;
    Trace run(int slots, bool zero_host) const { return run_device(slots, zero_host, w, f, rope, pack, ple); }
};

// the device against the double reference: logits and stacks within their tolerances, the selected cells, the greedy pick and its margin
void check_against_double(const Result& ref) {
    std::printf("against double: worst logit %.3g (tolerance %.0e), worst stack %.3g (%.0e), the final mixer %.3g (%.0e); the sparse layer's selected cells differ at %d of %d steps; "
                "the reference's argmax is the device's token at all but %d of %d generated steps; smallest margin %.3g of the largest logit\n",
                ref.worst_logit, kLogitTol, ref.worst_stack, kStackTol, ref.worst_head, kMixerTol, ref.ids_wrong, kSteps, ref.argmax_wrong, kGenerate, ref.min_margin);
    CHECK(ref.worst_logit <= kLogitTol);
    CHECK(ref.worst_stack <= kStackTol);
    CHECK(ref.worst_head <= kMixerTol);
    CHECK(ref.ids_wrong == 0);
    CHECK(ref.argmax_wrong == 0);
    CHECK(ref.min_margin > 2 * kLogitTol);   // a greedy pick is only a test when the best token leads by more than the error
    // the sparse layer's selection really cut the cells at the end (more than WIDTH cached)
    CHECK(kSteps > WIDTH);
}

// the sampler: the device's pick against the host reference on the same logits, every step
void check_sampler(const Trace& half) {
    int sampler_wrong = 0;
    for (int i = 0; i < kSteps; ++i) sampler_wrong += half.sampled[(size_t) i] != half.ref_sampled[(size_t) i];
    std::printf("sampler (temperature 0.8, top-k 20, top-p 0.9, a seed): the device's token is the reference's at %d of %d steps\n", kSteps - sampler_wrong, kSteps);
    CHECK(sampler_wrong == 0);
}

// the same forward with every expert on the card, and with none: the greedy tokens and the logits agree
void check_other_placements(const Fixture& fx, const Trace& half) {
    for (const int slots : {E, 0}) {
        const Trace other = fx.run(slots, false);
        CHECK_MSG(other.ok, "slots %d: %s", slots, other.why.c_str());
        if (!other.ok) continue;
        double d = 0;
        std::string per_step;
        for (int i = 0; i < kSteps; ++i) {
            std::vector<double> ref_row(half.logits[(size_t) i].begin(), half.logits[(size_t) i].end());
            const double di = rel_err(other.logits[(size_t) i], ref_row);
            d = std::max(d, di);
            char buf[32];
            std::snprintf(buf, sizeof buf, " %.2g", di);
            per_step += buf;
        }
        if (d > kLogitTol) std::printf("%s the card, per step the logits differ from the half-and-half run by:%s (the first step above the tolerance shows where the placements part; model_run --dump-ops finds the op)\n", slots ? "every expert on" : "no expert on", per_step.c_str());
        std::printf("%s the card: the logits differ from the half-and-half run by %.3g, the tokens %s\n", slots ? "every expert on" : "no expert on", d,
                    other.tokens == half.tokens ? "are the same" : "DIFFER");
        CHECK(other.tokens == half.tokens);
        CHECK(d <= kLogitTol);
    }
}

// the selection's count written on the device by qsa_block_topk, with no host write of it: the same forward, bit for bit
void check_counts_on_device(const Fixture& fx, const Trace& half) {
    g_counts_on_device = true;
    const Trace dc = fx.run(E / 2, false);
    g_counts_on_device = false;
    CHECK_MSG(dc.ok, "counts on the device: %s", dc.why.c_str());
    if (dc.ok) {
        int differ = 0;
        for (int i = 0; i < kSteps; ++i)
            if (dc.logits[(size_t) i].size() != half.logits[(size_t) i].size() ||
                std::memcmp(dc.logits[(size_t) i].data(), half.logits[(size_t) i].data(), half.logits[(size_t) i].size() * 4) != 0) ++differ;
        std::printf("the selection's count written on the device (no host write of sel[0]): the logits are bit-identical to the host-written run at %d of %d steps, the tokens %s\n", kSteps - differ,
                    kSteps, dc.tokens == half.tokens ? "are the same" : "DIFFER");
        CHECK(differ == 0);
        CHECK(dc.tokens == half.tokens);
    }
}

// the host's rows zeroed: the model loses the host's experts and the greedy tokens or the logits move
void check_host_rows_zeroed(const Fixture& fx, const Trace& half) {
    const Trace z = fx.run(E / 2, true);
    CHECK(z.ok);
    if (z.ok) {
        double d = 0;
        for (int i = 0; i < std::min(kSteps, (int) z.logits.size()); ++i) {
            std::vector<double> ref_row(half.logits[(size_t) i].begin(), half.logits[(size_t) i].end());
            d = std::max(d, rel_err(z.logits[(size_t) i], ref_row));
        }
        std::printf("falsifier, the host's rows zeroed: the logits move by %.3g (needs more than %.3g)\n", d, kFalsifierFactor * kLogitTol);
        CHECK(d > kFalsifierFactor * kLogitTol);
    }
}

// reference variants the device must not match: no selection (every cell attended), no n-gram block
void check_reference_variants(const Weights& w, const std::vector<float>& rope, RefExperts& ex, const Trace& half) {
    const Result all_cells = reference_run(w, rope, ex, half, true, false, false, false);
    const Result no_ple = reference_run(w, rope, ex, half, false, true, false, false);
    std::printf("falsifier, the sparse layer attending every cell: the logits are %.3g away; no n-gram block: %.3g away (each needs more than %.3g)\n", all_cells.worst_logit,
                no_ple.worst_logit, kFalsifierFactor * kLogitTol);
    CHECK(all_cells.worst_logit > kFalsifierFactor * kLogitTol);
    CHECK(no_ple.worst_logit > kFalsifierFactor * kLogitTol);
}

}  // namespace

int main() {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, N, FF, f, err, 0.0f)) {
        std::printf("FAIL native_fmt: %s\n", err.c_str());
        return 1;
    }
    CHECK(f.bytes % 256 == 0);
    Weights w = make_weights([&](uint32_t seed) { return mxfp8::make_blob(f, seed); });
    synth::TempDir dir;
    synth::Pack pack;
    if (!through_pack(dir.path, w, pack)) return finish("forward_vulkan_test");
    off::PleRows ple;
    off::PleRowsOptions po;
    po.mode = off::PleIo::Auto;
    if (!ple.open(pack, po, err)) { std::printf("FAIL: the n-gram table: %s\n", err.c_str()); return 1; }
    std::printf("n-gram rows via %s\n", ple.mode() == off::PleIo::Ram ? "memory" : "direct reads");
    basalt::kernels::RopeScaling yarn;
    yarn.type = basalt::kernels::RopeScalingType::YaRN;
    yarn.freq_base = 1e7;
    yarn.factor = 4.0;
    yarn.orig_ctx = 2048;
    yarn.ext_factor = 1.0;
    const std::vector<float> rope = basalt::backend::build_rope_table(yarn, NROT, 64);

    // the card holds half the experts of each layer
    const Trace half = run_device(E / 2, false, w, f, rope, pack, ple);
    CHECK_MSG(half.ok, "the forward: %s", half.why.c_str());
    if (!half.ok) return finish("forward_vulkan_test");
    CHECK(half.report.card_pairs > 0 && half.report.host_pairs > 0);
    std::printf("T6f over %d steps (%d prompt, %d generated): experts half on the card: %lld pairs on the card, %lld through the host\n", kSteps, kPrompt, kGenerate,
                (long long) half.report.card_pairs, (long long) half.report.host_pairs);

    RefExperts ex(w, f);
    CHECK(ex.ok);
    if (!ex.ok) return finish("forward_vulkan_test");
    // the ordinary reference: it computes the final mixer for itself, so the device's row is compared with it and not taken from it
    const Result ref = reference_run(w, rope, ex, half, false, false, true, false);
    check_against_double(ref);
    // the diagnostic: the reference on the device's own final mixer row (the head's int8 rounding reads the device's row, so its logits are the closest to the device's)
    const Result ref_device_row = reference_run(w, rope, ex, half, false, false, true, true);
    std::printf("diagnostic: the reference on the device's own final mixer row: the logits are %.3g away (the ordinary reference's: %.3g)\n", ref_device_row.worst_logit, ref.worst_logit);
    check_sampler(half);
    // a table without qsa_merge: the sparse layer's attention cannot run, so the model is not supported and the run says so instead of calling into nothing
    {
        const Trace broken = run_device(E / 2, false, w, f, rope, pack, ple, true);
        CHECK_MSG(!broken.ok, "a table without qsa_merge was taken for a supported one");
        std::printf("a table without qsa_merge: the forward is refused (%s)\n", broken.why.c_str());
    }
    const Fixture fx{w, f, rope, pack, ple};
    check_other_placements(fx, half);
    check_counts_on_device(fx, half);
    check_host_rows_zeroed(fx, half);
    check_reference_variants(w, rope, ex, half);
    return finish("forward_vulkan_test");
}
