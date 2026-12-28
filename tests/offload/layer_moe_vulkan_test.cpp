// tests/offload/layer_moe_vulkan_test.cpp - T6c: one gated-delta-net layer with a mixture-of-experts feed-forward, end to end on a Vulkan device
// (lavapipe in the host build), on a tiny layer of Qwen4-35B-A3B's shape (4 hyper-connection streams, 8 experts, top 2, one shared expert, the
// delta-net's key and value heads), against a reference in double, over three tokens so the delta-net's state and convolution history carry.
//
// The layer, in the order of the engine's (decode/layer.hpp:1-30, kernels/fused_gr.hpp, kernels/shared_expert.hpp):
//   GDN half:  hc_read -> RMS norm -> qkv, z (BF16 rows) and the alpha/beta gates -> gdn conv/SiLU/L2, the recurrence and its closing norm
//              -> out projection -> hc_write
//   MoE half:  hc_read -> RMS norm -> the router's BF16 rows -> MoeHandoff (the router op, the card's experts, the host's experts, the combine)
//              + the shared expert (silu(gate x) * up x, down, times sigmoid of a scalar), added once -> hc_write
// The FP8 matrices of both hyper-connection reads come out of a synthetic pack through the offload pack reader. The routed experts are MXFP8
// blobs; an STQ expert is a different ExpertFormat and a different pair of ops behind the same hand-off (the hook is HandoffConfig::fmt and the
// banked ops), nothing here changes for it.
//
// The reference does everything in double except the routed experts' rows, which are the engine's CPU expert pool (HostExperts, all experts in
// RAM) over the device's own normed row: the experts round their input to Q8_0, and a row that differs by one f32 ulp can round a value the other
// way, which is not the arithmetic under test (the experts have their own parity tests). Run three ways (every expert on the card, half of them,
// none) the layer's output is the same within kLayerTol, the half-and-half run really used both tiers, and each falsifier (the shared expert
// ungated, the MoE half's write using the delta-net half's injection, the delta-net's state not carried, the host's rows zeroed) is far away.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/offload/host_experts.hpp"
#include "basalt/offload/moe_handoff.hpp"
#include "basalt/offload/pack_reader.hpp"
#include "gdn_ref.hpp"
#include "mxfp8_blobs.hpp"
#include "stq_blobs.hpp"
#include "synthetic_pack.hpp"
#include "ref_helpers.hpp"
#include "tiny_model.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace off = basalt::offload;

namespace {

constexpr int N = 256, HC = 4, D = HC * N, LR = 32;                  // hidden size, streams, the stack, the hyper-connection rank
constexpr int S = 32, HK = 2, HV = 4, C = (2 * HK + HV) * S, VD = HV * S;   // the delta-net: head width, key heads, value heads, channels, value width
constexpr int E = 8, TOP = 2, FF = 128, TOKENS = 3;                  // experts, the router's k, the expert width, tokens through the layer
constexpr float kEps = 1e-6f;
constexpr tiny::HcDims kHcDims{N, HC, LR, (double) kEps};            // the hyper-connection's sizes (the steps themselves are tiny_model.hpp's)

// |got - ref| over the largest |ref| of the tensor: f32 through a 12-op chain (norms, BF16 rows summed in a tree, a recurrence, the experts)
// against double; the experts' rows are the CPU pool's arithmetic in both
constexpr double kLayerTol = 5e-6;
// with STQ-Trellis experts (argument "stq"): the experts' rows on the card are the device's chain (prep, rows, finish, SwiGLU, ...) against the CPU's (the parity test bounds it at 1e-5
// of the expert's own output); the three runs came out at 2.8e-7 of the layer's output, the delta-net half alone (no expert yet) at 2.0e-7, so 2e-6 is seven times the worst seen
constexpr double kLayerTolStq = 2e-6;
constexpr double kFalsifierFactor = 20;
bool g_stq = false;   // the routed experts are STQ-Trellis blobs, each at its own rate

using reftest::bf16_bits;
using reftest::bf16_span;
using reftest::bf16_value;
using reftest::e4m3_ref;
using reftest::upload_bytes;
// the reference's steps that the tiny model's reference shares (tiny_model.hpp): the norms, the hyper-connection's read and write, the router and the experts
using tiny::bf_matrix;
using tiny::bf_matvec;
using tiny::sigmoid;
using tiny::silu;
Span zeros(Device& d, size_t n, float fill = 0.0f) { return upload_floats(d, std::vector<float>(n, fill)); }
// ------------------------------------------------------------------------------------------------------------------------------ weights

struct Bf { std::vector<uint16_t> bits; };   // a BF16 matrix and its values
struct HcSet {
    std::vector<float> w_norm;
    std::vector<uint8_t> down_codes, up_codes;
    std::vector<uint16_t> down_scales, up_scales, w_inject;
    std::vector<uint8_t> down_codes_back, up_codes_back, down_scales_raw, up_scales_raw;   // as the pack reader returned them
};

struct Weights {
    HcSet hc[2];
    std::vector<float> gamma, dt, ssm_a, conv_w;
    std::vector<uint16_t> wqkv, wz, wa, wb, wout, wr, wsg, wsu, wsd, wsgate;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<int> types;   // STQ: the type of each expert's blob
};

Weights make_weights(const cpu::NativeFmt& f) {
    Weights w;
    tiny::make_hc_matrices(w.hc[0], 10, kHcDims, true);
    tiny::make_hc_matrices(w.hc[1], 20, kHcDims, true);
    w.gamma = random_floats(S, 0.5f, 1.5f, 33);
    w.dt = random_floats(HV, -1.0f, 1.0f, 34);
    w.ssm_a = random_floats(HV, -1.0f, -0.2f, 35);
    w.conv_w = random_floats((size_t) C * 4, -0.6f, 0.6f, 36);
    const float a = 2.0f / std::sqrt((float) N);
    w.wqkv = bf_matrix((size_t) C * N, a, 41);
    w.wz = bf_matrix((size_t) VD * N, a, 42);
    w.wa = bf_matrix((size_t) HV * N, a, 43);
    w.wb = bf_matrix((size_t) HV * N, a, 44);
    w.wout = bf_matrix((size_t) N * VD, 1.0f / std::sqrt((float) VD), 45);
    w.wr = bf_matrix((size_t) E * N, 1.0f / std::sqrt((float) N) * 2.0f, 46);
    w.wsg = bf_matrix((size_t) FF * N, 2.0f * a, 47);
    w.wsu = bf_matrix((size_t) FF * N, 2.0f * a, 48);
    w.wsd = bf_matrix((size_t) N * FF, 6.0f / std::sqrt((float) FF), 49);   // the shared expert is of the layer's size, not a rounding error
    w.wsgate = bf_matrix(N, a, 50);
    for (int x = 0; x < E; ++x) {
        if (g_stq) {
            w.types.push_back(stqblob::type_at(0, x));
            w.blobs.push_back(stqblob::make_blob(w.types.back(), N, FF, 900 + (uint32_t) x));
        } else {
            w.blobs.push_back(mxfp8::make_blob(f, 900 + (uint32_t) x));
        }
    }
    return w;
}

// the two hyper-connection sets through a synthetic pack and the offload reader: the codes and scales the device gets are what the reader's
// records cut out of the section
bool through_pack(const fs::path& dir, Weights& w) {
    using namespace synth;
    Spec spec;
    spec.hc = {{"blk.0.hc_attn_down.weight", (uint64_t) LR, (uint64_t) D}, {"blk.0.hc_attn_up.weight", (uint64_t) D, (uint64_t) LR},
               {"blk.0.hc_ffn_down.weight", (uint64_t) LR, (uint64_t) D}, {"blk.0.hc_ffn_up.weight", (uint64_t) D, (uint64_t) LR}};
    uint64_t total = 0;
    const std::vector<HcPlace> at = hc_layout(spec.hc, total);
    std::string data(total, '\0');
    for (int h = 0; h < 2; ++h) {
        const HcSet& s = w.hc[h];
        std::memcpy(&data[at[(size_t) (2 * h)].codes], s.down_codes.data(), s.down_codes.size());
        std::memcpy(&data[at[(size_t) (2 * h)].scales], s.down_scales.data(), s.down_scales.size() * 2);
        std::memcpy(&data[at[(size_t) (2 * h + 1)].codes], s.up_codes.data(), s.up_codes.size());
        std::memcpy(&data[at[(size_t) (2 * h + 1)].scales], s.up_scales.data(), s.up_scales.size() * 2);
    }
    spec.hc_data = data;
    Pack pack;
    std::string err;
    if (!open_spec(dir, spec, kTiny, pack, err, "layer.basalt")) {
        std::printf("FAIL: the pack of the hyper-connection matrices does not open: %s\n", err.c_str());
        ++g_fail;
        return false;
    }
    const off::PackSection* sec = pack.section("hc_fp8");
    for (const off::Fp8Matrix& m : pack.hc_fp8) {
        const int h = m.name.find("ffn") != std::string::npos ? 1 : 0;
        const bool down = m.name.find("down") != std::string::npos;
        std::vector<uint8_t>& codes = down ? w.hc[h].down_codes_back : w.hc[h].up_codes_back;
        std::vector<uint8_t>& scales = down ? w.hc[h].down_scales_raw : w.hc[h].up_scales_raw;
        std::string e;
        if (sec == nullptr || !off::read_span(sec->span, m.codes, m.rows * m.cols, codes, e) || !off::read_span(sec->span, m.scales, m.rows * 2, scales, e)) {
            std::printf("FAIL: read_span: %s\n", e.c_str());
            ++g_fail;
            return false;
        }
    }
    for (int h = 0; h < 2; ++h) CHECK(w.hc[h].down_codes_back == w.hc[h].down_codes && w.hc[h].up_codes_back == w.hc[h].up_codes);
    return true;
}

// ----------------------------------------------------------------------------------------------------------------------------- the reference

struct Variant {
    bool shared_ungated = false;     // the shared expert added without its sigmoid gate
    bool moe_uses_gdn_inject = false;// the MoE half's write with the delta-net half's injection
    bool reset_state = false;        // the delta-net's state and history not carried between tokens
};

using ExpertsFn = std::function<std::vector<float>(const std::vector<float>& xn2, const std::vector<int>& ids)>;   // [k][n] rows

struct RefState {
    std::vector<double> state;     // [S][HV][S]
    std::vector<double> hist;      // [C][3]
    RefState() : state((size_t) S * HV * S, 0.0), hist((size_t) C * 3, 0.0) {}
};

struct Mid { std::vector<double> after_gdn, xn2, out; std::vector<int> ids; std::vector<double> weights; };

/// The delta-net half of the layer: the read, the conv, the heads and the write.
void layer_ref_gdn(const Weights& w, RefState& st, std::vector<double>& R, std::vector<double>& mixed, std::vector<double>& inj0) {
    // ---- the delta-net half
    tiny::hc_read_ref(R, w.hc[0], kHcDims, mixed, &inj0);
    const std::vector<double>& xn = mixed;   // the read's output goes straight into the block (decode/layer_run.cpp: bb.mixed)
    const std::vector<double> qkv = bf_matvec(w.wqkv, xn, C, N), z = bf_matvec(w.wz, xn, VD, N);
    const std::vector<double> a = bf_matvec(w.wa, xn, HV, N), b = bf_matvec(w.wb, xn, HV, N);
    const tiny::GdnProjections p{qkv, z, a, b};
    const tiny::GdnWeights gw{w.gamma, w.dt, w.ssm_a, w.conv_w};
    const std::vector<double> y = tiny::gdn_half_ref(p, gw, st, GdnDims{S, HV, HK, kEps});
    tiny::hc_write_ref(R, bf_matvec(w.wout, y, N, VD), inj0, kHcDims);
}

/// The mixture-of-experts half of the layer: the router, the routed experts and the shared expert.
void layer_ref_moe(const Weights& w, std::vector<double>& R, const Variant& var, const ExpertsFn& experts, std::vector<double>& inj0,
                     std::vector<double>& mixed, std::vector<double>& inj1, Mid& mid) {
    // ---- the mixture-of-experts half
    tiny::hc_read_ref(R, w.hc[1], kHcDims, mixed, &inj1);
    const std::vector<double>& xn2 = mixed;
    mid.xn2 = xn2;
    const std::vector<double> logits = bf_matvec(w.wr, xn2, E, N);
    const tiny::Route route = tiny::route_ref(logits, TOP);
    mid.ids = route.ids;
    mid.weights = route.weights;
    std::vector<float> xf(xn2.begin(), xn2.end());
    const std::vector<float> rows = experts(xf, route.ids);   // [TOP][N]
    std::vector<double> block((size_t) N, 0.0);
    tiny::add_routed_experts(route.weights, rows, N, block);
    // the shared expert: silu(gate x) * up x, down, times sigmoid(scalar): added once, unweighted
    const std::vector<double> g1 = bf_matvec(w.wsg, xn2, FF, N), u1 = bf_matvec(w.wsu, xn2, FF, N);
    const double sg = var.shared_ungated ? 1.0 : sigmoid(bf_matvec(w.wsgate, xn2, 1, N)[0]);
    tiny::add_shared_expert(g1, u1, [&](const std::vector<double>& v, int rows, int K) { return bf_matvec(w.wsd, v, rows, K); }, N, FF, sg, block);
    mid.out = block;
    tiny::hc_write_ref(R, block, var.moe_uses_gdn_inject ? inj0 : inj1, kHcDims);
}

// one token through the layer: R (the stack, in and out)
Mid layer_ref(const Weights& w, RefState& st, std::vector<double>& R, const Variant& var, const ExpertsFn& experts) {
    Mid mid;
    if (var.reset_state) st = RefState();
    std::vector<double> mixed, inj0, inj1;
    layer_ref_gdn(w, st, R, mixed, inj0);
    mid.after_gdn = R;
    layer_ref_moe(w, R, var, experts, inj0, mixed, inj1, mid);
    return mid;
}

// ------------------------------------------------------------------------------------------------------------------------- the device

struct RunOut {
    bool ok = true;
    std::string why;
    std::vector<std::vector<float>> R, after_gdn, xn2, block;   // per token
    off::HandoffReport report;
};
// what one run of the layer is asked to do. `wrong_rate`, STQ only, a falsifier on where an expert's rate is read from: 0 the rates as written; 1 the host decodes every expert 8
// halfwords below its rate (a read inside the blob, so nothing runs off it); 2 the hand-off is given each expert's rate from the NEXT expert's line, a blob of another size, which it
// must refuse. `batch`: the layer's commands in batches (Device::set_batching): the hand-off's events, the host's rows and the card's experts must come out as they do one by one.
// `host_routing`: the host builds the routing tables (with every expert on the card the device routes, the default)
struct LayerCase {
    int card_slots = 0;
    bool zero_rows = false;
    int wrong_rate = 0;
    bool batch = false, host_routing = false;
};

struct HcDev { Span w_norm, dc, ds, uc, us, wi, scratch, mixed, inject; };

// one run of the layer on the device: the experts' homes, stream, handoff and host, the weights and the scratch on the card, then a token at a time
struct LayerRun {
    RunOut& out;
    VulkanDevice& dev;
    const OpTable& t;
    Queue& q;
    const Weights& w;
    const Weights& wl;   // the weights as the pack on disk holds them
    const cpu::NativeFmt& f;
    const std::vector<std::vector<float>>& inputs;
    Outcome o;
    std::unique_ptr<off::ExpertHomes> homes;
    std::unique_ptr<off::ExpertStream> stream;
    std::unique_ptr<off::MoeHandoff> handoff;
    std::unique_ptr<off::HostExperts> host;
    off::HostHooks hooks;
    std::vector<Span> all;   // everything to free
    Span gamma, dt, ssm_a, conv_w, wqkv, wz, wa, wb, wout, wr, wsg, wsu, wsd, wsgate;
    HcDev hcd[2];
    Span state, hist, R, qkv, z, hh, gate, beta, y, gout, logits, g1, u1, hsh, sh, sl, zero_n, shg;

    LayerRun(RunOut& result, VulkanDevice& d, const Weights& weights, const Weights& on_disk, const cpu::NativeFmt& fmt, const std::vector<std::vector<float>>& in)
        : out(result), dev(d), t(d.ops()), q(d.queue()), w(weights), wl(on_disk), f(fmt), inputs(in) {}

    void fail(const std::string& why) { out.ok = false; out.why = why; }
    Span keep(Span s) { all.push_back(s); return s; }

    bool open_experts(const LayerCase& c);
    void upload_weights();
    void alloc_scratch();
    Outcome hc_read(int h, Span mixed_out);
    Outcome hc_write(const Span& base, const Span& block, const Span& inject, const Span& dst, int n, int hc);
    void delta_half();
    void experts_half();
    void shared_expert(const Span& xn2);
    void token(int tok);
    void finish();
};

bool LayerRun::open_experts(const LayerCase& c) {
    off::Spec spec;
    spec.n_layers = 1;
    spec.n_expert = E;
    spec.card_slots = c.card_slots;
    spec.homes = off::ExpertHomes::plan(off::Budgets::all_in_ram(E, c.card_slots));
    for (int x = 0; x < E; ++x) spec.expert_bytes.push_back(w.blobs[(size_t) x].size());
    homes = std::make_unique<off::ExpertHomes>(spec);
    if (g_stq && c.card_slots > 1) CHECK_MSG(homes->classes(0).size() > 1, "the rates differ by expert, so the slots are of more than one capacity (%zu class)", homes->classes(0).size());
    stream = std::make_unique<off::ExpertStream>(dev, *homes);
    o = stream->open();
    if (!o.ok) { fail(o.why); return false; }
    for (int x = 0; x < E; ++x) std::memcpy(stream->ram_ptr(0, x), w.blobs[(size_t) x].data(), w.blobs[(size_t) x].size());
    if (!(o = stream->seed()).ok) { fail(o.why); return false; }
    std::vector<int> types = w.types, host_types = w.types;
    if (c.wrong_rate == 2 && !types.empty()) std::rotate(types.begin(), types.begin() + 1, types.end());
    if (c.wrong_rate == 1)
        for (int& ty : host_types) ty = stqblob::type_of(std::max(24, 24 + 2 * (ty - 192) - 8));
    off::HandoffConfig cfg;
    cfg.rows_max = 1;
    cfg.k = TOP;
    cfg.n_embd = N;
    cfg.n_ff = FF;
    cfg.n_expert = E;
    cfg.fmt = g_stq ? ExpertFormat::Stq : ExpertFormat::Mxfp8;
    cfg.blob_bytes = g_stq ? 0 : f.bytes;
    cfg.expert_types = types;
    cfg.zero_rows_for_test = c.zero_rows;
    cfg.device_routing = !c.host_routing;   // with every expert on the card the device routes (the default); host_routing makes the host build the tables, as every other run here does
    handoff = std::make_unique<off::MoeHandoff>(dev, *homes, *stream, cfg);
    if (!(o = handoff->open()).ok) { fail(o.why); return false; }
    off::HostExpertsSpec hs;
    hs.fmt = g_stq ? ExpertFormat::Stq : ExpertFormat::Mxfp8;
    hs.n_embd = N;
    hs.n_ff = FF;
    hs.n_expert = E;
    hs.expert_types = host_types;
    hs.rows_max = 1;
    hs.workers = 2;
    host = std::make_unique<off::HostExperts>(*stream, hs);
    if (!(o = host->open()).ok) { fail(o.why); return false; }
    hooks = host->hooks();
    return true;
}

// the weights on the device
void LayerRun::upload_weights() {
    gamma = keep(upload_floats(dev, w.gamma));
    dt = keep(upload_floats(dev, w.dt)), ssm_a = keep(upload_floats(dev, w.ssm_a)), conv_w = keep(upload_floats(dev, w.conv_w));
    wqkv = keep(bf16_span(dev, w.wqkv)), wz = keep(bf16_span(dev, w.wz)), wa = keep(bf16_span(dev, w.wa)), wb = keep(bf16_span(dev, w.wb)), wout = keep(bf16_span(dev, w.wout));
    wr = keep(bf16_span(dev, w.wr)), wsg = keep(bf16_span(dev, w.wsg)), wsu = keep(bf16_span(dev, w.wsu)), wsd = keep(bf16_span(dev, w.wsd)), wsgate = keep(bf16_span(dev, w.wsgate));
    for (int h = 0; h < 2; ++h) {
        const HcSet& s = wl.hc[h];
        hcd[h].w_norm = keep(upload_floats(dev, s.w_norm));
        hcd[h].dc = keep(upload_bytes(dev, s.down_codes_back));
        hcd[h].uc = keep(upload_bytes(dev, s.up_codes_back));
        hcd[h].ds = keep(upload_bytes(dev, s.down_scales_raw, Dtype::BF16, s.down_scales_raw.size() / 2));
        hcd[h].us = keep(upload_bytes(dev, s.up_scales_raw, Dtype::BF16, s.up_scales_raw.size() / 2));
        hcd[h].wi = keep(bf16_span(dev, s.w_inject));
        hcd[h].scratch = keep(zeros(dev, basalt::backend::hc_read_scratch_floats(N, HC, LR)));
        hcd[h].mixed = keep(zeros(dev, N));
        hcd[h].inject = keep(zeros(dev, HC));
    }
}

// state and scratch: each span and its size in floats
void LayerRun::alloc_scratch() {
    const std::pair<Span*, size_t> spans[] = {{&state, (size_t) S * HV * S}, {&hist, (size_t) C * 3}, {&R, D},  {&qkv, C},  {&z, VD},  {&hh, C},  {&gate, HV}, {&beta, HV},
                                              {&y, VD}, {&gout, N}, {&logits, E}, {&g1, FF}, {&u1, FF}, {&hsh, FF}, {&sh, N},  {&sl, 1},  {&zero_n, N}, {&shg, N}};
    for (const auto& [span, floats] : spans) *span = keep(zeros(dev, floats));
}

Outcome LayerRun::hc_read(int h, Span mixed_out) {
    basalt::backend::HcReadArgs a;
    const HcDev& d = hcd[h];
    a.R = R; a.w_norm = d.w_norm; a.down_codes = d.dc; a.down_scales = d.ds; a.up_codes = d.uc; a.up_scales = d.us; a.w_inject = d.wi;
    a.scratch = d.scratch; a.mixed = mixed_out; a.inject = d.inject; a.n_embd = N; a.hc = HC; a.hc_lr = LR; a.eps = kEps;
    return t.hc_read(dev, dev.queue(), a);
}

Outcome LayerRun::hc_write(const Span& base, const Span& block, const Span& inject, const Span& dst, int n, int hc) {
    basalt::backend::HcWriteArgs a;
    a.R = base; a.block_out = block; a.inject = inject; a.out = dst; a.n_embd = n; a.hc = hc;
    return t.hc_write(dev, dev.queue(), a);
}

// the delta-net half
void LayerRun::delta_half() {
    const Span& xn = hcd[0].mixed;   // the read's output goes straight into the block
    if (o.ok) o = hc_read(0, hcd[0].mixed);
    if (o.ok) o = t.matvec_bf16(dev, q, wqkv, xn, qkv, C, N);
    if (o.ok) o = t.matvec_bf16(dev, q, wz, xn, z, VD, N);
    if (o.ok) o = t.gdn_alpha_beta(dev, q, {.x = xn, .w_alpha = wa, .w_beta = wb, .dt = dt, .ssm_a = ssm_a, .gate = gate, .beta = beta, .rows = 1, .n_embd = N, .h_v = HV});
    if (o.ok) o = t.gdn_conv_silu_l2(dev, q, {.history = hist, .qkv = qkv, .conv_w = conv_w, .h = hh, .rows = 1, .channels = C, .head_dim = S, .l2_groups = 2 * HK, .eps = kEps});
    if (o.ok) o = t.gdn_step_norm(dev, q, {.state = state, .h = hh, .gate = gate, .beta = beta, .z = z, .gamma = gamma, .y = y, .rows = 1, .h_k = HK, .h_v = HV, .head_dim = S, .eps = kEps});
    if (o.ok) o = t.matvec_bf16(dev, q, wout, y, gout, N, VD);
    if (o.ok) o = hc_write(R, gout, hcd[0].inject, R, N, HC);
    if (o.ok) out.after_gdn.push_back(download_floats(dev, R));
}

// the shared expert, in the order of the engine's: gate, up, swiglu, down, then the scalar gate (2 sigmoid(x / 1) with the row halved first)
void LayerRun::shared_expert(const Span& xn2) {
    if (o.ok) o = t.matvec_bf16(dev, q, wsg, xn2, g1, FF, N);
    if (o.ok) o = t.matvec_bf16(dev, q, wsu, xn2, u1, FF, N);
    if (o.ok) o = t.swiglu(dev, q, g1, u1, hsh, FF);
    if (o.ok) o = t.matvec_bf16(dev, q, wsd, hsh, sh, N, FF);
    if (o.ok) o = t.matvec_bf16(dev, q, wsgate, xn2, sl, 1, N);
    if (o.ok) o = t.scale(dev, q, sh, 0.5f);   // exact: hc_write's 2 sigmoid(x) then gives sh * sigmoid(x)
    if (o.ok) o = hc_write(zero_n, sh, sl, shg, N, 1);
    if (o.ok) o = t.add(dev, q, shg, handoff->output());
    if (o.ok) out.block.push_back(download_floats(dev, shg));
    if (o.ok) o = hc_write(R, shg, hcd[1].inject, R, N, HC);
    if (o.ok) out.R.push_back(download_floats(dev, R));
}

// the mixture-of-experts half
void LayerRun::experts_half() {
    const Span& xn2 = hcd[1].mixed;
    if (o.ok) o = hc_read(1, hcd[1].mixed);
    if (o.ok) out.xn2.push_back(download_floats(dev, xn2));
    if (o.ok) o = t.matvec_bf16(dev, q, wr, xn2, logits, E, N);
    if (o.ok) o = handoff->begin(0, logits, xn2, 1);
    if (o.ok) o = handoff->serve(0, hooks);
    if (o.ok) o = handoff->finish();
    shared_expert(xn2);
}

void LayerRun::token(int tok) {
    o = dev.upload(R.buf, 0, inputs[(size_t) tok].data(), (size_t) D * 4, q);
    delta_half();
    experts_half();
    if (!o.ok) fail("token " + std::to_string(tok) + ": " + o.why);
}

void LayerRun::finish() {
    out.report = handoff->report();
    (void) dev.sync();
    for (Span& s : all) dev.free(s.buf);
}

RunOut run_layer(const LayerCase& c, const Weights& w, const cpu::NativeFmt& f, const std::vector<std::vector<float>>& inputs, const fs::path& dir) {
    RunOut out;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    if (c.batch) {   // the layer's commands in batches (Device::set_batching): the hand-off's events, the host's rows and the card's experts must come out as they do one by one
        const Outcome bo = dev.set_batching(true);
        if (!bo.ok) { out.ok = false; out.why = bo.why; return out; }
    }
    const OpTable& t = dev.ops();
    if (!op_present(dev, t.hc_read && t.hc_write && t.matvec_bf16 && t.rms_norm_rows && t.gdn_alpha_beta && t.gdn_conv_silu_l2 && t.gdn_step_norm && t.swiglu && t.scale && t.add,
                    "the ops of the layer")) {
        out.ok = false;
        return out;
    }
    Weights wl = w;
    if (!through_pack(dir, wl)) { out.ok = false; return out; }
    {
        LayerRun run(out, dev, w, wl, f, inputs);
        if (!run.open_experts(c)) return out;
        run.upload_weights();
        run.alloc_scratch();
        for (int tok = 0; tok < TOKENS && out.ok; ++tok) run.token(tok);
        run.finish();
    }
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    return out;
}

// the engine's CPU expert pool over the device's own normed row, every expert in RAM: the routed rows of the reference
struct RefExperts {
    Env env;
    std::unique_ptr<off::ExpertHomes> homes;
    std::unique_ptr<off::ExpertStream> stream;
    std::unique_ptr<off::HostExperts> host;
    off::HostHooks hooks;
    bool ok = false;
    RefExperts(const Weights& w, const cpu::NativeFmt&) {   // the blobs say their own sizes
        open_or_skip(env);
        off::Spec spec;
        spec.n_layers = 1;
        spec.n_expert = E;
        spec.card_slots = 0;
        spec.homes = off::ExpertHomes::plan(off::Budgets::all_in_ram(E, 0));
        for (int x = 0; x < E; ++x) spec.expert_bytes.push_back(w.blobs[(size_t) x].size());
        homes = std::make_unique<off::ExpertHomes>(spec);
        stream = std::make_unique<off::ExpertStream>(*env.dev, *homes);
        if (!stream->open().ok) return;
        for (int x = 0; x < E; ++x) std::memcpy(stream->ram_ptr(0, x), w.blobs[(size_t) x].data(), w.blobs[(size_t) x].size());
        if (!stream->seed().ok) return;
        off::HostExpertsSpec hs;
        hs.fmt = g_stq ? ExpertFormat::Stq : ExpertFormat::Mxfp8;
        hs.n_expert = E;
        hs.expert_types = w.types;
        hs.n_embd = N;
        hs.n_ff = FF;
        hs.rows_max = 1;
        hs.workers = 2;
        host = std::make_unique<off::HostExperts>(*stream, hs);
        if (!host->open().ok) return;
        hooks = host->hooks();
        ok = true;
    }
    ~RefExperts() {
        host.reset();
        stream.reset();
        homes.reset();
    }
    std::vector<float> rows(const std::vector<float>& x, const std::vector<int>& ids) {
        std::vector<float> rounded(x.size());
        if (hooks.quantise) hooks.quantise(1, x.data(), rounded.data());
        else rounded = x;
        std::vector<off::HostPair> pairs;
        for (size_t j = 0; j < ids.size(); ++j) pairs.push_back({(int) j, 0, ids[j]});
        std::vector<float> out(ids.size() * (size_t) N, 0.0f);
        const Outcome o = hooks.compute(0, pairs, rounded.data(), out.data());
        if (!o.ok) { std::printf("FAIL: the reference experts: %s\n", o.why.c_str()); ++g_fail; }
        return out;
    }
};

// The layer's rows against the reference's: a row that is short or long is not the row, and the metric says so (as worst_rel does).
double rel_err_rows(const std::vector<float>& got, const std::vector<double>& ref) {
    if (got.size() != ref.size()) return INFINITY;
    double scale = 1e-30, worst = 0;
    for (double r : ref) scale = std::max(scale, std::fabs(r));
    for (size_t i = 0; i < ref.size() && i < got.size(); ++i) worst = std::max(worst, std::fabs((double) got[i] - ref[i]) / scale);
    return worst;
}
double rel_err_rows(const std::vector<float>& got, const std::vector<float>& ref) { return rel_err_rows(got, std::vector<double>(ref.begin(), ref.end())); }

// The layer reference's metric: a row that is short or long is not the row, and the case that compares them refuses it (as the tolerance below is a number the metric is above).
void metric_lengths() {
    const std::vector<float> one{1.0f}, two{1.0f, 2.0f};
    const std::vector<double> ref{1.0, 2.0};
    const double tol = 1e-5;
    CHECK_MSG(rel_err_rows(two, ref) <= tol, "the same rows are not within the tolerance");
    CHECK_MSG(!(rel_err_rows(one, ref) <= tol), "a row shorter than the reference's was taken for it");
    CHECK_MSG(!(rel_err_rows(two, one) <= tol), "a row longer than the reference's was taken for it");
}

}  // namespace

/// What the layer's cases share: the weights, the inputs, the directory and the tolerance.
struct LayerBase {
    const Weights& w;
    cpu::NativeFmt& f;
    const std::vector<std::vector<float>>& inputs;
    const std::string& dir_path;
    double tol = 0.0;
    bool g_stq = false;
};

/// The reference's rows: after the delta-net half, the MoE half's normed row and the output.
struct LayerRefs {
    std::vector<std::vector<double>> gdn, xn2, R;
};

/// The reference of the layer: the CPU's own rows, over the device's normed row.
using LayerReference = std::function<void(const Variant&, std::vector<std::vector<double>>&, std::vector<std::vector<double>>&,
                                           std::vector<std::vector<double>>&)>;

/// The same rows, bit for bit: two runs' outputs compared row by row.
static bool same_rows(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].size() != b[i].size() || std::memcmp(a[i].data(), b[i].data(), a[i].size() * 4) != 0) return false;
    return true;
}

/// Every expert on the card, routed by the host and by the device: the same bits.
static void case_routing(const LayerBase& ctx, const RunOut& all) {
    const RunOut host = run_layer({.card_slots = E, .host_routing = true}, ctx.w, ctx.f, ctx.inputs, ctx.dir_path);
    const RunOut host_b = run_layer({.card_slots = E, .batch = true, .host_routing = true}, ctx.w, ctx.f, ctx.inputs, ctx.dir_path);
    const RunOut dev_b = run_layer({.card_slots = E, .batch = true}, ctx.w, ctx.f, ctx.inputs, ctx.dir_path);
    CHECK_MSG(host.ok && host_b.ok && dev_b.ok, "host-routed %s | %s, device-routed batched %s", host.why.c_str(), host_b.why.c_str(), dev_b.why.c_str());
    if (host.ok && host_b.ok && dev_b.ok) {
        const bool eq1 = same_rows(all.R, host.R) && same_rows(all.block, host.block),
                   eq2 = same_rows(dev_b.R, host.R) && same_rows(dev_b.block, host.block) && same_rows(host_b.R, host.R);
        std::printf("every expert on the card, routed on the device against by the host: the layer's output is %s, bit for bit (unbatched), and %s (batched)\n", eq1 ? "the same" : "NOT the same",
                    eq2 ? "the same" : "NOT the same");
        CHECK(eq1 && eq2);
        CHECK(all.report.host_pairs == 0 && all.report.card_pairs == TOKENS * TOP);
    }
}

/// The same three runs with the commands gathered into batches: every value of every token, the stack, the half's outputs and the block, the same bits.
static void case_batched(const LayerBase& ctx, const RunOut& all, const RunOut& half, const RunOut& none) {
    const RunOut* ref[3] = {&all, &half, &none};
    const int slots[3] = {E, E / 2, 0};
    const char* names[3] = {"every expert on the card", "half of them", "none"};
    for (int i = 0; i < 3; ++i) {
        const RunOut b = run_layer({.card_slots = slots[i], .batch = true}, ctx.w, ctx.f, ctx.inputs, ctx.dir_path);
        CHECK_MSG(b.ok, "batched, %s: %s", names[i], b.why.c_str());
        if (!b.ok) continue;
        const bool eq = same_rows(b.R, ref[i]->R) && same_rows(b.after_gdn, ref[i]->after_gdn) && same_rows(b.xn2, ref[i]->xn2) && same_rows(b.block, ref[i]->block);
        std::printf("commands in batches, %s: the layer's output is %s the one-by-one run's, bit for bit\n", names[i], eq ? "the same as" : "NOT the same as");
        CHECK(eq);
        CHECK(b.report.card_pairs == ref[i]->report.card_pairs && b.report.host_pairs == ref[i]->report.host_pairs);
    }
}

/// The layer against the reference: the delta-net half, the MoE half's normed row and the output.
static void case_reference(const LayerBase& ctx, const RunOut& all, const RunOut& half, const RunOut& none, const LayerRefs& refs) {
    double worst_gdn = 0, worst_xn2 = 0, worst_all = 0, worst_half = 0, worst_none = 0;
    for (int t = 0; t < TOKENS; ++t) {
        worst_gdn = std::max(worst_gdn, rel_err_rows(all.after_gdn[(size_t) t], refs.gdn[(size_t) t]));
        worst_xn2 = std::max(worst_xn2, rel_err_rows(all.xn2[(size_t) t], refs.xn2[(size_t) t]));
        worst_all = std::max(worst_all, rel_err_rows(all.R[(size_t) t], refs.R[(size_t) t]));
        worst_half = std::max(worst_half, rel_err_rows(half.R[(size_t) t], refs.R[(size_t) t]));
        worst_none = std::max(worst_none, rel_err_rows(none.R[(size_t) t], refs.R[(size_t) t]));
    }
    std::printf("T6c layer (%s experts) over %d tokens, worst |got - ref| / max|ref| (tolerance %.0e): after the delta-net half %.3g, the MoE half's normed row %.3g, "
            "output with every expert on the card %.3g, half off the card %.3g, none on the card %.3g\n",
            ctx.g_stq ? "STQ-Trellis, a rate each" : "MXFP8", TOKENS, ctx.tol, worst_gdn, worst_xn2, worst_all, worst_half, worst_none);
    CHECK(worst_gdn <= kLayerTol && worst_xn2 <= kLayerTol);
    CHECK(worst_all <= ctx.tol && worst_half <= ctx.tol && worst_none <= ctx.tol);
    // the layer did something: the stack moved far beyond the tolerance, and the routed experts mattered
    double moved = 0;
    for (size_t i = 0; i < refs.R[0].size(); ++i) moved = std::max(moved, std::fabs(refs.R[0][i] - (double) ctx.inputs[0][i]));
    CHECK(moved > 0.1);
    std::printf("half the experts off the card: %lld pairs on the card, %lld through the host; host wait for the router per layer: mean %.0f us\n",
            (long long) half.report.card_pairs, (long long) half.report.host_pairs, half.report.wait_us_mean());
}

/// The falsifiers: each a wrong layer the device must not match.
static void case_falsifiers(const LayerBase& ctx, const RunOut& half, const std::vector<std::vector<double>>& ref_R, const LayerReference& reference) {
    struct Wrong { const char* what; Variant v; };
    Variant a, b, c;
    a.shared_ungated = true;
    b.moe_uses_gdn_inject = true;
    c.reset_state = true;
    for (const Wrong& wr : {Wrong{"the shared expert ungated", a}, Wrong{"the MoE half's write with the delta-net half's injection", b}, Wrong{"the delta-net's state not carried", c}}) {
        std::vector<std::vector<double>> g2, x2, R2;
        reference(wr.v, g2, x2, R2);
        double d = 0;
        for (int t = 0; t < TOKENS; ++t) d = std::max(d, rel_err_rows(half.R[(size_t) t], R2[(size_t) t]));
        std::printf("falsifier, %s: %.3g away (needs more than %.3g)\n", wr.what, d, kFalsifierFactor * ctx.tol);
        CHECK_MSG(d > kFalsifierFactor * ctx.tol, "%s is only %.3g from the device", wr.what, d);
    }
    // the host's rows zeroed after they were written: the half-on-card layer loses the host's pairs
    {
        const RunOut z = run_layer({.card_slots = E / 2, .zero_rows = true}, ctx.w, ctx.f, ctx.inputs, ctx.dir_path);
        CHECK(z.ok);
        double d = 0;
        for (int t = 0; z.ok && t < TOKENS; ++t) d = std::max(d, rel_err_rows(z.R[(size_t) t], ref_R[(size_t) t]));
        std::printf("falsifier, the host's rows zeroed: %.3g away\n", d);
        CHECK(d > kFalsifierFactor * ctx.tol);
    }
    if (ctx.g_stq) {
        // an expert's rate read from the wrong line: the host decoding every expert 8 halfwords below its rate gives other rows (nothing is on the card, so every pair is the host's)
        const RunOut low = run_layer({.card_slots = 0, .wrong_rate = 1}, ctx.w, ctx.f, ctx.inputs, ctx.dir_path);
        CHECK_MSG(low.ok, "the host at lower rates: %s", low.why.c_str());
        double d = 0;
        for (int t = 0; low.ok && t < TOKENS; ++t) d = std::max(d, rel_err_rows(low.R[(size_t) t], ref_R[(size_t) t]));
        std::printf("falsifier, every expert's rate read 8 halfwords low by the host: %.3g away (needs more than %.3g)\n", d, kFalsifierFactor * ctx.tol);
        CHECK(d > kFalsifierFactor * ctx.tol);
        // the hand-off given each expert's type from the next expert's line: those blobs are other sizes, and it refuses, naming the expert, instead of reading a wrong blob
        const RunOut bad = run_layer({.card_slots = E, .wrong_rate = 2}, ctx.w, ctx.f, ctx.inputs, ctx.dir_path);
        std::printf("falsifier, the hand-off given the next expert's type: %s\n", bad.ok ? "ran" : bad.why.c_str());
        CHECK(!bad.ok && bad.why.find("expert") != std::string::npos && bad.why.find("bytes") != std::string::npos);
    }
}

int main(int argc, char** argv) {
    g_stq = argc > 1 && std::string(argv[1]) == "stq";
    metric_lengths();
    {   // the contract is bits that need a fused fma: a device that computes fma as two roundings is a skip with its reason
        Env probe_env;
        open_or_skip(probe_env);
        skip_without_fused_fma(*probe_env.dev);
    }
    const double tol = g_stq ? kLayerTolStq : kLayerTol;
    cpu::NativeFmt f;
    std::string err;
    if (!g_stq) {
        if (!cpu::native_fmt(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, N, FF, f, err, 0.0f)) {
            std::printf("FAIL native_fmt: %s\n", err.c_str());
            return 1;
        }
        CHECK(f.bytes % 256 == 0);
    }
    const Weights w = make_weights(f);
    std::vector<std::vector<float>> inputs;
    for (int t = 0; t < TOKENS; ++t) inputs.push_back(random_floats(D, -1.5f, 1.5f, 70 + (uint32_t) t));
    synth::TempDir dir;

    const RunOut all = run_layer({.card_slots = E}, w, f, inputs, dir.path);
    const RunOut half = run_layer({.card_slots = E / 2}, w, f, inputs, dir.path);
    const RunOut none = run_layer({.card_slots = 0}, w, f, inputs, dir.path);
    CHECK_MSG(all.ok && half.ok && none.ok, "the layer: %s | %s | %s", all.why.c_str(), half.why.c_str(), none.why.c_str());
    if (!(all.ok && half.ok && none.ok)) return finish("layer_moe_vulkan_test");
    CHECK(all.report.host_pairs == 0 && all.report.card_pairs == TOKENS * TOP);
    CHECK_MSG(half.report.card_pairs > 0 && half.report.host_pairs > 0, "half the experts off the card: %lld on, %lld off", (long long) half.report.card_pairs,
              (long long) half.report.host_pairs);
    CHECK(none.report.card_pairs == 0 && none.report.host_pairs == TOKENS * TOP);
    const LayerBase ctx{w, f, inputs, dir.path, tol, g_stq};
    case_routing(ctx, all);
    case_batched(ctx, all, half, none);

    // the reference, with the routed rows from the CPU pool over the device's own normed row (run `all`'s)
    RefExperts ref_experts(w, f);
    CHECK(ref_experts.ok);
    if (!ref_experts.ok) return finish("layer_moe_vulkan_test");
    int token = 0;
    const ExpertsFn experts = [&](const std::vector<float>& xn2, const std::vector<int>& ids) {
        // the device's row for this token, so a Q8_0 rounding boundary cannot fall differently; a variant that changes the row asks for its own
        const std::vector<float>& dev_row = all.xn2[(size_t) token];
        return ref_experts.rows(rel_err_rows(xn2, dev_row) < 1e-5 ? dev_row : xn2, ids);
    };
    const auto reference = [&](const Variant& var, std::vector<std::vector<double>>& after_gdn, std::vector<std::vector<double>>& xn2s,
                               std::vector<std::vector<double>>& stacks) {
        RefState st;
        after_gdn.clear(); xn2s.clear(); stacks.clear();
        for (token = 0; token < TOKENS; ++token) {
            std::vector<double> R(inputs[(size_t) token].begin(), inputs[(size_t) token].end());
            const Mid mid = layer_ref(w, st, R, var, experts);
            after_gdn.push_back(mid.after_gdn);
            xn2s.push_back(mid.xn2);
            stacks.push_back(R);
        }
    };
    std::vector<std::vector<double>> ref_gdn, ref_xn2, ref_R;
    reference(Variant{}, ref_gdn, ref_xn2, ref_R);

    const LayerRefs refs{ref_gdn, ref_xn2, ref_R};
    case_reference(ctx, all, half, none, refs);
    case_falsifiers(ctx, half, ref_R, reference);
    return finish("layer_moe_vulkan_test");
}