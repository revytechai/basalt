// src/offload/moe_handoff.cpp - the router -> host -> combine protocol (see moe_handoff.hpp).
#include "basalt/offload/moe_handoff.hpp"

#include "basalt/backend/stq_types.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"  // the PAIR1 sizes: inline arithmetic on a type id, nothing of the CPU kernels is linked
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace basalt::offload {

using backend::Buffer;
using backend::Dtype;
using backend::Outcome;
using backend::Span;

namespace {
// the value rounded through IEEE half (round to nearest even), as a float
float through_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = x & 0x80000000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return f;
    if (exp >= 31) { const uint32_t inf = sign | 0x7F800000u; float r; std::memcpy(&r, &inf, 4); return r; }
    if (exp <= 0) {   // a half subnormal or zero
        if (exp < -10) { const uint32_t z = sign; float r; std::memcpy(&r, &z, 4); return r; }
        man |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        uint32_t h = man >> shift;
        const uint32_t rest = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rest > half || (rest == half && (h & 1))) ++h;
        const float v = (float) h * 5.9604644775390625e-8f;
        return sign ? -v : v;
    }
    uint32_t h = ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rest = man & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1))) ++h;
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e >= 31) { const uint32_t inf = sign | 0x7F800000u; float r; std::memcpy(&r, &inf, 4); return r; }
    const uint32_t bits = sign | ((e + 112u) << 23) | (m << 13);
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
}

Outcome named(const char* step, const Outcome& o) { return o.ok ? o : Outcome{false, std::string(step) + ": " + o.why}; }

namespace kcpu = basalt::kernels::cpu;
constexpr int kStqBlock = 128;   // the Hadamard block: n_embd and n_ff are whole blocks

uint64_t stq_matrix_bytes(int type, int n_in, int n_out) { return kcpu::stq_pair_matrix_bytes(type, n_in, n_out); }
/// A PAIR1 expert's blob at `type`: [gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d].
uint64_t stq_blob_bytes(int type, int n_embd, int n_ff) {
    return 2 * stq_matrix_bytes(type, n_embd, n_ff) + stq_matrix_bytes(type, n_ff, n_embd) + kcpu::stq_pair_vec_bytes(n_embd, n_ff);
}
}  // namespace

// the sizes open_host_buffers, open_device_buffers and open_device_routing allocate; model_vulkan_test (chunks) holds them against what a device gave out
HandoffBytes handoff_bytes(int rows, int k, int n_embd, int n_ff, int n_expert, bool stq, bool coded) {
    constexpr uint64_t kWord = 4;   // an f32 or an i32
    const uint64_t T = (uint64_t) rows, P = T * (uint64_t) k, H = (uint64_t) n_embd, F = (uint64_t) n_ff;
    const uint64_t rows_x = T * H * kWord, pairs_x = P * H * kWord, pairs_h = P * F * kWord, ids = P * kWord;
    HandoffBytes b;
    b.host = 2 * ids + rows_x + rows_x + 6 * ids + pairs_x + (uint64_t) n_expert * 2 * kWord;                                      // H_in, the rounded rows, H_plan, H_out, the table
    b.device = 3 * pairs_x + 2 * pairs_h + 2 * rows_x + (uint64_t) backend::moe_plan_ints((int) P) * kWord;                         // gathered, expert rows, parts; hidden twice; output, rounded rows; the plan
    b.largest = std::max(pairs_x, 2 * ids + rows_x);
    if (stq) {
        const uint64_t blocks_h = P * (H / kStqBlock) * kWord, blocks_f = P * (F / kStqBlock) * kWord;
        b.device += 4 * pairs_x + 4 * blocks_h + 5 * pairs_h + blocks_f;   // the gate's and the up's codes and scales, one by one and batched; their rows, both ways; the down input's codes and scales
        b.largest = std::max(b.largest, 2 * pairs_x);
    }
    if (coded) b.device += (P + (uint64_t) backend::kMoeCodePadRows) * (H + F) * 2 + P * (H + F) / 32 * kWord;   // the codes, two bytes a value, and a scale for 32 values
    return b;
}

MoeHandoff::MoeHandoff(backend::Device& dev, ExpertHomes& homes, ExpertStream& stream, const HandoffConfig& cfg) : dev_(dev), homes_(homes), stream_(stream), cfg_(cfg) {}

MoeHandoff::~MoeHandoff() { close(); }

Outcome MoeHandoff::make_shared(uint64_t bytes, Shared& s, const char* what) {
    if (Outcome o = dev_.alloc_host(std::max<uint64_t>(bytes, 4), s.host); !o.ok) return {false, std::string(what) + ": " + o.why};
    if (Outcome o = dev_.host_as_buffer(s.host, s.view); !o.ok) return {false, std::string(what) + ": " + o.why};
    return {};
}

Span MoeHandoff::f32(const Shared& s, uint64_t byte_off, uint64_t count) const { return Span{s.view, byte_off / 4, count, Dtype::F32}; }

// the configuration against the homes: the ring holds the pairs, every slot holds a blob (or every expert's STQ rate makes the blob the homes hold)
Outcome MoeHandoff::open_check(bool stq, int pairs_max) {
    if (cfg_.rows_max < 1 || cfg_.k < 1 || pairs_max > kHandoffMaxPairs)
        return {false, "handoff: rows_max * k is " + std::to_string(pairs_max) + ", the ring holds " + std::to_string(kHandoffMaxPairs) + " pairs"};
    if (!stq) {
        for (int l = 0; l < homes_.n_layers(); ++l)
            for (int s = 0; s < homes_.card_slots(); ++s)
                if (homes_.slot_cap(l, s) < cfg_.blob_bytes)
                    return {false, "handoff: slot " + std::to_string(s) + " of layer " + std::to_string(l) + " holds " + std::to_string(homes_.slot_cap(l, s)) +
                                       " bytes, less than one blob of " + std::to_string(cfg_.blob_bytes)};
    } else {
        // every expert at its own rate: the type of each must make the bytes of the blob the homes hold (a rate read from the wrong line is another size, refused here, not decoded)
        if (cfg_.n_embd <= 0 || cfg_.n_ff <= 0 || cfg_.n_embd % kStqBlock != 0 || cfg_.n_ff % kStqBlock != 0)
            return {false, "handoff: STQ experts need n_embd and n_ff in whole blocks of " + std::to_string(kStqBlock)};
        if (cfg_.expert_types.size() != (size_t) homes_.n_layers() * (size_t) cfg_.n_expert)
            return {false, "handoff: STQ experts need a type for each of the " + std::to_string((size_t) homes_.n_layers() * (size_t) cfg_.n_expert) + " experts, " +
                               std::to_string(cfg_.expert_types.size()) + " given"};
        for (int l = 0; l < homes_.n_layers(); ++l)
            for (int e = 0; e < cfg_.n_expert; ++e) {
                const int t = cfg_.expert_types[(size_t) l * (size_t) cfg_.n_expert + (size_t) e];
                const std::string who = "layer " + std::to_string(l) + " expert " + std::to_string(e);
                if (!backend::stq_type_read(t)) return {false, "handoff: " + who + " is type " + std::to_string(t) + ", not an STQ-Trellis PAIR1 rate the backend reads (192 to 212)"};
                const uint64_t want = stq_blob_bytes(t, cfg_.n_embd, cfg_.n_ff), have = homes_.blob_bytes(l, e);
                if (have != want)
                    return {false, "handoff: " + who + " is type " + std::to_string(t) + ", which makes a blob of " + std::to_string(want) + " bytes, and the homes hold " +
                                       std::to_string(have) + " bytes for it (the rate must be the one the blob was written at)"};
            }
    }
    return {};
}

// The coded experts take NVFP4 blobs, grouped pairs and the engine's own rounding, and nothing else: another request is refused, it never runs the plain kernels in silence
Outcome MoeHandoff::open_check_coded() {
    const char* why = nullptr;
    if (cfg_.fmt != backend::ExpertFormat::Nvfp4) why = "they read NVFP4 experts only";
    else if (!cfg_.group_experts) why = "they need the pairs grouped by expert (group_experts)";
    else if (cfg_.act_f16) why = "they round the activations themselves (act_f16 is off with them)";
    else if (dev_.ops().moe_experts == nullptr) why = "this backend has no moe_experts";
    return why == nullptr ? Outcome{} : Outcome{false, std::string("handoff: the device's kernel plan runs the coded experts: ") + why};
}

// the host buffers the router, the plan and the host's experts share with the device
Outcome MoeHandoff::open_host_buffers(int pairs_max) {
    const uint64_t pb = (uint64_t) pairs_max * 4, xb = (uint64_t) cfg_.rows_max * cfg_.n_embd * 4;
    ids_off_ = 0;
    wts_off_ = pb;
    x_off_ = 2 * pb;
    if (Outcome o = make_shared(2 * pb + xb, hin_, "H_in"); !o.ok) return o;
    if (Outcome o = make_shared(xb, hxq_, "rounded rows"); !o.ok) return o;
    // H_plan: the card's experts, one an entry (pairs_max ints), then the groups of the grouped form (a first pair and a count each, at most pairs_max groups) and each pair's
    // (activation row, output row) and each pair's STQ type: 1 + 2 + 2 + 1 pairs_max ints
    if (Outcome o = make_shared(6 * pb, hplan_, "H_plan"); !o.ok) return o;
    if (Outcome o = make_shared((uint64_t) pairs_max * cfg_.n_embd * 4, hout_, "H_out"); !o.ok) return o;
    if (Outcome o = make_shared((uint64_t) cfg_.n_expert * 2 * 4, htab_, "expert table"); !o.ok) return o;
    return {};
}

// the device's buffers: the gathered, hidden and result rows, and for STQ each pair's scratch
Outcome MoeHandoff::open_device_buffers(bool stq, int pairs_max) {
    const uint64_t xb = (uint64_t) cfg_.rows_max * cfg_.n_embd * 4;
    const uint64_t pe = (uint64_t) pairs_max * cfg_.n_embd * 4;
    if (Outcome o = dev_.alloc(pe, false, xp_); !o.ok) return named("gathered rows", o);
    if (Outcome o = dev_.alloc((uint64_t) pairs_max * cfg_.n_ff * 4, false, hh_); !o.ok) return named("hidden rows", o);
    if (Outcome o = dev_.alloc((uint64_t) pairs_max * cfg_.n_ff * 4, false, hq_); !o.ok) return named("rounded hidden rows", o);
    if (Outcome o = dev_.alloc(pe, false, yy_); !o.ok) return named("expert rows", o);
    if (Outcome o = dev_.alloc(pe, false, parts_); !o.ok) return named("parts", o);
    if (Outcome o = dev_.alloc(xb, false, out_); !o.ok) return named("output", o);
    if (stq) {
        const uint64_t P = (uint64_t) pairs_max, H = (uint64_t) cfg_.n_embd, F = (uint64_t) cfg_.n_ff;
        const struct { Buffer* b; uint64_t bytes; const char* what; } scratch[] = {
            {&sq_qg_, P * H * 4, "gate input codes"},           {&sq_dg_, P * (H / kStqBlock) * 4, "gate input scales"}, {&sq_qu_, P * H * 4, "up input codes"},
            {&sq_du_, P * (H / kStqBlock) * 4, "up input scales"}, {&sq_g_, P * F * 4, "gate rows"},                     {&sq_u_, P * F * 4, "up rows"},
            {&sq_qd_, P * F * 4, "down input codes"},           {&sq_dd_, P * (F / kStqBlock) * 4, "down input scales"},
            {&sq_qgu_, 2 * P * H * 4, "batched gate and up input codes"}, {&sq_dgu_, 2 * P * (H / kStqBlock) * 4, "batched gate and up input scales"},
            {&sq_gu_, 2 * P * F * 4, "batched gate and up rows"}};
        for (const auto& s : scratch)
            if (Outcome o = dev_.alloc(s.bytes, false, *s.b); !o.ok) return named(s.what, o);
    }
    if (coded_) {
        const uint64_t P = (uint64_t) pairs_max, H = (uint64_t) cfg_.n_embd, F = (uint64_t) cfg_.n_ff, padded = P + (uint64_t) backend::kMoeCodePadRows;
        const struct { Buffer* b; uint64_t bytes; const char* what; } scratch[] = {
            {&codes_x_, padded * H * 2, "row codes"}, {&scales_x_, P * H / 32 * 4, "row scales"}, {&codes_h_, padded * F * 2, "hidden row codes"}, {&scales_h_, P * F / 32 * 4, "hidden row scales"}};
        for (const auto& s : scratch)
            if (Outcome o = dev_.alloc(s.bytes, false, *s.b); !o.ok) return named(s.what, o);
    }
    out_span_ = Span{out_, 0, (uint64_t) cfg_.rows_max * cfg_.n_embd, Dtype::F32};
    return {};
}

// routing on the device: decided once, and the layers' tables built once
// ROUTING ON THE DEVICE needs every expert of every layer on the card for good (no pair is the host's, nothing moves), the ops, and none of the test hooks that bend the host's plan
bool MoeHandoff::device_routing_possible(bool stq, int pairs_max) const {
    const backend::OpTable& ops = dev_.ops();
    const bool ops_ok = ops.moe_plan && ops.moe_route && ops.moe_combine &&
                        (stq ? ops.stq_experts != nullptr : (ops.moe_gate_up_banked && ops.moe_down_banked && ops.quantize_q8_0));
    return cfg_.device_routing && ops_ok && pairs_max <= kHandoffMaxPairs /* the device plan's bound */ && homes_.card_slots() >= cfg_.n_expert && cfg_.group_experts && (!stq || cfg_.batch_experts) && !cfg_.act_f16 && !cfg_.wrong_group_for_test &&
                 !cfg_.wrong_rate_for_test && !cfg_.never_fire_for_test && !cfg_.zero_rows_for_test;
}

// one layer's table of where each expert's blob is (and, for STQ, each expert's rate), built once: every expert is on the card
Outcome MoeHandoff::build_layer_table(int l, bool stq, const std::vector<int32_t>& every) {
        Lookup lk;
        if (!homes_.lookup(l, every.data(), cfg_.n_expert, lk)) return {false, "handoff: the homes refused the lookup of layer " + std::to_string(l) + "'s experts"};
        if (Outcome o = make_shared((uint64_t) cfg_.n_expert * 2 * 4, dtab_[(size_t) l], "layer expert table"); !o.ok) return o;
        int32_t* tab = static_cast<int32_t*>(dtab_[(size_t) l].host.ptr);
        for (const Lookup::Hit& h : lk.hits) {
            if (h.at.where != Where::Card) return {false, "handoff: expert " + std::to_string(h.expert) + " of layer " + std::to_string(l) + " is not on the card, with every slot given"};
            tab[2 * h.expert] = (int32_t) stream_.slot_bank(l, h.at.index);
            tab[2 * h.expert + 1] = (int32_t) stream_.slot_offset(l, h.at.index);
        }
        if (stq) {
            std::vector<int32_t> ty((size_t) cfg_.n_expert);
            for (int e = 0; e < cfg_.n_expert; ++e) ty[(size_t) e] = cfg_.expert_types[(size_t) l * (size_t) cfg_.n_expert + (size_t) e];
            if (Outcome o = dev_.alloc((uint64_t) cfg_.n_expert * 4, false, dtyp_[(size_t) l]); !o.ok) return named("layer expert types", o);
            if (Outcome o = dev_.upload(dtyp_[(size_t) l], 0, ty.data(), ty.size() * 4, dev_.queue()); !o.ok) return named("layer expert types", o);
        }
    return {};
}

Outcome MoeHandoff::open_device_routing(bool stq, int pairs_max) {
    const uint64_t xb = (uint64_t) cfg_.rows_max * cfg_.n_embd * 4;
    dev_route_ = device_routing_possible(stq, pairs_max);
    if (dev_route_) {
        if (Outcome o = dev_.alloc((uint64_t) (6 * pairs_max + 1) * 4, false, plan_dev_); !o.ok) return named("device plan", o);
        if (Outcome o = dev_.alloc(xb, false, xqd_); !o.ok) return named("device rounded rows", o);
        const uint64_t fault_bytes = (uint64_t) homes_.n_layers() * backend::kMoePlanFaults * 4;
        if (Outcome o = make_shared(fault_bytes, hfault_, "plan faults"); !o.ok) return o;
        std::memset(hfault_.host.ptr, 0, (size_t) fault_bytes);
        dtab_.resize((size_t) homes_.n_layers());
        dtyp_.resize((size_t) homes_.n_layers());
        std::vector<int32_t> every((size_t) cfg_.n_expert);
        for (int e = 0; e < cfg_.n_expert; ++e) every[(size_t) e] = e;
        for (int l = 0; l < homes_.n_layers(); ++l)
            if (Outcome o = build_layer_table(l, stq, every); !o.ok) return o;
    }
    return {};
}

Outcome MoeHandoff::open() {
    const int pairs_max = cfg_.rows_max * cfg_.k;
    const bool stq = cfg_.fmt == backend::ExpertFormat::Stq;
    if (Outcome o = open_check(stq, pairs_max); !o.ok) return o;
    coded_ = dev_.coded_experts();
    if (coded_)
        if (Outcome o = open_check_coded(); !o.ok) return o;
    const int most = coded_ ? dev_.coded_group_max() : kHandoffGroupMax;
    if (cfg_.group_max == 0) cfg_.group_max = most;
    if (cfg_.group_max < 1 || cfg_.group_max > most) return {false, "handoff: group_max must be 1 to " + std::to_string(most) + " for the expert kernel that runs, it is " + std::to_string(cfg_.group_max)};
    open_ = true;
    if (Outcome o = open_host_buffers(pairs_max); !o.ok) return o;
    if (Outcome o = open_device_buffers(stq, pairs_max); !o.ok) return o;
    return open_device_routing(stq, pairs_max);
}

// The pairs through moe_experts, which rounds the rows itself. The host-routed layer hands it the host's rounded rows: a rounded row codes to the same codes and scales again, so the bits are the same.
Outcome MoeHandoff::serve_coded(const backend::ExpertBanks& banks, Span ids, Span x, Span y, int rows, int pairs) {
    const uint64_t P = (uint64_t) pairs, padded = P + (uint64_t) backend::kMoeCodePadRows, H = (uint64_t) cfg_.n_embd, F = (uint64_t) cfg_.n_ff;
    const backend::MoeExpertsArgs a{.banks = banks, .ids = ids, .x = x, .h = Span{hh_, 0, P * F, Dtype::F32}, .y = y,
                                    .codes_x = Span{codes_x_, 0, padded * H, Dtype::F16}, .scales_x = Span{scales_x_, 0, P * H / 32, Dtype::F32},
                                    .codes_h = Span{codes_h_, 0, padded * F, Dtype::F16}, .scales_h = Span{scales_h_, 0, P * F / 32, Dtype::F32},
                                    .rows = rows, .pairs = pairs, .n_embd = cfg_.n_embd, .n_ff = cfg_.n_ff, .limit = cfg_.swiglu_limit};
    if (Outcome o = dev_.ops().moe_experts(dev_, dev_.queue(), a); !o.ok) return named("moe_experts", o);
    return cfg_.serialize ? named("moe_experts", dev_.sync()) : Outcome{};
}

// The scratch the stq ops read and write: the gate's and the up's codes and scales, their rows, the down input's codes and scales, and the experts' output, sized for the layer's most
// pairs. The geometry the ops take goes with it.
void MoeHandoff::stq_scratch(backend::StqExpertsArgs& args, int pairs) const {
    const uint64_t P = (uint64_t) (cfg_.rows_max * cfg_.k), H = (uint64_t) cfg_.n_embd, F = (uint64_t) cfg_.n_ff;
    args.qgu = Span{sq_qgu_, 0, 2 * P * H, Dtype::I32};
    args.dgu = Span{sq_dgu_, 0, 2 * P * (H / kStqBlock), Dtype::F32};
    args.gu = Span{sq_gu_, 0, 2 * P * F, Dtype::F32};
    args.hid = Span{hh_, 0, P * F, Dtype::F32};
    args.qd = Span{sq_qd_, 0, P * F, Dtype::I32};
    args.dd = Span{sq_dd_, 0, P * (F / kStqBlock), Dtype::F32};
    args.y = Span{yy_, 0, P * H, Dtype::F32};
    args.pairs = pairs;
    args.n_embd = cfg_.n_embd;
    args.n_ff = cfg_.n_ff;
    args.limit = cfg_.swiglu_limit;
}

// One layer with the plan built on the device: nothing here waits for the device or reads anything it wrote.
/// The STQ experts of one layer: the batched chain of the stq ops.
Outcome MoeHandoff::serve_stq_experts(const backend::ExpertBanks& banks, backend::Span sorted, backend::Span x, backend::Span parts, int pairs,
                                        uint64_t P) {
    const backend::OpTable& ops = dev_.ops();
    backend::Queue& q = dev_.queue();
    const auto fence = [&](const char* what) -> Outcome {   // HandoffConfig::serialize: wait for the device after each op
        if (!cfg_.serialize) return {};
        return named(what, dev_.sync());
    };
    backend::StqExpertsArgs args;
    args.banks = banks;
    args.ids = sorted;
    args.types = Span{plan_dev_, 5 * P, P, Dtype::I32};
    args.x = x;
    args.out = parts;
    stq_scratch(args, pairs);
    if (Outcome o = ops.stq_experts(dev_, q, args); !o.ok) return named("stq_experts", o);
    if (Outcome o = fence("stq_experts"); !o.ok) return o;
    return {};
}

/// The plain experts of one layer: the rows rounded on the device, then the grouped gate/up and down.
Outcome MoeHandoff::serve_plain(const backend::ExpertBanks& banks, backend::Span sorted, backend::Span x, backend::Span parts, int rows, int pairs, uint64_t P) {
    const backend::OpTable& ops = dev_.ops();
    backend::Queue& q = dev_.queue();
    const auto fence = [&](const char* what) -> Outcome {   // HandoffConfig::serialize: wait for the device after each op
        if (!cfg_.serialize) return {};
        return named(what, dev_.sync());
    };
    const uint64_t H = (uint64_t) cfg_.n_embd, F = (uint64_t) cfg_.n_ff;
    // the rows are rounded on the device as the host's quantise hook does (Q8_0), then the grouped ops read each pair's row and write each result at its pair's place
    const Span xq{xqd_, 0, (uint64_t) rows * H, Dtype::F32};
    if (Outcome o = ops.quantize_q8_0(dev_, q, x, Span{}, xq, rows, cfg_.n_embd); !o.ok) return named("quantize_q8_0 (rows)", o);
    if (Outcome o = fence("quantize_q8_0 (rows)"); !o.ok) return o;
    const Span hh{hh_, 0, P * F, Dtype::F32}, hq{hq_, 0, P * F, Dtype::F32};
    if (Outcome o = ops.moe_gate_up_banked(dev_, q, backend::MoeGateUpBankedArgs{.fmt = cfg_.fmt, .banks = banks, .ids = sorted, .x = xq, .h = hh, .pairs = pairs, .k = 1, .n_embd = cfg_.n_embd, .n_ff = cfg_.n_ff, .swiglu_limit = cfg_.swiglu_limit}); !o.ok) return named("moe_gate_up_banked", o);
    if (Outcome o = fence("moe_gate_up_banked"); !o.ok) return o;
    if (Outcome o = ops.quantize_q8_0(dev_, q, hh, Span{}, hq, pairs, cfg_.n_ff); !o.ok) return named("quantize_q8_0", o);
    if (Outcome o = fence("quantize_q8_0"); !o.ok) return o;
    if (Outcome o = ops.moe_down_banked(dev_, q, backend::MoeDownBankedArgs{.fmt = cfg_.fmt, .banks = banks, .ids = sorted, .h = hq, .y = parts, .pairs = pairs, .n_embd = cfg_.n_embd, .n_ff = cfg_.n_ff}); !o.ok) return named("moe_down_banked", o);
    if (Outcome o = fence("moe_down_banked"); !o.ok) return o;
    return {};
}

Outcome MoeHandoff::serve_device(int layer) {
    const std::string at = "layer " + std::to_string(layer) + ": ";
    const int k = cfg_.k, rows = rows_, pairs = rows * k, n_embd = cfg_.n_embd;
    const backend::OpTable& ops = dev_.ops();
    backend::Queue& q = dev_.queue();
    const auto fence = [&](const char* what) -> Outcome {   // HandoffConfig::serialize: wait for the device after each op
        if (!cfg_.serialize) return {};
        return named(what, dev_.sync());
    };
    ++report_.layers;
    report_.card_pairs += pairs;
    const uint64_t P = (uint64_t) pairs, H = (uint64_t) n_embd;
    const bool stq = cfg_.fmt == backend::ExpertFormat::Stq;
    const Span ids{hin_.view, ids_off_ / 4, P, Dtype::I32};
    backend::MoePlanArgs pa;
    pa.ids = ids;
    pa.types = stq ? Span{dtyp_[(size_t) layer], 0, (uint64_t) cfg_.n_expert, Dtype::I32} : Span{};
    pa.plan = Span{plan_dev_, 0, (uint64_t) backend::moe_plan_ints(pairs), Dtype::I32};
    pa.pairs = pairs;
    pa.k = k;
    pa.n_expert = cfg_.n_expert;
    pa.group_max = cfg_.group_max;
    pa.faults = Span{hfault_.view, (uint64_t) layer * backend::kMoePlanFaults, (uint64_t) backend::kMoePlanFaults, Dtype::I32};
    if (cfg_.false_ids_for_test) pa.n_expert = 1;
    if (Outcome o = ops.moe_plan(dev_, q, pa); !o.ok) return named("moe_plan", o);
    if (Outcome o = fence("moe_plan"); !o.ok) return o;

    backend::ExpertBanks banks;
    for (int b = 0; b < stream_.bank_count(layer); ++b) banks.banks.push_back(Span{stream_.bank(layer, b), 0, stream_.bank(layer, b).bytes, Dtype::U8});
    banks.table = Span{dtab_[(size_t) layer].view, 0, (uint64_t) cfg_.n_expert * 2, Dtype::I32};
    banks.n_experts = cfg_.n_expert;
    banks.blob_bytes = cfg_.blob_bytes;
    // the groups of the plan: P rooms of jobs, the rooms past the real ones count 0; each pair's (row, place) after them
    banks.groups = Span{plan_dev_, P, 4 * P, Dtype::I32};
    banks.n_groups = pairs;
    if (!stq) banks.n_rooms = backend::moe_plan_most_jobs(pairs, cfg_.n_expert, cfg_.group_max);   // the host does not know the jobs, but how many there can be: no room a pair
    banks.group_max = cfg_.group_max;
    const Span sorted{plan_dev_, 0, P, Dtype::I32};
    const Span x{x_dev_.buf, x_dev_.offset, (uint64_t) rows * H, Dtype::F32};
    const Span parts{parts_, 0, P * H, Dtype::F32};
    if (stq) {
        if (Outcome o = serve_stq_experts(banks, sorted, x, parts, pairs, P); !o.ok) return o;
    } else if (coded_) {
        if (Outcome o = serve_coded(banks, sorted, x, parts, rows, pairs); !o.ok) return o;
    } else {
        if (Outcome o = serve_plain(banks, sorted, x, parts, rows, pairs, P); !o.ok) return o;
    }
    const Span wts = f32(hin_, wts_off_, P), none{};
    if (Outcome o = ops.moe_combine(dev_, q, backend::MoeCombineArgs{.parts = parts, .weights = wts, .shared = none, .out = out_span_, .rows = rows, .k = k, .n_embd = n_embd}); !o.ok) return named("moe_combine", o);
    (void) at;
    return {};
}

Outcome MoeHandoff::check_plans() {
    if (!dev_route_) return {};
    int32_t* all = static_cast<int32_t*>(hfault_.host.ptr);
    for (int l = 0; l < homes_.n_layers(); ++l) {
        const int32_t* f = all + l * backend::kMoePlanFaults;
        const int jobs = f[0], most = f[1], outside = f[2];
        if (jobs == 0 && outside == 0) continue;
        std::memset(all, 0, (size_t) homes_.n_layers() * backend::kMoePlanFaults * 4);   // said once: the next pass is judged by its own plans
        if (jobs != 0) return {false, "more expert jobs than the pass has room for: layer " + std::to_string(l) + ", " + std::to_string(jobs) + " jobs, at most " + std::to_string(most)};
        return {false, "the router named experts the model does not have: layer " + std::to_string(l) + ", " + std::to_string(outside) + " choices"};
    }
    return {};
}

// The layer before did not run to its end: its events go, so the next layer may begin (the model was reset, or the
// layer failed). A host event dropped unfired is completed, so the queue behind it ends.
void MoeHandoff::abort() {
    e_.reset();
    done_.reset();
    t_.reset();
    held_e_.reset();
    held_done_.reset();
    dev_pending_ = false;
    lookups_.clear();
}

Outcome MoeHandoff::begin(int layer, Span logits, Span x, int rows) {
    if (!open_) return {false, "begin: open first"};
    if (layer < 0 || layer >= homes_.n_layers()) return {false, "begin: layer " + std::to_string(layer) + " is outside the model"};
    if (rows < 1 || rows > cfg_.rows_max) return {false, "begin: " + std::to_string(rows) + " rows, the ring holds " + std::to_string(cfg_.rows_max)};
    if (x.dtype != Dtype::F32 || x.count < (uint64_t) rows * cfg_.n_embd) return {false, "begin: x must be [rows][n_embd] f32"};
    if (t_ || e_ || done_ || dev_pending_) return {false, "begin: the layer before was not finished"};
    if (dev_.coded_experts() != coded_) return {false, "begin: the device's kernel plan changed since the hand-off was opened (KernelChoices::expert_kernel)"};
    const int pairs = rows * cfg_.k;
    backend::Queue& q = dev_.queue();
    Span ids{hin_.view, ids_off_ / 4, (uint64_t) pairs, Dtype::I32}, wts = f32(hin_, wts_off_, (uint64_t) pairs);
    if (Outcome o = dev_.ops().moe_route == nullptr ? Outcome{false, "this backend has no moe_route"} : dev_.ops().moe_route(dev_, q, backend::MoeRouteArgs{.logits = logits, .ids = ids, .weights = wts, .rows = rows, .n_expert = cfg_.n_expert, .k = cfg_.k, .renorm = cfg_.renorm, .renorm_floor = cfg_.renorm_floor}); !o.ok) return named("moe_route", o);
    if (dev_route_) {   // the router's choices stay on the device: serve() queues the plan and the experts behind the router, and nothing waits
        x_dev_ = x;
        dev_pending_ = true;
        layer_ = layer;
        rows_ = rows;
        return {};
    }
    if (Outcome o = dev_.copy_async(q, hin_.view, x_off_, x.buf, x.offset * 4, (uint64_t) rows * cfg_.n_embd * 4); !o.ok) return named("rows to the host", o);
    if (Outcome o = dev_.record(q, t_); !o.ok) return named("router event", o);
    if (Outcome o = dev_.flush(q); !o.ok) {   // the host waits for this event next: with batching on, the layer's commands up to it are submitted now
        abort();
        return named("flush", o);
    }
    layer_ = layer;
    rows_ = rows;
    return {};
}

// what one layer's serve works on: the layer, the sizes, the host buffers, the pairs found by the lookups, and the order and jobs of the card's part
struct MoeHandoff::ServeFrame {
    int layer = 0;
    std::string at;
    int k = 0, rows = 0, pairs = 0, n_embd = 0;
    const int32_t* ids = nullptr;
    const float* x = nullptr;
    float* xq = nullptr;
    float* out = nullptr;
    int32_t* plan = nullptr;
    int32_t* tab = nullptr;
    std::vector<int> card_pair;   // pair indices, in order
    std::vector<HostPair> host_pairs;
    int C = 0, H = 0;
    std::vector<int> order;
    std::vector<Job> jobs;
    bool grouped = false;
};

// waits for the router's rows to reach the host (bounded) and says how long it took
Outcome MoeHandoff::serve_wait(ServeFrame& f) {
    const std::string& at = f.at;
    const auto t0 = std::chrono::steady_clock::now();
    if (Outcome o = t_->wait_for(wait_bound_ns()); !o.ok) return {false, at + "the router's rows did not reach the host: " + o.why};
    held_e_.reset();      // the layer before's events: the router's event of this layer completed after them, so they have
    held_done_.reset();
    const double waited = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    ++report_.layers;
    report_.wait_us_sum += waited;
    report_.wait_us_max = std::max(report_.wait_us_max, waited);

    return {};
}

// the sizes and the host buffers of the layer
void MoeHandoff::serve_frame(ServeFrame& f) {
    f.k = cfg_.k;
    f.rows = rows_;
    f.pairs = rows_ * cfg_.k;
    f.n_embd = cfg_.n_embd;
    const int32_t* ids = reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(hin_.host.ptr) + ids_off_);
    const float* x = reinterpret_cast<const float*>(static_cast<const uint8_t*>(hin_.host.ptr) + x_off_);
    float* xq = static_cast<float*>(hxq_.host.ptr);
    float* out = static_cast<float*>(hout_.host.ptr);
    int32_t* plan = static_cast<int32_t*>(hplan_.host.ptr);
    int32_t* tab = static_cast<int32_t*>(htab_.host.ptr);
    f.ids = ids;
    f.x = x;
    f.xq = xq;
    f.out = out;
    f.plan = plan;
    f.tab = tab;
    std::memset(tab, 0, (size_t) cfg_.n_expert * 2 * 4);

}

// what each row found, and the card's pairs and the host's
Outcome MoeHandoff::serve_route(ServeFrame& f) {
    const std::string& at = f.at;
    const int layer = f.layer;
    const int k = f.k;
    const int rows = f.rows;
    const int32_t* ids = f.ids;
    int32_t* plan = f.plan;
    int32_t* tab = f.tab;
    // what each row found, and the card's pairs and the host's
    lookups_.assign((size_t) rows, Lookup{});
    std::vector<int> card_pair;                // pair indices, in order
    std::vector<HostPair> host_pairs;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < k; ++j)
            if (ids[r * k + j] < 0 || ids[r * k + j] >= cfg_.n_expert) return {false, at + "the router returned expert " + std::to_string(ids[r * k + j]) + ", outside 0.." + std::to_string(cfg_.n_expert - 1)};
        if (!homes_.lookup(layer, ids + r * k, k, lookups_[(size_t) r])) return {false, at + "lookup refused the router's ids"};
        homes_.stamp(layer, lookups_[(size_t) r]);
        for (int j = 0; j < k; ++j) {
            const Lookup::Hit& h = lookups_[(size_t) r].hits[(size_t) j];
            const int p = r * k + j;
            if (h.at.where == Where::Card) {
                plan[card_pair.size()] = (int32_t) h.expert;   // the ops are given expert numbers; the table says where each one's blob is
                tab[2 * h.expert] = (int32_t) stream_.slot_bank(layer, h.at.index);   // the bank within the layer
                tab[2 * h.expert + 1] = (int32_t) stream_.slot_offset(layer, h.at.index);
                card_pair.push_back(p);
            } else {
                host_pairs.push_back({p, r, h.expert});
            }
        }
    }
    const int C = (int) card_pair.size(), H = (int) host_pairs.size();
    f.card_pair = std::move(card_pair);
    f.host_pairs = std::move(host_pairs);
    f.C = C;
    f.H = H;
    report_.card_pairs += C;
    report_.host_pairs += H;

    return {};
}

// the card's pairs in the order the ops read them
void MoeHandoff::serve_order(ServeFrame& f) {
    int32_t* plan = f.plan;
    const int C = f.C;
    // The card's pairs in the order the ops read them: as routed (a job a pair), or, grouped, sorted by expert (stably) so that the pairs of one expert are consecutive and a job is a run of
    // them, at most group_max rows. The rows are gathered and the results placed by the pair each came from, so the order is the card's own.
    std::vector<int> order((size_t) C);
    for (int c = 0; c < C; ++c) order[(size_t) c] = c;
    std::vector<Job> jobs;
    const bool grouped = cfg_.group_experts && C > 0;
    if (grouped) {
        // the order and the jobs are pair_plan.hpp's, which the device-side plan (the moe_plan op) reproduces bit for bit;
        // wrong_group_for_test: neighbouring experts (2 j, 2 j + 1) share a job, run under the first one's weights
        const PairPlan pp = plan_pairs(plan, C, cfg_.group_max, cfg_.wrong_group_for_test);
        order = pp.order;
        for (int s = 0; s < C; ++s) plan[s] = pp.sorted[(size_t) s];
        jobs = pp.jobs;
        for (size_t j = 0; j < jobs.size(); ++j) {
            plan[C + 2 * j] = jobs[j].first;
            plan[C + 2 * j + 1] = jobs[j].count;
        }
    } else {
        for (int c = 0; c < C; ++c) jobs.push_back({c, 1});
    }
    f.order = std::move(order);
    f.jobs = std::move(jobs);
    f.grouped = grouped;
}

// the rows, rounded once
void MoeHandoff::serve_round_rows(ServeFrame& f, HostHooks& hooks) {
    const int rows = f.rows;
    const int n_embd = f.n_embd;
    const float* x = f.x;
    float* xq = f.xq;
    // the rows are rounded once, here, and the card reads the same rounded rows the host does. That makes the INPUT of every pair the same bits wherever the pair runs.
    // The hidden rows are not shared: each side computes swiglu(gate, up) with its own exp (the CPU's library, the device's) and rounds the result to Q8_0 itself, so a
    // value within an ulp or two of a rounding tie can take another code on the other side. That is a difference of one code in a block, of the order 1e-3 of one
    // pair's output; it cannot be made bit-exact without the same exp on both (the tests hold the tiers to a tolerance, not to equal bits).
    if (cfg_.act_f16)
        for (int i = 0; i < rows * n_embd; ++i) xq[i] = through_half(x[i]);
    else if (hooks.quantise) hooks.quantise(rows, x, xq);
    else std::memcpy(xq, x, (size_t) rows * n_embd * 4);

}

Outcome MoeHandoff::serve_card_stq_batched(ServeFrame& f) {
    const int layer = f.layer;
    const int k = f.k;
    const int rows = f.rows;
    const int pairs = f.pairs;
    const int n_embd = f.n_embd;
    int32_t* plan = f.plan;
    const std::vector<int>& card_pair = f.card_pair;
    const std::vector<int>& order = f.order;
    const std::vector<Job>& jobs = f.jobs;
    const int C = f.C;
    backend::Queue& q = dev_.queue();
    const backend::OpTable& ops = dev_.ops();
    const auto fence = [&](const char* what) -> Outcome {   // HandoffConfig::serialize: wait for the device after each op
        if (!cfg_.serialize) return {};
        return named(what, dev_.sync());
    };
    // one dispatch an op across every expert of the layer: the experts' rates and blobs, the rows to read and the places to write are tables on the device, so there are no gather
    // and no place copies and the same seven dispatches whatever the experts and their rates are
    const size_t at_pairs = (size_t) C + 2 * jobs.size(), at_types = at_pairs + 2 * (size_t) C;
    for (int s = 0; s < C; ++s) {
        plan[at_pairs + 2 * (size_t) s] = card_pair[(size_t) order[(size_t) s]] / k;
        plan[at_pairs + 2 * (size_t) s + 1] = card_pair[(size_t) order[(size_t) s]];
    }
    for (int s = 0; s < C; ++s) {   // wrong_rate_for_test: each pair is told the next pair's rate
        const int from = cfg_.wrong_rate_for_test ? (s + 1) % C : s;
        plan[at_types + (size_t) s] = cfg_.expert_types[(size_t) layer * (size_t) cfg_.n_expert + (size_t) plan[from]];
    }
    backend::StqExpertsArgs args;
    for (int b = 0; b < stream_.bank_count(layer); ++b) args.banks.banks.push_back(Span{stream_.bank(layer, b), 0, stream_.bank(layer, b).bytes, Dtype::U8});
    args.banks.table = Span{htab_.view, 0, (uint64_t) cfg_.n_expert * 2, Dtype::I32};
    args.banks.n_experts = cfg_.n_expert;
    args.banks.groups = Span{hplan_.view, (uint64_t) C, (uint64_t) (2 * jobs.size() + 2 * (size_t) C), Dtype::I32};
    args.banks.n_groups = (int) jobs.size();
    args.banks.group_max = cfg_.group_max;
    const uint64_t H = (uint64_t) n_embd;
    args.ids = Span{hplan_.view, 0, (uint64_t) C, Dtype::I32};
    args.types = Span{hplan_.view, (uint64_t) at_types, (uint64_t) C, Dtype::I32};
    args.x = Span{hxq_.view, 0, (uint64_t) rows * H, Dtype::F32};
    args.out = Span{parts_, 0, (uint64_t) pairs * H, Dtype::F32};
    stq_scratch(args, C);
    if (Outcome o = ops.stq_experts(dev_, q, args); !o.ok) return named("stq_experts", o);
    if (Outcome o = fence("stq_experts"); !o.ok) return o;
    return {};
}

Outcome MoeHandoff::serve_card_stq_chain(ServeFrame& f) {
    const std::string& at = f.at;
    const int layer = f.layer;
    const int k = f.k;
    const int n_embd = f.n_embd;
    const std::vector<int>& card_pair = f.card_pair;
    const std::vector<int>& order = f.order;
    const std::vector<Job>& jobs = f.jobs;
    const int C = f.C;
    backend::Queue& q = dev_.queue();
    const backend::OpTable& ops = dev_.ops();
    const uint64_t row_bytes = (uint64_t) n_embd * 4;
    if (!ops.stq_prep || !ops.stq_rows || !ops.stq_finish || !ops.stq_swiglu) return {false, at + "this backend has no stq ops (stq_prep, stq_rows, stq_finish, stq_swiglu)"};
    for (int c = 0; c < C; ++c)   // the rounded rows of the card's pairs, gathered as the banked path does
        if (Outcome o = dev_.copy_async(q, xp_, (uint64_t) c * row_bytes, hxq_.view, (uint64_t) (card_pair[(size_t) order[(size_t) c]] / k) * row_bytes, row_bytes); !o.ok) return named("gather", o);
    if (Outcome o = serve_stq(layer, C, jobs); !o.ok) return {false, at + o.why};
    for (int c = 0; c < C; ++c)
        if (Outcome o = dev_.copy_async(q, parts_, (uint64_t) card_pair[(size_t) order[(size_t) c]] * row_bytes, yy_, (uint64_t) c * row_bytes, row_bytes); !o.ok) return named("place", o);
    return {};
}

// the hidden rows are rounded to Q8_0 on the device, bit for bit as the CPU engine rounds them before its down rows
Outcome MoeHandoff::round_hidden_rows(int C, backend::Queue& q, const Span& hh, const Span& hq) {
    const backend::OpTable& ops = dev_.ops();
    if (cfg_.act_f16) {   // the hidden rows through half, by way of the host (a diagnostic)
        std::vector<float> hv((size_t) C * cfg_.n_ff);
        if (Outcome o = dev_.sync(); !o.ok) return named("hidden rows", o);
        if (Outcome o = dev_.download(hh_, 0, hv.data(), hv.size() * 4, q); !o.ok) return named("hidden rows", o);
        for (float& v : hv) v = through_half(v);
        if (Outcome o = dev_.upload(hq_, 0, hv.data(), hv.size() * 4, q); !o.ok) return named("hidden rows", o);
        return {};
    }
    if (Outcome o = ops.quantize_q8_0(dev_, q, hh, Span{}, hq, C, cfg_.n_ff); !o.ok) return named("quantize_q8_0", o);
    return {};
}

// the ops read the pairs by group and by index (grouped), or the rows are gathered first
Outcome MoeHandoff::banked_inputs(ServeFrame& f, backend::ExpertBanks& banks, Span& xp, Span& yy) {
    const int k = f.k;
    const int rows = f.rows;
    const int pairs = f.pairs;
    const int n_embd = f.n_embd;
    int32_t* plan = f.plan;
    const std::vector<int>& card_pair = f.card_pair;
    const std::vector<int>& order = f.order;
    const std::vector<Job>& jobs = f.jobs;
    const int C = f.C;
    const bool grouped = f.grouped;
    backend::Queue& q = dev_.queue();
    const uint64_t row_bytes = (uint64_t) n_embd * 4;
    const auto fence = [&](const char* what) -> Outcome {   // HandoffConfig::serialize: wait for the device after each op
        if (!cfg_.serialize) return {};
        return named(what, dev_.sync());
    };
    if (grouped) {
        // the ops read the pairs by group (a weight row decoded once for all the rows of an expert) and by index: each pair reads its routed row's rounded input in place and the down op
        // writes each result at its pair's row of the parts, so there is no gather and no place
        const size_t at = (size_t) C + 2 * jobs.size();
        for (int s = 0; s < C; ++s) {
            plan[at + 2 * (size_t) s] = card_pair[(size_t) order[(size_t) s]] / k;
            plan[at + 2 * (size_t) s + 1] = card_pair[(size_t) order[(size_t) s]];
        }
        banks.groups = Span{hplan_.view, (uint64_t) C, (uint64_t) (2 * jobs.size() + 2 * (size_t) C), Dtype::I32};
        banks.n_groups = (int) jobs.size();
        banks.group_max = cfg_.group_max;
        xp = Span{hxq_.view, 0, (uint64_t) rows * n_embd, Dtype::F32};
        yy = Span{parts_, 0, (uint64_t) pairs * n_embd, Dtype::F32};
    } else {
        for (int c = 0; c < C; ++c)
            if (Outcome o = dev_.copy_async(q, xp_, (uint64_t) c * row_bytes, hxq_.view, (uint64_t) (card_pair[(size_t) order[(size_t) c]] / k) * row_bytes, row_bytes); !o.ok) return named("gather", o);
        if (Outcome o = fence("gather"); !o.ok) return o;
    }
    return {};
}

Outcome MoeHandoff::serve_card_banked(ServeFrame& f) {
    const std::string& at = f.at;
    const int layer = f.layer;
    const int n_embd = f.n_embd;
    const std::vector<int>& card_pair = f.card_pair;
    const std::vector<int>& order = f.order;
    const int C = f.C;
    const bool grouped = f.grouped;
    backend::Queue& q = dev_.queue();
    const backend::OpTable& ops = dev_.ops();
    const uint64_t row_bytes = (uint64_t) n_embd * 4;
    const auto fence = [&](const char* what) -> Outcome {   // HandoffConfig::serialize: wait for the device after each op
        if (!cfg_.serialize) return {};
        return named(what, dev_.sync());
    };
    if (!ops.moe_gate_up_banked || !ops.moe_down_banked || !ops.quantize_q8_0) return {false, at + "this backend has no banked expert ops or no quantize_q8_0"};
    backend::ExpertBanks banks;
    for (int b = 0; b < stream_.bank_count(layer); ++b) banks.banks.push_back(Span{stream_.bank(layer, b), 0, stream_.bank(layer, b).bytes, Dtype::U8});
    banks.table = Span{htab_.view, 0, (uint64_t) cfg_.n_expert * 2, Dtype::I32};
    banks.n_experts = cfg_.n_expert;
    banks.blob_bytes = cfg_.blob_bytes;
    const Span cids{hplan_.view, 0, (uint64_t) C, Dtype::I32};
    Span xp{xp_, 0, (uint64_t) C * n_embd, Dtype::F32};
    const Span hh{hh_, 0, (uint64_t) C * cfg_.n_ff, Dtype::F32}, hq{hq_, 0, (uint64_t) C * cfg_.n_ff, Dtype::F32};
    Span yy{yy_, 0, (uint64_t) C * n_embd, Dtype::F32};
    if (Outcome o = banked_inputs(f, banks, xp, yy); !o.ok) return o;
    if (coded_) return serve_coded(banks, cids, xp, yy, f.rows, C);
    if (Outcome o = ops.moe_gate_up_banked(dev_, q, backend::MoeGateUpBankedArgs{.fmt = cfg_.fmt, .banks = banks, .ids = cids, .x = xp, .h = hh, .pairs = C, .k = 1, .n_embd = n_embd, .n_ff = cfg_.n_ff, .swiglu_limit = cfg_.swiglu_limit}); !o.ok) return named("moe_gate_up_banked", o);
    if (Outcome o = fence("moe_gate_up_banked"); !o.ok) return o;
    if (Outcome o = round_hidden_rows(C, q, hh, hq); !o.ok) return o;
    if (Outcome o = fence("quantize_q8_0"); !o.ok) return o;
    if (Outcome o = ops.moe_down_banked(dev_, q, backend::MoeDownBankedArgs{.fmt = cfg_.fmt, .banks = banks, .ids = cids, .h = hq, .y = yy, .pairs = C, .n_embd = n_embd, .n_ff = cfg_.n_ff}); !o.ok) return named("moe_down_banked", o);
    if (Outcome o = fence("moe_down_banked"); !o.ok) return o;
    if (!grouped) {
        for (int c = 0; c < C; ++c)
            if (Outcome o = dev_.copy_async(q, parts_, (uint64_t) card_pair[(size_t) order[(size_t) c]] * row_bytes, yy.buf, (uint64_t) c * row_bytes, row_bytes); !o.ok) return named("place", o);
        if (Outcome o = fence("place"); !o.ok) return o;
    }
    return {};
}

// the card's part, queued now: it runs while the host computes its own
Outcome MoeHandoff::serve_queue_card(ServeFrame& f) {
    const int C = f.C;
    const bool grouped = f.grouped;
    const backend::OpTable& ops = dev_.ops();
    if (C > 0 && cfg_.fmt == backend::ExpertFormat::Stq && grouped && cfg_.batch_experts && ops.stq_experts) return serve_card_stq_batched(f);
    if (C > 0 && cfg_.fmt == backend::ExpertFormat::Stq) return serve_card_stq_chain(f);
    if (C > 0) return serve_card_banked(f);
    return {};
}

// the host's rows come in behind the card's, the combine, and the queue is submitted
Outcome MoeHandoff::serve_combine(ServeFrame& f) {
    const std::string& at = f.at;
    const int k = f.k;
    const int rows = f.rows;
    const int pairs = f.pairs;
    const int n_embd = f.n_embd;
    const std::vector<HostPair>& host_pairs = f.host_pairs;
    const int H = f.H;
    backend::Queue& q = dev_.queue();
    const backend::OpTable& ops = dev_.ops();
    const uint64_t row_bytes = (uint64_t) n_embd * 4;
    // the host's rows are due behind E: nothing after this on the queue reads them before the host fires it
    if (H > 0) {
        if (Outcome o = dev_.signal_from_host(q, e_); !o.ok) return named("host event", o);
        for (const HostPair& hp : host_pairs)
            if (Outcome o = dev_.copy_async(q, parts_, (uint64_t) hp.pair * row_bytes, hout_.host, (uint64_t) hp.pair * row_bytes, row_bytes); !o.ok) return named("host rows in", o);
    }
    if (!ops.moe_combine) return {false, at + "this backend has no moe_combine"};
    const Span parts{parts_, 0, (uint64_t) pairs * n_embd, Dtype::F32}, wts = f32(hin_, wts_off_, (uint64_t) pairs), none{};
    if (Outcome o = ops.moe_combine(dev_, q, backend::MoeCombineArgs{.parts = parts, .weights = wts, .shared = none, .out = out_span_, .rows = rows, .k = k, .n_embd = n_embd}); !o.ok) return named("moe_combine", o);
    if (Outcome o = dev_.record(q, done_); !o.ok) return named("done event", o);
    // with command batching on, what is queued so far is submitted now: the card's experts run while the host computes its own (a no-op without batching)
    if (Outcome o = dev_.flush(q); !o.ok) return named("flush", o);

    return {};
}

// the host's experts, into H_out, and the event that lets the combine's copies run
Outcome MoeHandoff::serve_host(ServeFrame& f, HostHooks& hooks) {
    const std::string& at = f.at;
    const int layer = f.layer;
    const int pairs = f.pairs;
    const int n_embd = f.n_embd;
    float* xq = f.xq;
    float* out = f.out;
    const std::vector<HostPair>& host_pairs = f.host_pairs;
    const int H = f.H;
    const uint64_t row_bytes = (uint64_t) n_embd * 4;
    // the host's experts, into H_out, and the event that lets the combine's copies run
    if (H > 0) {
        if (!hooks.compute) return {false, at + "pairs are off the card and there is no host compute"};
        if (Outcome o = hooks.compute(layer, host_pairs, xq, out); !o.ok) return {false, at + "host experts: " + o.why};
        if (cfg_.zero_rows_for_test) std::memset(out, 0, (size_t) pairs * row_bytes);
        if (!cfg_.never_fire_for_test)
            if (Outcome o = e_->fire(); !o.ok) return named("fire", o);
    }
    return {};
}

Outcome MoeHandoff::serve(int layer, HostHooks& hooks) {
    if (dev_pending_ && layer == layer_) {
        const Outcome o = serve_device(layer);
        if (!o.ok) abort();
        return o;
    }
    if (!t_ || layer != layer_) return {false, "serve: begin layer " + std::to_string(layer) + " first"};
    ServeFrame f;
    f.layer = layer;
    f.at = "layer " + std::to_string(layer) + ": ";
    // a layer that does not run to its end leaves the hand-off half done (its router's event is alive): it is dropped
    // here, so the next layer may begin and the model may be reset and used again
    const auto failed = [this](Outcome o) { abort(); return o; };
    if (Outcome o = serve_wait(f); !o.ok) return failed(o);
    serve_frame(f);
    if (Outcome o = serve_route(f); !o.ok) return failed(o);
    serve_order(f);
    serve_round_rows(f, hooks);
    if (Outcome o = serve_queue_card(f); !o.ok) return failed(o);
    if (Outcome o = serve_combine(f); !o.ok) return failed(o);
    if (Outcome o = serve_host(f, hooks); !o.ok) return failed(o);
    return {};
}

// The card's pairs of a layer of PAIR1 experts: each pair its own chain of the four ops over its expert's blob where the slot holds it (prep of the row by the gate's and the up's input signs, the
// two trellises, the finish of each, the SwiGLU, the prep, the down trellis and its finish), one token a call, as the parity test composes them. A pair's bits do not depend on the other pairs.
Outcome MoeHandoff::serve_stq(int layer, int C, const std::vector<Job>& jobs) {
    (void) C;
    const backend::OpTable& ops = dev_.ops();
    backend::Queue& q = dev_.queue();
    const int H = cfg_.n_embd, F = cfg_.n_ff;
    const int32_t* plan = static_cast<const int32_t*>(hplan_.host.ptr);
    const int32_t* tab = static_cast<const int32_t*>(htab_.host.ptr);
    const auto fs = [](const Buffer& b, uint64_t at, uint64_t n, Dtype dt) { return Span{b, at, n, dt}; };
    for (const Job& job : jobs) {   // a job: the rows [first, first + nt) of one expert, one chain over all of them (nt = 1 when the pairs are not grouped)
        const int c = job.first, nt = job.count;
        const int e = plan[c];
        const int type = cfg_.expert_types[(size_t) layer * (size_t) cfg_.n_expert + (size_t) e];
        const uint64_t blob = stq_blob_bytes(type, H, F), m_gu = stq_matrix_bytes(type, H, F), m_d = stq_matrix_bytes(type, F, H), vb = 2 * m_gu + m_d;
        const int bank_no = tab[2 * e];
        const uint64_t off = (uint64_t) (uint32_t) tab[2 * e + 1];
        if (bank_no < 0 || bank_no >= stream_.bank_count(layer)) return {false, "expert " + std::to_string(e) + " is in bank " + std::to_string(bank_no) + ", past the layer's banks"};
        const Buffer bank = stream_.bank(layer, bank_no);
        if (off + blob > bank.bytes || (off + vb) % 2 != 0)
            return {false, "expert " + std::to_string(e) + "'s blob of " + std::to_string(blob) + " bytes does not lie in its bank (offset " + std::to_string(off) + " of " + std::to_string(bank.bytes) + " bytes)"};
        const auto u8 = [&](uint64_t at, uint64_t n) { return fs(bank, off + at, n, Dtype::U8); };
        const auto f16 = [&](uint64_t at, uint64_t halves) { return fs(bank, (off + at) / 2, halves, Dtype::F16); };
        const Span suh_g = f16(vb, H), svh_g = f16(vb + 2 * (uint64_t) H, F), suh_u = f16(vb + 2 * ((uint64_t) H + F), H), svh_u = f16(vb + 2 * (2 * (uint64_t) H + F), F);
        const Span suh_d = f16(vb + 4 * ((uint64_t) H + F), F), svh_d = f16(vb + 4 * ((uint64_t) H + F) + 2 * (uint64_t) F, H);
        const uint64_t hb = (uint64_t) H / kStqBlock, fb = (uint64_t) F / kStqBlock;
        const uint64_t N = (uint64_t) nt;
        const Span x = fs(xp_, (uint64_t) c * H, N * H, Dtype::F32), y = fs(yy_, (uint64_t) c * H, N * H, Dtype::F32), hid = fs(hh_, (uint64_t) c * F, N * F, Dtype::F32);
        const Span qg = fs(sq_qg_, (uint64_t) c * H, N * H, Dtype::I32), dg = fs(sq_dg_, (uint64_t) c * hb, N * hb, Dtype::F32);
        const Span qu = fs(sq_qu_, (uint64_t) c * H, N * H, Dtype::I32), du = fs(sq_du_, (uint64_t) c * hb, N * hb, Dtype::F32);
        const Span g = fs(sq_g_, (uint64_t) c * F, N * F, Dtype::F32), u = fs(sq_u_, (uint64_t) c * F, N * F, Dtype::F32);
        const Span qd = fs(sq_qd_, (uint64_t) c * F, N * F, Dtype::I32), dd = fs(sq_dd_, (uint64_t) c * fb, N * fb, Dtype::F32);
        Outcome o = ops.stq_prep(dev_, q, x, suh_g, qg, dg, H, nt);
        if (o.ok) o = ops.stq_prep(dev_, q, x, suh_u, qu, du, H, nt);
        if (o.ok) o = ops.stq_rows(dev_, q, backend::StqRowsArgs{.type = type, .trellis = u8(0, m_gu), .qi = qg, .d = dg, .out = g, .n_in = H, .n_out = F, .nt = nt});
        if (o.ok) o = ops.stq_rows(dev_, q, backend::StqRowsArgs{.type = type, .trellis = u8(m_gu, m_gu), .qi = qu, .d = du, .out = u, .n_in = H, .n_out = F, .nt = nt});
        if (o.ok) o = ops.stq_finish(dev_, q, g, svh_g, F, nt);
        if (o.ok) o = ops.stq_finish(dev_, q, u, svh_u, F, nt);
        if (o.ok) o = ops.stq_swiglu(dev_, q, g, u, hid, F * nt, cfg_.swiglu_limit);
        if (o.ok) o = ops.stq_prep(dev_, q, hid, suh_d, qd, dd, F, nt);
        if (o.ok) o = ops.stq_rows(dev_, q, backend::StqRowsArgs{.type = type, .trellis = u8(2 * m_gu, m_d), .qi = qd, .d = dd, .out = y, .n_in = F, .n_out = H, .nt = nt});
        if (o.ok) o = ops.stq_finish(dev_, q, y, svh_d, H, nt);
        if (!o.ok) return {false, "stq expert " + std::to_string(e) + " (type " + std::to_string(type) + "): " + o.why};
    }
    return {};
}

Outcome MoeHandoff::finish() {
    if (dev_pending_) {   // routed on the device: the combine is queued behind the experts, in order; nothing to wait for
        dev_pending_ = false;
        return {};
    }
    if (!done_) return {false, "finish: nothing was served"};
    if (cfg_.defer_done_wait && !cfg_.never_fire_for_test && !cfg_.serialize) {
        // The host does not wait for the layer's combine: whatever it writes for the NEXT layer (the plan, the rounded rows, its rows) it writes after that layer's router wait, and the queue's
        // order puts the router's event after this layer's work. The events are kept until that wait has returned (serve), then let go: completed by then, so none is dropped pending.
        held_e_ = std::move(e_);
        held_done_ = std::move(done_);
        t_.reset();
        return {};
    }
    const std::string at = "layer " + std::to_string(layer_) + ": ";
    Outcome o = done_->wait_for(wait_bound_ns());
    if (!o.ok) o = {false, at + "the hand-off timed out waiting for the host's rows (" + o.why + ")"};
    // the host event goes before the done event, the done event before anything is queued again
    e_.reset();
    done_.reset();
    t_.reset();
    return o;
}

void MoeHandoff::close() {
    if (!open_) return;
    open_ = false;
    // events first (a host event dropped unfired is completed, so the queue behind it ends), then one record that covers everything
    e_.reset();
    done_.reset();
    t_.reset();
    std::unique_ptr<backend::Event> cover;
    if (dev_.record(dev_.queue(), cover).ok) cover->wait_for(wait_bound_ns());
    cover.reset();
    held_e_.reset();      // the last layer's events, completed by the cover's wait
    held_done_.reset();
    for (Buffer* b : {&plan_dev_, &xqd_, &codes_x_, &scales_x_, &codes_h_, &scales_h_}) if (b->id) dev_.free(*b);
    for (Buffer& b : dtyp_) if (b.id) dev_.free(b);
    for (Shared& s : dtab_) if (s.host.ptr) dev_.free_host(s.host);
    dtyp_.clear();
    dtab_.clear();
    for (Buffer* b : {&xp_, &hh_, &hq_, &yy_, &parts_, &out_, &sq_qg_, &sq_dg_, &sq_qu_, &sq_du_, &sq_g_, &sq_u_, &sq_qd_, &sq_dd_, &sq_qgu_, &sq_dgu_, &sq_gu_})
        if (b->id) dev_.free(*b);
    for (Shared* s : {&hin_, &hxq_, &hplan_, &hout_, &htab_, &hfault_})
        if (s->host.ptr) dev_.free_host(s->host);
}

}  // namespace basalt::offload
