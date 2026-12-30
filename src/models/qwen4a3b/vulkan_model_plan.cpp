// src/models/qwen4a3b/vulkan_model_plan.cpp - what the pack and the options say before anything is placed: the geometry, the tensors the model reads (the bundles), the refusals, the
// workload, the memory plan and the rotation. No device is touched here (see vulkan_model_core.hpp for the model's parts).
#include "vulkan_model_core.hpp"

#include "basalt/backend/rope_table.hpp"
#include "basalt/backend/stq_types.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/offload/layer_bundle.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace basalt::models::qwen4a3b {

std::string num(uint64_t v) { return std::to_string(v); }
std::string gib(uint64_t b) {
    char s[48];
    if (b >= (1ull << 30)) std::snprintf(s, sizeof s, "%.2f GiB", (double) b / (1024.0 * 1024.0 * 1024.0));
    else std::snprintf(s, sizeof s, "%.1f MiB", (double) b / (1024.0 * 1024.0));
    return s;
}

Geo::Geo(const offload::PackProfile& p)
    : N((int) p.n_embd), HC((int) p.hc_streams), D((int) (p.hc_streams * p.n_embd)), LR((int) p.hc_rank), L((int) p.n_layers), interval((int) p.qsa_interval),
      S((int) p.gdn_head_dim), HK((int) p.gdn_k_heads), HV((int) p.gdn_v_heads), C((int) p.gdn_conv_channels()), VD((int) p.gdn_value_dim()),
      NH((int) p.heads), NKV((int) p.n_head_kv), HD((int) p.head_dim), NROT((int) p.n_rot), INH((int) p.idx_heads), IDX((int) p.idx_head_dim), IBLK((int) p.idx_block),
      ITOPK((int) p.idx_top_k), WIDTH((int) qsa_selection_capacity(p.idx_top_k, p.idx_block)), PAGE((int) p.idx_block),
      E((int) p.n_expert), TOP((int) p.n_expert_used), FF((int) p.ff), V((int) p.vocab), ple_layer((int) p.ple_layer), ple_dim((int) p.ple_dim) {}

RewindShape rewind_shape(const Geo& g, const VulkanOptions& opt) {
    RewindShape s;
    s.gdn_dim = g.S; s.gdn_k_heads = g.HK; s.gdn_v_heads = g.HV;
    s.idx_dim = g.IDX; s.idx_block = g.IBLK; s.n_rot = g.NROT;
    s.ngram_floats = (uint64_t) g.D * backend::kPleHistoryRows;
    s.rows = std::min(std::max(1, opt.prefill_chunk), kDecodeWindowRows);   // only a decode window is armed; the prompt's chunk is never taken back
    return s;
}

std::string layer_name(int l, const char* suffix) { return "blk." + std::to_string(l) + "." + suffix; }

namespace {

// the dense_i8 tensors, with the shapes the geometry needs, for a layer
Outcome add_i8_checked(offload::LayerBundles& b, const Pack& pack, int g, const std::string& name, int64_t in, int64_t out) {
    for (const offload::DenseI8Tensor& t : pack.dense_i8)
        if (t.name == name) {
            if ((int64_t) t.in != in || (int64_t) t.out != out)
                return {false, "dense_i8 " + name + " is " + num(t.out) + " rows of " + num(t.in) + ", the geometry needs " + std::to_string(out) + " of " + std::to_string(in)};
            return b.add_i8(g, name);
        }
    return {false, "the pack's dense_i8 section has no tensor " + name};
}

using offload::ItemForm;

/// A dense tensor of a layer: its name, its form and how many elements it holds.
struct DenseItem {
    const char* suffix;
    ItemForm form;
    int64_t elements;
};

/// A dense_i8 tensor of a layer: its name and the shape the geometry needs.
struct I8Item {
    const char* suffix;
    int64_t in;
    int64_t out;
};

/// The dense tensors of a layer, in order: each one is placed when the one before it succeeded.
Outcome add_dense_items(offload::LayerBundles& b, int l, std::initializer_list<DenseItem> items) {
    Outcome o;
    for (const DenseItem& it : items) {
        if (!o.ok) break;
        o = b.add_dense(l, layer_name(l, it.suffix), it.form, it.elements);
    }
    return o;
}

/// The dense_i8 tensors of a layer, in order: each one is placed when the one before it succeeded, and its shape is checked against the geometry.
Outcome add_i8_items(offload::LayerBundles& b, const Pack& pack, int l, std::initializer_list<I8Item> items) {
    Outcome o;
    for (const I8Item& it : items) {
        if (!o.ok) break;
        o = add_i8_checked(b, pack, l, layer_name(l, it.suffix), it.in, it.out);
    }
    return o;
}

// the two hyper-connection halves of a layer
Outcome add_hc_halves(offload::LayerBundles& b, const Geo& g, int l) {
    for (const char* half : {"hc_attn", "hc_ffn"}) {
        const auto n = [&](const char* s) { return layer_name(l, (std::string(half) + s).c_str()); };
        Outcome o = b.add_fp8(l, n("_down.weight"));
        if (o.ok) o = b.add_fp8(l, n("_up.weight"));
        if (o.ok) o = b.add_dense(l, n("_norm.weight"), ItemForm::F32, g.D);
        if (o.ok) o = b.add_dense(l, n("_inject.weight"), ItemForm::Bf16, (int64_t) g.HC * g.D);
        if (!o.ok) return o;
    }
    return {};
}

// the router and the shared expert
Outcome add_router_shared(offload::LayerBundles& b, const Pack& pack, const Geo& g, int l) {
    Outcome o = add_dense_items(b, l, {{"ffn_gate_inp.weight", ItemForm::Bf16, (int64_t) g.E * g.N},
                                       {"ffn_gate_inp_shexp.weight", ItemForm::Bf16, g.N}});
    if (o.ok)
        o = add_i8_items(b, pack, l, {{"ffn_gate_shexp.weight", g.N, g.FF},
                                       {"ffn_up_shexp.weight", g.N, g.FF},
                                       {"ffn_down_shexp.weight", g.FF, g.N}});
    return o;
}

Outcome add_delta_net(offload::LayerBundles& b, const Pack& pack, const Geo& g, int l) {
    const int64_t proj = (int64_t) g.HV * g.N;   // the alpha and beta projections' width
    const int64_t taps = (int64_t) g.C * 4;      // the conv's taps over the channels
    Outcome o = add_i8_items(b, pack, l, {{"attn_qkv.weight", g.N, g.C},
                                           {"attn_gate.weight", g.N, g.VD},
                                           {"ssm_out.weight", g.VD, g.N}});
    if (o.ok)
        o = add_dense_items(b, l, {{"ssm_alpha.weight", ItemForm::Bf16, proj},
                                   {"ssm_beta.weight", ItemForm::Bf16, proj},
                                   {"ssm_conv1d.weight", ItemForm::F32, taps},
                                   {"ssm_a", ItemForm::F32, g.HV},
                                   {"ssm_dt.bias", ItemForm::F32, g.HV},
                                   {"ssm_norm.weight", ItemForm::F32, g.S}});
    return o;
}

Outcome add_sparse_attention(offload::LayerBundles& b, const Pack& pack, const Geo& g, int l) {
    const int64_t query = (int64_t) 2 * g.NH * g.HD;   // the query's two halves: the heads and the gate
    const int64_t key = (int64_t) g.NKV * g.HD;       // the keys and the values of a head
    const int64_t index = (int64_t) g.INH * g.IDX;     // the indexer's heads
    Outcome o = add_i8_items(b, pack, l, {{"attn_q.weight", g.N, query},
                                           {"attn_k.weight", g.N, key},
                                           {"attn_v.weight", g.N, key},
                                           {"attn_output.weight", (int64_t) g.NH * g.HD, g.N},
                                           {"indexer.q_proj.weight", g.N, index},
                                           {"indexer.k_proj.weight", g.N, g.IDX}});
    if (o.ok)
        o = add_dense_items(b, l, {{"attn_q_norm.weight", ItemForm::F32, g.HD},
                                   {"attn_k_norm.weight", ItemForm::F32, g.HD},
                                   {"indexer.q_norm.weight", ItemForm::F32, g.IDX},
                                   {"indexer.k_norm.weight", ItemForm::F32, g.IDX}});
    return o;
}

Outcome add_ngram_block(offload::LayerBundles& b, const Geo& g, int l) {
    const int64_t key = (int64_t) g.D * g.N;    // the key's rows
    const int64_t value = (int64_t) g.N * g.N;  // the value's rows
    const int64_t taps = (int64_t) g.D * 4;     // the conv's taps over the channels
    return add_dense_items(b, l, {{"ple_key.weight", ItemForm::Bf16, key},
                                   {"ple_value.weight", ItemForm::Bf16, value},
                                   {"ple_conv1d.weight", ItemForm::F16, taps},
                                   {"ple_norm_key.weight", ItemForm::F32, g.D},
                                   {"ple_norm_query.weight", ItemForm::F32, g.D},
                                   {"ple_norm_conv.weight", ItemForm::F32, g.D}});
}

// a layer: the halves, the router and the shared expert, then the block (an error of the block's tensors names the layer)
Outcome add_layer(offload::LayerBundles& b, const Pack& pack, const Geo& g, int l) {
    Outcome o = add_hc_halves(b, g, l);
    if (o.ok) o = add_router_shared(b, pack, g, l);
    if (!o.ok) return o;
    o = g.qsa(l) ? add_sparse_attention(b, pack, g, l) : add_delta_net(b, pack, g, l);
    if (o.ok && l == g.ple_layer) o = add_ngram_block(b, g, l);
    if (!o.ok) return {false, "layer " + std::to_string(l) + ": " + o.why};
    return {};
}

// the embedding as the file holds it, the head, the final mixer
Outcome add_globals(offload::LayerBundles& b, const Pack& pack, const Geo& g) {
    const Groups gr(g);
    Outcome o = b.add_source(gr.embed, "token_embd.weight", (uint64_t) g.V * g.N);
    if (o.ok) {
        const offload::SourceTensor* t = pack.tensor("token_embd.weight");
        if (t != nullptr && t->type_id != 8 && t->type_id != 1) o = {false, "token_embd.weight is type " + std::to_string(t->type_id) + "; this adapter reads Q8_0 (8) or f16 (1) rows"};
    }
    if (o.ok) o = b.add_head(gr.head);
    if (o.ok && ((int64_t) pack.head_i8.in != g.N || (int64_t) pack.head_i8.out != g.V))
        o = {false, "head_i8 is " + num(pack.head_i8.out) + " rows of " + num(pack.head_i8.in) + ", the geometry needs " + std::to_string(g.V) + " of " + std::to_string(g.N)};
    if (o.ok) o = b.add_fp8(gr.mixer, "output_hc_down.weight");
    if (o.ok) o = b.add_fp8(gr.mixer, "output_hc_up.weight");
    if (o.ok) o = b.add_dense(gr.mixer, "output_hc_norm.weight", ItemForm::F32, g.D);
    return o;
}

constexpr int kTypeNvfp4 = 40;

}  // namespace

// every tensor the model reads, into the bundles; the first that is missing, of the wrong shape or in a form the ops cannot read ends it with its name
Outcome build_bundles(const Pack& pack, const Geo& g, offload::LayerBundles& b) {
    for (int l = 0; l < g.L; ++l)
        if (Outcome o = add_layer(b, pack, g, l); !o.ok) return o;
    return add_globals(b, pack, g);
}

std::vector<uint64_t> layer_sizes(const offload::LayerBundles& b, const Geo& g) {
    std::vector<uint64_t> v;
    for (int l = 0; l < g.L; ++l) v.push_back(b.bytes(l));
    return v;
}

/// The experts are STQ-Trellis (a rate each) when the first one is: the adapter reads a pack of one family, and refuse() says which expert is not of it.
bool stq_experts(const Pack& pack) { return pack.experts.blob_gu_type(0, 0) >= 160; }

namespace {

std::string expert_type_text(int t) {
    return "type " + std::to_string(t) + (t >= 160 ? " (a trellis expert)" : t == 46 ? " (MXFP8)" : "");
}

// the first expert that is not of the pack's family, in words, or empty
std::string expert_refusal(const Pack& pack, const Geo& g, bool stq) {
    for (int l = 0; l < g.L; ++l)
        for (int e = 0; e < g.E; ++e) {
            const int t = pack.experts.blob_gu_type(l, e);
            if (stq ? backend::stq_type_read(t) : t == kTypeNvfp4) continue;
            return "layer " + std::to_string(l) + " expert " + std::to_string(e) + " is " + expert_type_text(t) +
                   ": this adapter reads NVFP4 (type 40) experts or STQ-Trellis (STQ, PAIR1, types 192 to 212, a rate each) experts, a pack of one of them" +
                   (stq ? "; the pack's expert 0 of layer 0 is a trellis" : t >= 160 ? "" : "; MXFP8 experts need their own placement") + " and this pack is refused";
        }
    return "";
}

}  // namespace

std::string refusal(const Pack& pack) {
    if (pack.profile == nullptr) return "the pack was not read against a profile";
    const Geo g((const offload::PackProfile&) *pack.profile);
    // experts: NVFP4, or STQ-Trellis PAIR1 at a rate each, the whole pack of one of them
    const bool stq = stq_experts(pack);
    if (stq && (g.N % 128 != 0 || g.FF % 128 != 0))
        return "the trellis experts need the hidden size and the expert width in whole blocks of 128; this pack has " + std::to_string(g.N) + " and " + std::to_string(g.FF);
    if (const std::string why = expert_refusal(pack, g, stq); !why.empty()) return why;
    if (pack.dense_i8.empty()) return "the pack has no dense_i8 section: this adapter reads the dense projections as int8 rows (a pack without them keeps Q6_K or Q8_0 tensors it does not read)";
    if (!pack.has_ple) return "the pack has no n-gram table (per_layer_token_embd.weight)";
    offload::LayerBundles b(pack, Groups(g).count);
    const Outcome o = build_bundles(pack, g, b);
    return o.ok ? "" : o.why;
}

backend::Workload workload_of(const Pack& pack, const VulkanOptions& opt) {
    // not "sample": a sampled request draws on the host (op_session.cpp, the reference sampler over the window's logits), the device pick is argmax, so a device that cannot hold the
    // sampler's shader (16 KiB of workgroup memory: vk_binding_limit.cpp) still runs the model, and sampling stays on the host
    backend::Workload w;
    w.model = pack.profile != nullptr ? pack.profile->name : "";
    w.ops = {"rms_norm_rows", "scale", "silu", "swiglu", "add", "rope", "matvec_bf16", "matvec_fp8_rows", "matvec_i8_rows", "head_i8_w8a8", "embed_gather", "argmax",
             "moe_route", "moe_gate_up_banked", "moe_down_banked", "moe_combine", "quantize_q8_0", "hc_read", "hc_write", "ple_block", "gdn_alpha_beta", "gdn_conv_silu_l2",
             "gdn_step_norm", "kv_append", "idx_key_append_pool", "qsa_block_scores", "qsa_block_topk", "qsa_attend_splitk", "qsa_merge", "qsa_gate_apply"};
    w.formats = {"f32", "f16", "q8_0", "i32"};
    if (opt.fusion) w.ops.push_back("shared_write");   // the shared expert's tail and the stack write as one op (VulkanOptions::fusion)
    if (opt.drafter) w.ops.insert(w.ops.end(), {"dyn_conv2", "row_topk"});   // the pack's drafter; its other ops are the model's own
    if (opt.prefill_chunk >= 2) w.ops.insert(w.ops.end(), {"matvec_tokens", "copy_rows", "qsa_topk_sel"});   // the dense products of the batched prefill, and its strided copy and batched selection
    if (pack.profile != nullptr && stq_experts(pack)) {   // the trellis experts are read by the four stq ops, not the banked ones
        w.ops.erase(std::remove_if(w.ops.begin(), w.ops.end(), [](const std::string& s) { return s == "moe_gate_up_banked" || s == "moe_down_banked"; }), w.ops.end());
        for (const char* op : {"stq_prep", "stq_rows", "stq_finish", "stq_swiglu"}) w.ops.push_back(op);
    }
    MemoryReport m;
    std::string err;
    if (plan_memory(pack, opt, m, err)) w.device_bytes = m.device_total();
    return w;
}

KvPlan kv_plan(const Geo& g, const VulkanOptions& opt) {
    KvPlan k;
    // a bank is one allocation bound whole: it is cut by the smaller of the binding range and the allocation limit, and a refusal names the one that binds
    const backend::BindingLimit lim = backend::binding_limit(opt.binding_range_bytes, opt.allocation_limit_bytes);
    const uint64_t total_pages = (uint64_t) (opt.max_cells / g.PAGE), page_bytes = (uint64_t) g.NKV * g.PAGE * g.HD * (opt.kv_int8 ? 1 : 2), range = lim.bytes;
    const uint64_t pooled = (uint64_t) (opt.max_cells / g.IBLK + 2) * g.IDX * 4;
    const std::string pooled_why = "the indexer's pooled keys of " + std::to_string(opt.max_cells) + " cells are " + std::to_string(pooled) + " bytes, above the " + lim.names;
    k.pages_per_bank = (int) std::min<uint64_t>(total_pages, INT32_MAX);
    if (range == 0 || total_pages * page_bytes <= range) {
        if (range != 0 && pooled > range) k.why = pooled_why;
        return k;
    }
    const uint64_t ppb = range / page_bytes;
    if (ppb == 0) { k.why = "one page of the cache (" + std::to_string(page_bytes) + " bytes) is above the " + lim.names; return k; }
    k.pages_per_bank = (int) std::min<uint64_t>(ppb, INT32_MAX);
    k.banks = (int) ((total_pages + ppb - 1) / ppb);
    if (k.banks > backend::kMaxKvBanks)
        k.why = "a cache of " + std::to_string(opt.max_cells) + " cells needs " + std::to_string(k.banks) + " banks of " + std::to_string(ppb) + " pages at the " + lim.names + ", at most " +
                std::to_string(backend::kMaxKvBanks) + " (lower max_cells)";
    if (k.why.empty() && pooled > range) k.why = pooled_why;
    return k;
}

namespace {

int count_qsa(const Geo& g) {
    int n = 0;
    for (int l = 0; l < g.L; ++l) n += g.qsa(l) ? 1 : 0;
    return n;
}

// the bundles' bytes and the ring they stream through
bool plan_weights(const Pack& pack, const Geo& g, const VulkanOptions& opt, MemoryReport& m, std::string& err) {
    offload::LayerBundles b(pack, Groups(g).count);
    Outcome o = build_bundles(pack, g, b);
    if (!o.ok) { err = o.why; return false; }
    const Groups gr(g);
    m.embedding = b.bytes(gr.embed);
    m.head = b.bytes(gr.head);
    m.output_mixer = b.bytes(gr.mixer);
    const std::vector<uint64_t> sizes = layer_sizes(b, g);
    for (uint64_t s : sizes) m.layer_bundles += s;
    m.layer_sizes = sizes;
    offload::LayerRingOptions ro;
    ro.slots = opt.ring_slots;
    ro.budget_bytes = opt.layer_budget_bytes;
    ro.direct = offload::RingDirect::Off;
    offload::LayerRingPlan plan;
    o = offload::plan_layer_ring(sizes, ro, 0, plan);
    if (!o.ok) { err = o.why; return false; }
    m.resident_layers = plan.resident;
    m.ring_slots = plan.slots;
    m.layers_resident = plan.resident_bytes;
    m.ring = plan.ring_bytes;
    return true;
}

// the experts: one blob per expert, a slot rounded up to 256 bytes
void plan_experts(const Pack& pack, const Geo& g, const VulkanOptions& opt, MemoryReport& m) {
    uint64_t blob = 0;
    for (int l = 0; l < (stq_experts(pack) ? g.L : 1); ++l)   // a trellis pack's rates differ by expert and by layer: the widest slot, an upper bound of the homes' capacity classes
        for (int e = 0; e < g.E; ++e) blob = std::max(blob, pack.experts.blob_size(l, e));
    const uint64_t slot = (blob + 255) / 256 * 256;
    m.experts_card = (uint64_t) opt.expert_card_slots * (uint64_t) g.L * slot;
    for (int l = 0; l < g.L; ++l)
        for (int e = 0; e < g.E; ++e) m.experts_ram += pack.experts.blob_size(l, e);
}

// step_batch's rows, buffer by buffer as Core::alloc_batch_scratch allocates them (model_vulkan_test chunk-memory holds the two against each other)
uint64_t batch_scratch_bytes(const Geo& g, const VulkanOptions& opt) {
    const uint64_t T = (uint64_t) opt.prefill_chunk, N = (uint64_t) g.N, heads = (uint64_t) g.NH * g.HD, kv = (uint64_t) g.NKV * g.HD, index_q = (uint64_t) g.INH * g.IDX;
    const uint64_t common = (uint64_t) g.D + 8 * N + 2 * (uint64_t) g.HC + (uint64_t) g.E + 3 * (uint64_t) g.FF + 1;   // R; emb, ple_emb, mixed, blockout, sh, zero, shg, mixed_f; inj0, inj1; logits_r; g1, u1, hsh; sl
    const uint64_t delta_net = 2 * (uint64_t) g.C + 2 * (uint64_t) g.VD + 2 * (uint64_t) g.HV;                            // qkv, hh; z, y; gate, beta
    const uint64_t attention = (uint64_t) g.IDX + 3 * kv + 6 * heads + 2 * index_q;                                       // idx_raw; kcur, kn, vcur; qfull (two), qcur, qn, attn, attn_g; qi_raw, qi
    const uint64_t selection = 1 + (uint64_t) g.WIDTH + (uint64_t) opt.max_cells / g.IBLK + 2;                            // sel; scores
    const uint64_t ids = 1 + 1 + 4 + 1;                                                                                   // tok, pos, steps, tok_out
    return 4 * (T * (common + delta_net + attention + selection + ids) + backend::hc_read_scratch_floats(g.N, g.HC, g.LR, opt.prefill_chunk) +
                backend::qsa_attend_scratch_floats(opt.prefill_chunk, g.WIDTH, 64, g.NH, g.HD) + (uint64_t) ngram_rows(opt.prefill_chunk) * backend::ple_scratch_floats(g.N, g.HC));
}

// the last layer's output is the final mixer's to read, and a prompt's chunk runs no final mixer: such a layer has no row to hand out
std::string hidden_refusal(const Geo& g, const VulkanOptions& opt) {
    for (const int l : opt.hidden_layers)
        if (l < 0 || l >= g.L - 1) return "hidden_layers: layer " + std::to_string(l) + " is not one of 0 to " + std::to_string(g.L - 2) + ", whose output the next layer reads";
    return "";
}

}  // namespace

uint64_t hidden_floats(const Geo& g, const VulkanOptions& opt) { return (uint64_t) std::max(1, opt.prefill_chunk) * opt.hidden_layers.size() * (uint64_t) g.N; }

bool plan_memory(const Pack& pack, const VulkanOptions& opt, MemoryReport& out, std::string& err) {
    if (pack.profile == nullptr) { err = "the pack was not read against a profile"; return false; }
    const Geo g(*pack.profile);
    MemoryReport m;
    if (const std::string why = hidden_refusal(g, opt); !why.empty()) { err = why; return false; }
    if (const std::string why = drafter_refusal(opt); !why.empty()) { err = why; return false; }
    if (!plan_weights(pack, g, opt, m, err)) return false;
    plan_experts(pack, g, opt, m);
    const int qsa_layers = count_qsa(g);
    const int gdn_layers = g.L - qsa_layers;
    const uint64_t cells = (uint64_t) opt.max_cells;
    const KvPlan kvp = kv_plan(g, opt);
    if (!kvp.why.empty()) { err = kvp.why; return false; }
    m.kv_banks = kvp.banks;
    m.kv_pages_per_bank = kvp.pages_per_bank;
    m.kv = (uint64_t) qsa_layers * (2 * cells * g.NKV * g.HD * (opt.kv_int8 ? 1 : 2) + (opt.kv_int8 ? 2 * cells * g.NKV * (g.HD / 64) * 2 : 0) + (cells / g.IBLK + 2) * g.IDX * 4) + (uint64_t) gdn_layers * ((uint64_t) g.S * g.HV * g.S * 4 + (uint64_t) g.C * 3 * 4);
    // each attention layer's page table, its open block's keys, its spare key row and the block's position (Core::alloc_seq)
    m.kv += (uint64_t) qsa_layers * 4 * (cells / g.PAGE + (uint64_t) g.IBLK * g.IDX + 1);
    // the scratch of a step: the one row's own, and every attention layer's (the selection, the steps, the blocks' scores and the attention's partials), which Core::alloc_scratch allocates from the same figures
    m.qsa_scratch = (uint64_t) qsa_layers * qsa_scratch_bytes(g, opt);
    m.scratch = 4ull * g.D * 4 * 8 + (uint64_t) g.C * 4 * 4 + m.qsa_scratch + (uint64_t) backend::ple_scratch_floats(g.N, g.HC) * 4 + (uint64_t) g.D * backend::kPleHistoryRows * 4 + (uint64_t) g.V * 4 * 2;
    if (opt.prefill_chunk >= 2) m.scratch += batch_scratch_bytes(g, opt);
    const int rows = std::max(1, opt.prefill_chunk);
    const offload::HandoffBytes hand = offload::handoff_bytes(rows, g.TOP, g.N, g.FF, g.E, stq_experts(pack), opt.expert_kernel != backend::ExpertKernel::Plain);   // auto may still run the plain kernel: counted all the same
    m.scratch += hand.device;
    m.handoff_host = hand.host;
    m.scratch += hidden_floats(g, opt) * 4;
    m.chunk_buffer = std::max({hand.largest, (uint64_t) backend::qsa_attend_scratch_floats(rows, g.WIDTH, 64, g.NH, g.HD) * 4, backend::hc_read_scratch_floats(g.N, g.HC, g.LR, rows) * 4, hidden_floats(g, opt) * 4});
    m.checkpoint_block = rewind_state_bytes(rewind_shape(g, opt), gdn_layers, qsa_layers) + 256;   // the state and the checkpoint's header
    const uint64_t undo = rewind_window_bytes(rewind_shape(g, opt), gdn_layers, qsa_layers, opt.rewind_windows);
    m.scratch += undo;
    // one more sequence: its cells and its state, its undo log, the n-gram history and the logits it leaves (a window's rows' where it may hold drafts)
    const uint64_t left_rows = opt.rewind_windows > 0 ? 1 + (uint64_t) std::min(rows, kDecodeWindowRows) : 1;
    const uint64_t beside = undo + (uint64_t) g.D * backend::kPleHistoryRows * 4 + (uint64_t) g.V * 4 * left_rows;
    m.sequences = std::max(1, opt.sequences);
    m.sequence = m.kv + beside;
    m.kv *= (uint64_t) m.sequences;
    m.scratch += beside * (uint64_t) (m.sequences - 1);
    m.ple_table = opt.ple_io == offload::PleIo::Ram ? pack.ple.span.bytes : 0;
    m.drafter = drafter_bytes(g, opt);
    out = m;
    return true;
}

std::string MemoryReport::text() const {
    std::ostringstream s;
    s << "device: embedding " << gib(embedding) << ", head " << gib(head) << ", final mixer " << gib(output_mixer) << ", layers resident " << resident_layers << " (" << gib(layers_resident)
      << ") + ring " << ring_slots << " slots (" << gib(ring) << ") of " << gib(layer_bundles) << " in all, experts on the card " << gib(experts_card) << ", caches and state " << gib(kv)
      << (sequences > 1 ? " of " + std::to_string(sequences) + " requests" : std::string())
      << ", scratch " << gib(scratch) << (drafter ? ", the pack's DFlash 2 drafter " + gib(drafter) : std::string()) << "; the K and V pools of each attention layer in " << kv_banks << " bank(s)" << (kv_banks > 1 ? " of " + std::to_string(kv_pages_per_bank) + " pages" : std::string()) << "; total " << gib(device_total()) << ". host: every expert in RAM " << gib(experts_ram) << (ple_table ? ", the n-gram table in RAM " + gib(ple_table) : "");
    return s.str();
}

namespace {

// the model file's own rotation keys (<arch>.rope.*), as the engine reads them
struct RopeKeys { std::string type; double factor = 0, orig_ctx = 0, base = 0; };

RopeKeys read_rope_keys(const std::string& path, const offload::PackProfile& profile) {
    RopeKeys k;
    core::ModelFile mf;
    std::string e2;
    if (!(mf.open(path, e2, true) && mf.load_meta(e2))) return k;
    const core::Json* kv = mf.meta().get("gguf_kv");
    if (kv == nullptr) return k;
    const std::string arch = profile.arch;
    const auto number = [&](const char* key, double& to) {
        const core::Json* f = kv->get(arch + key);
        if (f != nullptr && f->is_number()) to = f->num();
    };
    number(".rope.freq_base", k.base);
    if (const core::Json* f = kv->get(arch + ".rope.scaling.type"); f != nullptr && f->is_string()) k.type = f->s;
    number(".rope.scaling.factor", k.factor);
    number(".rope.scaling.original_context_length", k.orig_ctx);
    return k;
}

}  // namespace

// The rotation, resolved as the engine resolves it (src/model/rope_flags.cpp resolve_rope_scaling, with no command-line flags): the model file's own keys
// <arch>.rope.freq_base, .rope.scaling.type (none, linear or yarn), .rope.scaling.factor and .rope.scaling.original_context_length. A pack that names yarn is
// rotated with YaRN (the ramp between the trained and the interpolated angles, and 1 + 0.1 ln(factor) on every cos and sin), not with the trained angles. The factor
// the request carries (--rope-scale F) stands over the pack's own factor, as the flag stands over the model file's keys in the engine.
bool resolve_rope(const std::string& path, const offload::PackProfile& profile, const VulkanOptions& options, kernels::RopeScaling& scaling, std::string& err) {
    scaling = kernels::RopeScaling{};
    scaling.freq_base = 1e7;
    const RopeKeys k = read_rope_keys(path, profile);
    if (options.rope_freq_base > 0) scaling.freq_base = options.rope_freq_base;
    else if (k.base > 1.0) scaling.freq_base = k.base;
    if (k.type == "linear") scaling.type = kernels::RopeScalingType::Linear;
    else if (k.type == "yarn") scaling.type = kernels::RopeScalingType::YaRN;
    else if (!k.type.empty() && k.type != "none") { err = "the model file carries rope.scaling.type '" + k.type + "': this adapter reads none, linear or yarn"; return false; }
    if (options.rope_scaling_factor > 0.0) scaling.factor = options.rope_scaling_factor;   // the factor the request carries (--rope-scale F)
    else if (k.factor > 1.0) scaling.factor = k.factor;
    if (k.orig_ctx >= 1) scaling.orig_ctx = k.orig_ctx;
    scaling.ext_factor = scaling.type == kernels::RopeScalingType::YaRN ? 1.0 : 0.0;
    if (scaling.type == kernels::RopeScalingType::None) {   // none is the trained rotation exactly: the knobs are inert
        const double keep = scaling.freq_base;
        scaling = kernels::RopeScaling{};
        scaling.freq_base = keep;
    }
    if (const char* bad = kernels::rope_scaling_invalid(scaling)) { err = std::string("invalid rope scaling in the model file: ") + bad; return false; }
    return true;
}

std::string rope_text(const kernels::RopeScaling& r, const char* where) {
    char b[200];
    std::snprintf(b, sizeof b, "rope: %s, base %.9g%s", r.type == kernels::RopeScalingType::YaRN ? "yarn" : r.type == kernels::RopeScalingType::Linear ? "linear" : "none (the trained angles)", r.freq_base, "");
    std::string s = b;
    if (r.type != kernels::RopeScalingType::None) {
        std::snprintf(b, sizeof b, ", factor %.6g, trained context %.0f, magnitude correction %.6f on every cos and sin", r.factor, r.orig_ctx, r.mscale());
        s += b;
    }
    return s + " (" + where + ")";
}

bool rope_description(const std::string& path, const offload::PackProfile& profile, const VulkanOptions& opt, std::string& text, std::string& err) {
    kernels::RopeScaling r;
    if (!resolve_rope(path, profile, opt, r, err)) return false;
    text = rope_text(r, "from the model file's rope keys");
    return true;
}

}  // namespace basalt::models::qwen4a3b
