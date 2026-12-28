// src/models/qwen4a3b/vulkan_model_core.hpp - the insides of VulkanModel (include/basalt/models/qwen4a3b/vulkan_model.hpp), shared by the model's source files.
//
// The model is split by who owns what:
//   * Core: what every conversation shares: the weights on the device (bundles, ring, the embedding, the head, the final mixer), the experts and their hand-off, the n-gram table's
//     rows, the rotation table, and the scratch of a step (one row, and `prefill_chunk` rows). A step reads and writes the scratch and nothing of it survives the step.
//   * Seq: one conversation: the K and V cells and the pooled keys of each attention layer with the page table that places them, the delta-net's state, the n-gram history, the
//     tokens read, the position, and the undo log (vulkan_rewind.hpp). Core holds one (`seq`), and `more` where several requests run beside each other; every function that runs a step
//     takes the Seq it runs for. What a pass leaves to read afterwards (its rows' logits, a drafter's rows) is the sequence's too: Core::enter() puts it in the scratch's place.
#pragma once

#include "basalt/models/qwen4a3b/qsa_shape.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"

#include "vulkan_rewind.hpp"

#include "basalt/backend/op_drafter.hpp"
#include "basalt/kernels/rope_scaling.hpp"
#include "basalt/offload/expert_homes.hpp"
#include "basalt/offload/expert_stream.hpp"
#include "basalt/offload/host_experts.hpp"
#include "basalt/offload/layer_bundle.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen4a3b {

using backend::Buffer;
using backend::Dtype;
using backend::Outcome;
using backend::Span;
using offload::Pack;

std::string num(uint64_t v);
std::string gib(uint64_t b);

struct Geo {
    int N, HC, D, LR, L, interval;
    int S, HK, HV, C, VD;
    int NH, NKV, HD, NROT, INH, IDX, IBLK, ITOPK, WIDTH, PAGE;
    int E, TOP, FF, V;
    int ple_layer, ple_dim;
    explicit Geo(const offload::PackProfile& p);
    bool qsa(int l) const { return l % interval == interval - 1; }
    int selected(int n_kv) const { return (int) qsa_selection_width(n_kv, ITOPK, IBLK); }   ///< the cells a query over n_kv cells attends to; WIDTH is the most it can be
};

/// groups of the bundles: 0 .. L-1 the layers, then the embedding, the head, the final mixer
struct Groups {
    int embed, head, mixer, count;
    explicit Groups(const Geo& g) : embed(g.L), head(g.L + 1), mixer(g.L + 2), count(g.L + 3) {}
};

RewindShape rewind_shape(const Geo& g, const VulkanOptions& opt);
uint64_t hidden_floats(const Geo& g, const VulkanOptions& opt);   ///< PassRows::hidden for these options
std::string drafter_refusal(const VulkanOptions& opt);            ///< why these options cannot run their drafter, or empty (vulkan_model_drafter.cpp)
uint64_t drafter_bytes(const Geo& g, const VulkanOptions& opt);   ///< MemoryReport::drafter for these options
std::string layer_name(int l, const char* suffix);
Outcome build_bundles(const Pack& pack, const Geo& g, offload::LayerBundles& b);
std::vector<uint64_t> layer_sizes(const offload::LayerBundles& b, const Geo& g);
bool stq_experts(const Pack& pack);
bool resolve_rope(const std::string& path, const offload::PackProfile& profile, const VulkanOptions& options, kernels::RopeScaling& scaling, std::string& err);
std::string rope_text(const kernels::RopeScaling& r, const char* where);

/// How a layer's K and V pools sit on the device: one buffer each when they fit one binding, else banks of whole pages (at most backend::kMaxKvBanks)
struct KvPlan {
    int banks = 1;
    int pages_per_bank = 0;
    std::string why;   // not empty: the cache cannot be placed
};
KvPlan kv_plan(const Geo& g, const VulkanOptions& opt);

/// Device buffers one owner allocated and frees: the model's shared ones, or one conversation's. The first failure is kept: the plan cannot run without every buffer it made.
struct Arena {
    backend::Device* dev = nullptr;
    std::vector<Span> owned;
    std::string why;   ///< the first failure: the reason the plan cannot run (empty: none)
    Span fresh_f32(size_t n, float fill = 0.0f);
    Span f32_upload(const std::vector<float>& v);
    Span i32_fresh(size_t n);
    Span bytes_fresh(uint64_t bytes, Dtype t, uint64_t count);
    /// A failure of the owner's own: the first one is kept, the rest are of no account.
    void note(const backend::Outcome& o) {
        if (o.ok) return;
        if (why.empty()) why = o.why.empty() ? "the device refused a buffer and gave no reason" : o.why;
    }
    void release();
};

/// An attention layer's cells of one conversation.
struct QsaState {
    backend::KvBanks banks;
    Span kpool, vpool, kscale, vscale, page_table, tail, dead, pooled, block_pos;
};
/// An attention layer's selection scratch, rewritten by every step.
struct QsaScratch { Span sel, steps, scores, partials; };
struct GdnState { Span state, hist; };
struct HcDev { Span scratch, mixed, inject; };

/// What the last pass left of its rows (VulkanModel::last_pass, row_logits).
struct PassRows {
    Span hidden;                   // f32 [max rows][VulkanOptions::hidden_layers][N]; without those, never allocated
    std::vector<int32_t> tokens;   // of the rows; empty while a pass runs and after one that failed
    Span logits;                   // [rows][V] of a pass that made every row's logits, else empty
    void forget() { tokens.clear(); logits = Span{}; }
};

/// What a pass leaves that is read after it: the logits of a step, of a window's rows, and the drafter's rows. The passes write it through Core (one.logits, bt.logits, pass).
struct Left {
    Span step_logits;   // [V]
    Span row_logits;    // [rows][V], allocated when a window first asks for every row's head
    PassRows pass;
};

/// One conversation: everything a step reads from the past and leaves for the future.
struct Seq {
    Arena mem;                  // the spans below, allocated and freed with it
    std::vector<QsaState> qsa;  // [layer], the attention layers' only
    std::vector<GdnState> gdn;  // [layer], the delta-net layers' only: where they begin. A window that may be taken back moves them: RewindLog::place says where they are
    Span phist;                 // the n-gram block's history
    std::vector<int32_t> pages; // the page table: logical page p of the sequence is physical page pages[p] of every layer's pool (the device's copy is each layer's page_table)
    int pos = 0;
    std::vector<int32_t> tokens;
    bool logits_fresh = false;  // the model's logits hold the logits of this sequence's last step() (a step_batch, a reset or a failed step leaves it false)
    RewindLog rewind;
    std::function<bool()> stop; // VulkanModel::set_stop: asked in this sequence's own passes alone
    bool stopped = false;       // its last step_batch ended because `stop` said so
    Left left;                  // while another sequence is in Core; empty while this one is (Core::enter)
};

/// The rows of a long prompt pass the n-gram block takes in one call: its scratch is about 136 KiB a row, so it runs over the pass in windows of this many.
inline constexpr int kNgramRows = 64;
/// The rows of the block's scratch for passes of `chunk` rows. Up to a decode window it runs a row at a time over the one-row scratch, for each row's history may have to be taken back.
inline int ngram_rows(int chunk) { return chunk > kDecodeWindowRows ? std::min(chunk, kNgramRows) : 0; }

/// The scratch of a one-row step.
struct Scratch1 {
    Span R, emb_row, ple_emb, tok_id, pos_id, logits_r, blockout, qkv, z, hh, gate, beta, y;
    Span idx_raw, kcur, kn, vcur, qfull, qcur, qn, qi_raw, qi, attn, attn_g;
    Span g1, u1, hsh, sh, sl, zero_n, shg, mixed_f, logits, tok_out, pscratch;
};
/// The scratch of step_batch, T rows of each (prefill_chunk >= 2 only); the QSA layers share the selection's, a layer finishes with it before the next begins.
struct BatchDev {
    Span R, emb, ple_emb, tok, pos, steps, mixed, hcs, inj0, inj1, logits_r, blockout, qkv, z, hh, gate, beta, y, idx_raw, kcur, kn, vcur, qfull, qcur, qn, qi_raw, qi, attn, attn_g;
    Span g1, u1, hsh, sh, sl, zero, shg, mixed_f, logits, tok_out, sel, scores, partials;
    Span ngram;   // the n-gram block's scratch for ngram_rows() rows; none for passes no longer than a decode window
};

// ---- the steps the one-token step (vulkan_model_step1.cpp) and the window step (vulkan_model_stepn.cpp) do the same way ----
//
// The two steps record the same work for a different number of rows: the one-token step one row, the window step T rows. What both do is written once here; what differs is a
// parameter: the rows' spans, the row count, and the int8 product of a weight (a single-row op in the one-token step, the tokens op in the window step). The order of the recorded
// operations, their arguments and the barriers are therefore the same in both files.

/// The epsilon the norms take.
constexpr float kEps = 1e-6f;

/// A part of a span: the same span, `count` long, from `at`.
inline Span sub(const Span& s, uint64_t at, uint64_t count) {
    Span r = s;
    r.offset += at;
    r.count = count;
    return r;
}

/// The message of a failed outcome, in the error the caller hands back.
inline bool failed(std::string& err, const std::string& what, const Outcome& r) {
    err = what + ": " + r.why;
    return false;
}

/// The layer's weight by its suffix; the layer's name is added to it.
using WeightOf = std::function<Span(const char* suffix)>;
/// The int8 product of a weight over some rows.
using I8Product = std::function<Outcome(const char* name, const Span& x, const Span& out, int rows, int K)>;

/// What the shared steps need of the caller: the device, the queue, the ops, the geometry, the rotation table and the layer's weights.
struct StepCtx {
    backend::Device& dev;
    backend::Queue& q;
    const backend::OpTable& t;
    const Geo& G;
    Span rope_table;      ///< the rotation table
    int max_cells = 0;    ///< the cells of the cache
    bool kv_int8 = false; ///< the cache holds int8 codes
    WeightOf weight;      ///< the layer's weight by its suffix
    I8Product i8;         ///< the int8 product of a weight
};

/// The scratch of one sparse-attention layer, in values of four bytes: the plan counts these (qsa_scratch_bytes) and Core::alloc_scratch makes buffers of them.
struct QsaScratchCounts {
    size_t sel;        ///< the count and the cells the selection names
    size_t steps;      ///< the steps of the selection
    size_t scores;     ///< the blocks' scores
    size_t partials;   ///< the attention's partials
};
inline QsaScratchCounts qsa_scratch_counts(const Geo& g, const VulkanOptions& opt) {
    return {(size_t) 1 + g.WIDTH, 4, (size_t) opt.max_cells / g.IBLK + 2, (size_t) backend::qsa_attend_scratch_floats(1, g.WIDTH, 64, g.NH, g.HD)};
}
inline uint64_t qsa_scratch_bytes(const Geo& g, const VulkanOptions& opt) {
    const QsaScratchCounts c = qsa_scratch_counts(g, opt);
    return 4 * (uint64_t) (c.sel + c.steps + c.scores + c.partials);
}

/// What a layer of a step is: the weights of the layer's bundle and what the shared steps need of them.
template <typename Step>
struct Layer {
    Step& st;
    int l;
    Buffer wb;

    Span W(const std::string& name) const { return st.m.bundles->span(l, name, wb); }
    std::string N(const char* s) const { return layer_name(l, s); }
    /// The layer's weight by its suffix.
    Span weight(const char* suffix) const { return W(N(suffix)); }
    /// What the shared steps need: the device, the queue, the ops, the geometry and this layer's weights.
    template <typename I8>
    StepCtx ctx(const I8& i8) const {
        return StepCtx{st.dev, st.q, st.t, st.G, st.m.ropet, st.m.opt.max_cells, st.m.opt.kv_int8, [this](const char* s) { return weight(s); }, i8};
    }
};

/// The rows of the heads to norm and to rotate: the rows, the norm's weight, and where the normed rows go.
struct HeadNorm {
    Span x;              ///< the rows
    Span w;              ///< the norm's weight
    Span out;            ///< where the normed rows go
    Span pos;            ///< the rows' positions
    int rows = 1;        ///< the rows
    int heads = 0;       ///< the heads a row holds
    int head_dim = 0;    ///< the width of a head
};

/// The norm of a step's head rows and their rotation: the norm first, the rotation of the normed rows.
inline Outcome norm_and_rotate(const StepCtx& c, const HeadNorm& h) {
    Outcome o = c.t.rms_norm_rows(c.dev, c.q, h.x, h.w, h.rows * h.heads, h.head_dim, kEps, h.out);
    if (o.ok) o = c.t.rope(c.dev, c.q, {.x = h.out, .table = c.rope_table, .positions = h.pos, .rows = h.rows, .n_heads = h.heads, .head_dim = h.head_dim, .n_rot = c.G.NROT, .neox = true});
    return o;
}

/// The spans of the sparse-attention layer's steps: the layer's input, the keys, the queries, the outputs and the selection's scratch.
struct QsaRows {
    Span mixed;                      ///< the layer's input (the first half's output)
    Span idx_raw, kcur, kn, vcur;    ///< the indexer's key, the keys and the values
    Span qfull, qcur, qn, qi_raw, qi;///< the queries and the indexer's query
    Span attn, attn_g;               ///< the attention's output and the gated output
    Span blockout;                   ///< the layer's output
    Span pos;                        ///< the rows' positions
    Span sel, steps, scores, partials;///< the selection's scratch
    int rows = 1;                    ///< the rows: one for the one-token step, T for the window step
};

/// The weights of a hyper-connection half: the norm, the down and up codes with their scales, and the injection.
inline void hc_read_weights(backend::HcReadArgs& a, const char* half, const WeightOf& w) {
    a.w_norm = w((std::string(half) + "_norm.weight").c_str());
    a.down_codes = w((std::string(half) + "_down.weight").c_str());
    a.down_scales = w((std::string(half) + "_down.weight#scales").c_str());
    a.up_codes = w((std::string(half) + "_up.weight").c_str());
    a.up_scales = w((std::string(half) + "_up.weight#scales").c_str());
    a.w_inject = w((std::string(half) + "_inject.weight").c_str());
}

/// The new keys and values into the cells, and the indexer's keys into the pooled keys.
inline Outcome qsa_keys_and_values(const StepCtx& c, const QsaState& d, const QsaRows& r) {
    const Geo& G = c.G;
    Outcome o = c.i8("indexer.k_proj.weight", r.mixed, r.idx_raw, G.IDX, G.N);
    if (o.ok) o = c.i8("attn_k.weight", r.mixed, r.kcur, G.NKV * G.HD, G.N);
    if (o.ok) o = c.i8("attn_v.weight", r.mixed, r.vcur, G.NKV * G.HD, G.N);
    if (o.ok) o = norm_and_rotate(c, {.x = r.kcur, .w = c.weight("attn_k_norm.weight"), .out = r.kn, .pos = r.pos, .rows = r.rows, .heads = G.NKV, .head_dim = G.HD});
    if (o.ok)
        o = c.t.kv_append(c.dev, c.q, {.k_pool = d.kpool, .v_pool = d.vpool, .k_scale = d.kscale, .v_scale = d.vscale, .page_table = d.page_table, .pos = r.pos, .kcur = r.kn, .vcur = r.vcur,
                                       .rows = r.rows, .n_head_kv = G.NKV, .head_dim = G.HD, .page_size = G.PAGE, .banks = d.banks.k.empty() ? nullptr : &d.banks});
    if (o.ok)
        o = c.t.idx_key_append_pool(c.dev, c.q, {.raw = r.idx_raw, .pos = r.pos, .pos_base = 0, .gamma = c.weight("indexer.k_norm.weight"), .eps = kEps, .tail = d.tail, .dead = d.dead, .pooled = d.pooled,
                                                 .block_pos = d.block_pos, .rope_table = c.rope_table, .rows = r.rows, .idx_dim = G.IDX, .idx_block = G.IBLK, .n_rot = G.NROT, .max_cells = c.max_cells});
    return o;
}

/// The indexer's query: the projection, the norm and the rotation.
inline Outcome indexer_query(const StepCtx& c, const QsaRows& r) {
    const Geo& G = c.G;
    Outcome o = c.i8("indexer.q_proj.weight", r.mixed, r.qi_raw, G.INH * G.IDX, G.N);
    if (o.ok) o = norm_and_rotate(c, {.x = r.qi_raw, .w = c.weight("indexer.q_norm.weight"), .out = r.qi, .pos = r.pos, .rows = r.rows, .heads = G.INH, .head_dim = G.IDX});
    return o;
}

/// The queries: the projection, the copy of the first half of each head's row, the norm and the rotation; then the indexer's query the same way.
inline Outcome qsa_queries(const StepCtx& c, const QsaRows& r, const std::function<Outcome()>& copy_heads) {
    const Geo& G = c.G;
    Outcome o = c.i8("attn_q.weight", r.mixed, r.qfull, 2 * G.NH * G.HD, G.N);
    if (o.ok) o = copy_heads();
    if (o.ok) o = norm_and_rotate(c, {.x = r.qcur, .w = c.weight("attn_q_norm.weight"), .out = r.qn, .pos = r.pos, .rows = r.rows, .heads = G.NH, .head_dim = G.HD});
    if (o.ok) o = indexer_query(c, r);
    return o;
}

/// The score of every pooled block, for the queries.
inline Outcome qsa_block_scores(const StepCtx& c, const QsaState& d, const QsaRows& r, int max_blocks) {
    const Geo& G = c.G;
    return c.t.qsa_block_scores(c.dev, c.q, {.pooled = d.pooled, .dead = d.dead, .q_idx = r.qi, .steps = r.steps, .scores = r.scores, .nq = r.rows, .max_blocks = max_blocks,
                                             .pooled_stride = G.IDX, .idx_n_head = G.INH, .idx_dim = G.IDX, .idx_block = G.IBLK});
}

/// The attention over the selection, the output gate and the output projection.
inline Outcome qsa_attend(const StepCtx& c, const QsaState& d, const QsaRows& r) {
    const Geo& G = c.G;
    backend::QsaAttendArgs a;
    a.q = r.qn; a.k = d.kpool; a.v = d.vpool; a.banks = d.banks.k.empty() ? nullptr : &d.banks; a.page_table = d.page_table; a.sel = r.sel; a.partials = r.partials; a.out = r.attn;
    a.n_q = r.rows; a.n_head = G.NH; a.n_head_kv = G.NKV; a.head_dim = G.HD; a.page_size = G.PAGE; a.cap = G.WIDTH; a.chunk = 64;
    a.scale = 1.0f / std::sqrt((float) G.HD); a.int8 = c.kv_int8; a.k_scale = d.kscale; a.v_scale = d.vscale;
    Outcome o = c.t.qsa_attend_splitk(c.dev, c.q, a);
    if (o.ok) o = c.t.qsa_merge(c.dev, c.q, a);
    if (o.ok) o = c.t.qsa_gate_apply(c.dev, c.q, r.attn, r.qfull, r.attn_g, r.rows * G.NH, G.HD);
    if (o.ok) o = c.i8("attn_output.weight", r.attn_g, r.blockout, G.N, G.NH * G.HD);
    return o;
}

struct Core {
    backend::Device* dev = nullptr;
    Pack pack;
    offload::PackProfile profile{};
    std::unique_ptr<Geo> g;
    VulkanOptions opt;
    MemoryReport mem;
    std::unique_ptr<offload::LayerBundles> bundles;
    std::unique_ptr<offload::LayerRing> ring;
    std::unique_ptr<offload::ExpertHomes> homes;
    std::unique_ptr<offload::ExpertStream> stream;
    std::unique_ptr<offload::MoeHandoff> handoff;
    std::unique_ptr<offload::HostExperts> host;
    offload::HostHooks hooks;
    offload::PleRows ple;
    Arena shared;               // the scratch and the rotation table
    bool opened = false;
    bool batched = false;       // command batching was turned on on the device by open()
    bool batching_now = false;  // what the device is set to now (a decode step with experts on the host runs one command a submit; see VulkanOptions::batch_host_routed)
    /// The step's batching: on for the prompt's chunks and for a decode step with every expert on the card (routed on the device); a decode step that waits on the host every layer runs unbatched unless asked.
    void batching_for(bool decode) {
        if (!batched) return;
        const bool want = !decode || (handoff && handoff->device_routed()) || opt.batch_host_routed;
        if (want != batching_now && dev->set_batching(want).ok) batching_now = want;
    }
    struct Global { Buffer embed, head, mixer; } glob;
    std::vector<QsaScratch> qsa_scratch;   // [layer]
    std::vector<HcDev> hc;                 // [layer * 2 + half], then the final mixer
    Scratch1 one;
    BatchDev bt;
    Span ropet;
    PassRows pass;
    Seq seq;                    // the first conversation, and the only one unless VulkanOptions::sequences asks for more
    std::vector<std::unique_ptr<Seq>> more;   // the others
    size_t given = 0;           // of `more`, to a VulkanModel of their own (VulkanModel::open_beside)
    Seq* inside = &seq;         // whose `left` stands in one.logits, bt.logits and pass
    /// Before a pass of `s`, and before what its last pass left is read.
    void enter(Seq& s);
    StepTimes times;            // the host's time in step()
    std::unique_ptr<backend::OpDrafter> drafter;   // the pack's own (VulkanOptions::drafter), over `pass`; it goes first

    ~Core();
    /// The buffers the model made: given back in the order they were made (the drafter reads the model's buffers, the hand-off the experts')
    void give_back();
    /// The first failure of the model's own buffers: the reason the plan cannot run (empty: none)
    std::string alloc_failure() const;
    bool load_global(int group, Buffer& out, std::string& err);
    // open(): the pieces (vulkan_model_open.cpp)
    bool place_weights(const Groups& gr, std::string& err);
    bool place_experts(std::string& err);
    bool place_ple(std::string& err);
    void alloc_scratch();
    void alloc_batch_scratch();
    void alloc_seq(Seq& s);
    bool open_more(const std::string& path, const kernels::RopeScaling& scaling, std::string& err);
    bool open_rewind(Seq& s, const std::string& path, const kernels::RopeScaling& scaling, std::string& err);
    bool zero_state(Seq& s, std::string& err);
    bool select_kernels(std::string& err);
    std::string kernels_line;   ///< select_kernels' one line: what runs, what it promises, what the device refused, and why each form that is not on is off (startup() prints it)
    bool open_drafter(std::string& err);
    /// Layer l has read its attention half's rows into `mixed` [rows][N]: kept for the drafter where it asked for the layer before. Exact, one dispatch a kept layer, none for the others.
    Outcome keep_hidden(int l, const Span& mixed, int rows);
    // the cells of an attention layer, to and from the host (vulkan_model_cells.cpp)
    bool cells(Seq& s, int layer, backend::OpModel::CellPart part, uint64_t offset, uint8_t* to, const uint8_t* from, uint64_t bytes, std::string& err);
};

/// The arguments of one batched step.
struct BatchArgs {
    const int32_t* tokens;
    int rows;
    backend::HeadRows head;
    std::vector<float>* logits_out;
    std::vector<int>* greedy_out;
    StepTrace* trace;
};

/// One token (vulkan_model_step1.cpp) or a window of rows (vulkan_model_stepn.cpp) of the sequence `s`.
bool run_step(Core& m, Seq& s, int token, std::vector<float>* logits_out, int& greedy, std::string& err, StepTrace* trace);
bool run_step_batch(Core& m, Seq& s, const BatchArgs& a, std::string& err);

struct VulkanModel::Impl : Core {};

}  // namespace basalt::models::qwen4a3b
