// src/models/qwen4a3b/vulkan_model_open.cpp - VulkanModel::open: the pack is read and checked, the weights, the experts and the n-gram rows are placed, the scratch and the first
// conversation's state are allocated, the rewind log is opened. Each step of it is a function of Core (vulkan_model_core.hpp).
#include "vulkan_model_core.hpp"

#include "basalt/backend/rope_table.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::qwen4a3b {

// ---------------------------------------------------------------------------------------------------------------------------------- the buffers of an owner

Span Arena::fresh_f32(size_t n, float fill) { return f32_upload(std::vector<float>(n, fill)); }

// Each helper keeps the first failure it meets: a buffer that could not be made or filled leaves the arena's failure, and the reason is kept for the open to refuse with. A buffer that
// was made and could not be filled stays in the arena's own, so it is given back with the rest.
Span Arena::f32_upload(const std::vector<float>& v) {
    Buffer b;
    Outcome o = dev->alloc(v.size() * 4, false, b);
    if (o.ok) o = dev->upload(b, 0, v.data(), v.size() * 4, dev->queue());
    Span s;
    s.buf = b;
    s.count = v.size();
    if (!o.ok) {
        note(o);
        if (b.id == 0) s.buf = Buffer{};   // nothing was made: the span is empty
    }
    owned.push_back(s);
    return s;
}

Span Arena::i32_fresh(size_t n) {
    const std::vector<int32_t> v(n, 0);
    Buffer b;
    Outcome o = dev->alloc(n * 4, false, b);
    if (o.ok) o = dev->upload(b, 0, v.data(), n * 4, dev->queue());
    Span s;
    s.buf = b;
    s.count = n;
    s.dtype = Dtype::I32;
    if (!o.ok) {
        note(o);
        if (b.id == 0) s.buf = Buffer{};
    }
    owned.push_back(s);
    return s;
}

Span Arena::bytes_fresh(uint64_t bytes, Dtype t, uint64_t count) {
    const std::vector<uint8_t> v((size_t) bytes, 0);
    Buffer b;
    Outcome o = dev->alloc((bytes + 3) / 4 * 4, false, b);
    if (o.ok) o = dev->upload(b, 0, v.data(), (size_t) bytes, dev->queue());
    Span s;
    s.buf = b;
    s.count = count;
    s.dtype = t;
    if (!o.ok) {
        note(o);
        if (b.id == 0) s.buf = Buffer{};
    }
    owned.push_back(s);
    return s;
}

void Arena::release() {
    if (dev != nullptr)
        for (Span& s : owned) dev->free(s.buf);
    owned.clear();
    why.clear();   // the next open starts without this one's failure
}

Core::~Core() {
    if (dev == nullptr) return;
    give_back();
}

// the model's buffers: given back in the order they were made (the drafter reads the model's buffers, the hand-off the experts')
void Core::give_back() {
    if (dev == nullptr) return;
    drafter.reset();   // it reads the model's buffers
    if (batched) (void) dev->set_batching(false);   // the device is left as it was found
    handoff.reset();
    host.reset();
    stream.reset();
    ring.reset();
    (void) dev->sync();
    seq.rewind.close();
    seq.mem.release();
    for (const std::unique_ptr<Seq>& s : more) {
        s->rewind.close();
        s->mem.release();
    }
    shared.release();
    for (Buffer* b : {&glob.embed, &glob.head, &glob.mixer})
        if (b->id) dev->free(*b);
}

// the first failure of the model's own buffers: the reason the plan cannot run (empty: none)
std::string Core::alloc_failure() const {
    if (!shared.why.empty()) return shared.why;
    if (!seq.mem.why.empty()) return seq.mem.why;
    for (const std::unique_ptr<Seq>& s : more)
        if (!s->mem.why.empty()) return s->mem.why;
    return {};
}

bool Core::load_global(int group, Buffer& out, std::string& err) {
    const uint64_t n = bundles->bytes(group);
    Outcome o = dev->alloc(n, false, out);
    if (!o.ok) { err = "the device has no room for group " + std::to_string(group) + " (" + gib(n) + "): " + o.why; return false; }
    std::vector<uint8_t> host_bytes((size_t) n);
    o = bundles->fill(group, host_bytes.data(), n);
    if (o.ok) o = dev->upload(out, 0, host_bytes.data(), n, dev->queue());
    if (!o.ok) { err = o.why; return false; }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------- the checks

namespace {

// the pack, the geometry, the options and the ops the device must have; the device's limits fill the options' zeros
bool check_start(Core& m, backend::Device& device, const std::string& path, std::string& err) {
    if (!offload::read_pack(path, m.profile, m.pack, err)) return false;
    const std::string why = refusal(m.pack);
    if (!why.empty()) { err = why; return false; }
    m.g.reset(new Geo(m.profile));
    const VulkanOptions& options = m.opt;
    if (options.prefill_chunk < 1 || options.prefill_chunk > kMaxPrefillChunk) { err = "prefill_chunk " + std::to_string(options.prefill_chunk) + " must be 1 to " + std::to_string(kMaxPrefillChunk) + " (the hand-off's plan holds " + std::to_string(offload::kHandoffMaxPairs) + " pairs)"; return false; }
    if (const int least = offload::min_context_cells(m.profile); options.max_cells < least || options.max_cells % 4 != 0) {
        err = "max_cells " + std::to_string(options.max_cells) + " must be a multiple of 4 and at least " + std::to_string(least);
        return false;
    }
    if (!plan_memory(m.pack, options, m.mem, err)) return false;
    const backend::Workload w = workload_of(m.pack, options);
    const backend::OpsSummary have = backend::summarize_ops(device.ops());
    std::string missing;
    for (const std::string& op : w.ops)
        if (std::find(have.missing.begin(), have.missing.end(), op) != have.missing.end()) missing += (missing.empty() ? "" : ", ") + op;
    if (!missing.empty()) { err = "the device " + device.desc().name + " lacks ops the model calls: " + missing; return false; }
    return true;
}

/// The scales of an NVFP4 blob's three matrices, f32 in its last 16 bytes: the coded experts are not started on one that is not finite (every block scale the format has is in range).
bool finite_tail(const uint8_t* blob, uint64_t bytes) {
    float scale[3];
    if (bytes < 16) return false;
    std::memcpy(scale, blob + bytes - 16, sizeof scale);
    return std::isfinite(scale[0]) && std::isfinite(scale[1]) && std::isfinite(scale[2]);
}

// the bytes of every expert, from the pack's file into its RAM place
bool read_expert_blobs(Core& m, std::string& err) {
    const Geo& G = *m.g;
    const offload::PackSection* sec = m.pack.section("experts");
    const core::FileRange r(sec->span.path, sec->span.offset, sec->span.bytes);
    for (int l = 0; l < G.L; ++l)
        for (int e = 0; e < G.E; ++e) {
            uint8_t* dst = m.stream->ram_ptr(l, e);
            if (dst == nullptr) { err = "no RAM place for layer " + std::to_string(l) + " expert " + std::to_string(e); return false; }
            if (!core::read_range_at(r, m.pack.experts.blob_offset(l, e), dst, m.pack.experts.blob_size(l, e), err)) return false;
            if (m.dev->coded_experts() && !finite_tail(dst, m.pack.experts.blob_size(l, e))) {
                err = "layer " + std::to_string(l) + " expert " + std::to_string(e) + " has a matrix scale that is not finite: the fp16 expert kernel does not run on this pack";
                return false;
            }
        }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------- the weights and the experts

bool Core::place_weights(const Groups& gr, std::string& err) {
    const Geo& G = *g;
    bundles.reset(new offload::LayerBundles(pack, gr.count));
    Outcome o = build_bundles(pack, G, *bundles);
    if (!o.ok) { err = o.why; return false; }
    ring.reset(new offload::LayerRing(*dev));
    offload::LayerRingOptions ro;
    ro.slots = opt.ring_slots;
    ro.budget_bytes = opt.layer_budget_bytes;
    o = ring->open(layer_sizes(*bundles, G), *bundles, ro);
    if (!o.ok) { err = "the layer ring: " + o.why; return false; }
    return load_global(gr.embed, glob.embed, err) && load_global(gr.head, glob.head, err) && load_global(gr.mixer, glob.mixer, err);
}

// the homes, the stream with every expert in its RAM place, the hand-off and the host's pool
bool Core::place_experts(std::string& err) {
    const Geo& G = *g;
    offload::Spec spec;
    spec.n_layers = G.L;
    spec.n_expert = G.E;
    spec.card_slots = std::min(opt.expert_card_slots, G.E);
    spec.homes = offload::ExpertHomes::plan(offload::Budgets::all_in_ram(G.E, spec.card_slots));
    uint64_t blob = 0;
    for (int l = 0; l < G.L; ++l)
        for (int e = 0; e < G.E; ++e) {
            spec.expert_bytes.push_back(pack.experts.blob_size(l, e));
            blob = std::max(blob, pack.experts.blob_size(l, e));
        }
    homes.reset(new offload::ExpertHomes(spec));
    stream.reset(new offload::ExpertStream(*dev, *homes));
    Outcome o = stream->open();
    if (!o.ok) { err = "the expert stream: " + o.why; return false; }
    if (!read_expert_blobs(*this, err)) return false;
    if (!(o = stream->seed()).ok) { err = "seeding the card's experts: " + o.why; return false; }
    offload::HandoffConfig hc;
    hc.rows_max = std::max(1, opt.prefill_chunk);
    hc.k = G.TOP;
    hc.n_embd = G.N;
    hc.n_ff = G.FF;
    hc.n_expert = G.E;
    const bool stq = stq_experts(pack);
    std::vector<int> types;   // the PAIR1 type of every expert, [layer * E + expert]: each from its own line of the pack's layout
    if (stq)
        for (int l = 0; l < G.L; ++l)
            for (int e = 0; e < G.E; ++e) types.push_back(pack.experts.blob_gu_type(l, e));
    hc.device_routing = opt.device_routing;
    hc.false_ids_for_test = opt.false_ids_for_test;
    hc.fmt = stq ? backend::ExpertFormat::Stq : backend::ExpertFormat::Nvfp4;
    hc.blob_bytes = stq ? 0 : blob;
    hc.expert_types = types;
    hc.serialize = opt.serialize;
    hc.act_f16 = opt.expert_act_f16;
    handoff.reset(new offload::MoeHandoff(*dev, *homes, *stream, hc));
    if (!(o = handoff->open()).ok) { err = "the hand-off: " + o.why; return false; }
    offload::HostExpertsSpec hs;
    hs.fmt = hc.fmt;
    hs.n_expert = G.E;
    hs.expert_types = types;
    hs.n_embd = G.N;
    hs.n_ff = G.FF;
    hs.rows_max = std::max(1, opt.prefill_chunk);
    hs.workers = opt.host_workers;
    host.reset(new offload::HostExperts(*stream, hs));
    if (!(o = host->open()).ok) { err = "the host's experts: " + o.why; return false; }
    hooks = host->hooks();
    return true;
}

// the n-gram table's rows
bool Core::place_ple(std::string& err) {
    offload::PleRowsOptions po;
    po.mode = opt.ple_io;
    if (!ple.open(pack, po, err)) return false;
    if ((int) ple.dim() * offload::kPleHeads != g->N) { err = "the n-gram rows are " + std::to_string(ple.dim()) + " values, sixteen of them must make the hidden size " + std::to_string(g->N); return false; }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------- the scratch

void Core::alloc_scratch() {
    const Geo& G = *g;
    Arena& a = shared;
    qsa_scratch.resize((size_t) G.L);
    const QsaScratchCounts counts = qsa_scratch_counts(G, opt);
    for (int l = 0; l < G.L; ++l) {
        if (!G.qsa(l)) continue;
        QsaScratch& q = qsa_scratch[(size_t) l];
        q.sel = a.i32_fresh(counts.sel);
        q.steps = a.i32_fresh(counts.steps);
        q.scores = a.fresh_f32(counts.scores);
        q.partials = a.fresh_f32(counts.partials);
    }
    hc.resize((size_t) G.L * 2 + 1);
    for (HcDev& d : hc) {
        d.scratch = a.fresh_f32(backend::hc_read_scratch_floats(G.N, G.HC, G.LR));
        d.mixed = a.fresh_f32((size_t) G.N);
        d.inject = a.fresh_f32((size_t) G.HC);
    }
    Scratch1& s = one;
    s.R = a.fresh_f32((size_t) G.D); s.emb_row = a.fresh_f32((size_t) G.N); s.ple_emb = a.fresh_f32((size_t) G.N);
    s.tok_id = a.i32_fresh(1); s.pos_id = a.i32_fresh(1); s.logits_r = a.fresh_f32((size_t) G.E); s.blockout = a.fresh_f32((size_t) G.N);
    s.qkv = a.fresh_f32((size_t) G.C); s.z = a.fresh_f32((size_t) G.VD); s.hh = a.fresh_f32((size_t) G.C); s.gate = a.fresh_f32((size_t) G.HV);
    s.beta = a.fresh_f32((size_t) G.HV); s.y = a.fresh_f32((size_t) G.VD);
    s.idx_raw = a.fresh_f32((size_t) G.IDX); s.kcur = a.fresh_f32((size_t) G.NKV * G.HD); s.kn = a.fresh_f32((size_t) G.NKV * G.HD); s.vcur = a.fresh_f32((size_t) G.NKV * G.HD);
    s.qfull = a.fresh_f32((size_t) 2 * G.NH * G.HD); s.qcur = a.fresh_f32((size_t) G.NH * G.HD); s.qn = a.fresh_f32((size_t) G.NH * G.HD);
    s.qi_raw = a.fresh_f32((size_t) G.INH * G.IDX); s.qi = a.fresh_f32((size_t) G.INH * G.IDX);
    s.attn = a.fresh_f32((size_t) G.NH * G.HD); s.attn_g = a.fresh_f32((size_t) G.NH * G.HD);
    s.g1 = a.fresh_f32((size_t) G.FF); s.u1 = a.fresh_f32((size_t) G.FF); s.hsh = a.fresh_f32((size_t) G.FF); s.sh = a.fresh_f32((size_t) G.N);
    s.sl = a.fresh_f32(1); s.zero_n = a.fresh_f32((size_t) G.N); s.shg = a.fresh_f32((size_t) G.N);
    s.mixed_f = a.fresh_f32((size_t) G.N); s.logits = a.fresh_f32((size_t) G.V); s.tok_out = a.i32_fresh(1);
    s.pscratch = a.fresh_f32(backend::ple_scratch_floats(G.N, G.HC));
    if (opt.prefill_chunk >= 2) alloc_batch_scratch();
    if (!opt.hidden_layers.empty()) pass.hidden = shared.fresh_f32((size_t) hidden_floats(*g, opt));
}

// the rows of step_batch
void Core::alloc_batch_scratch() {
    const Geo& G = *g;
    Arena& m = shared;
    const size_t Tm = (size_t) opt.prefill_chunk;
    BatchDev& b = bt;
    b.R = m.fresh_f32(Tm * G.D); b.emb = m.fresh_f32(Tm * G.N); b.ple_emb = m.fresh_f32(Tm * G.N); b.tok = m.i32_fresh(Tm); b.pos = m.i32_fresh(Tm); b.steps = m.i32_fresh(Tm * 4);
    b.mixed = m.fresh_f32(Tm * G.N); b.hcs = m.fresh_f32((size_t) backend::hc_read_scratch_floats(G.N, G.HC, G.LR, (int) Tm));
    b.inj0 = m.fresh_f32(Tm * G.HC); b.inj1 = m.fresh_f32(Tm * G.HC); b.logits_r = m.fresh_f32(Tm * G.E); b.blockout = m.fresh_f32(Tm * G.N);
    b.qkv = m.fresh_f32(Tm * G.C); b.z = m.fresh_f32(Tm * G.VD); b.hh = m.fresh_f32(Tm * G.C); b.gate = m.fresh_f32(Tm * G.HV); b.beta = m.fresh_f32(Tm * G.HV); b.y = m.fresh_f32(Tm * G.VD);
    b.idx_raw = m.fresh_f32(Tm * G.IDX); b.kcur = m.fresh_f32(Tm * G.NKV * G.HD); b.kn = m.fresh_f32(Tm * G.NKV * G.HD); b.vcur = m.fresh_f32(Tm * G.NKV * G.HD);
    b.qfull = m.fresh_f32(Tm * 2 * G.NH * G.HD); b.qcur = m.fresh_f32(Tm * G.NH * G.HD); b.qn = m.fresh_f32(Tm * G.NH * G.HD);
    b.qi_raw = m.fresh_f32(Tm * G.INH * G.IDX); b.qi = m.fresh_f32(Tm * G.INH * G.IDX); b.attn = m.fresh_f32(Tm * G.NH * G.HD); b.attn_g = m.fresh_f32(Tm * G.NH * G.HD);
    b.g1 = m.fresh_f32(Tm * G.FF); b.u1 = m.fresh_f32(Tm * G.FF); b.hsh = m.fresh_f32(Tm * G.FF); b.sh = m.fresh_f32(Tm * G.N); b.sl = m.fresh_f32(Tm);
    b.zero = m.fresh_f32(Tm * G.N); b.shg = m.fresh_f32(Tm * G.N); b.mixed_f = m.fresh_f32(Tm * G.N); b.tok_out = m.i32_fresh(Tm);   // b.logits [rows][vocab]: when a window first asks for every row's head (WindowStep::head_all)
    b.sel = m.i32_fresh(Tm * (1 + (size_t) G.WIDTH)); b.scores = m.fresh_f32(Tm * ((size_t) opt.max_cells / G.IBLK + 2));
    b.partials = m.fresh_f32(backend::qsa_attend_scratch_floats((int) Tm, G.WIDTH, 64, G.NH, G.HD));
    if (const int rows = ngram_rows((int) Tm); rows > 0) b.ngram = m.fresh_f32((size_t) rows * backend::ple_scratch_floats(G.N, G.HC));
}

// ---------------------------------------------------------------------------------------------------------------------------------- one conversation's state

namespace {

// an attention layer's K and V pools (one buffer each, or banks of whole pages above one binding) and, for int8, their scales
void alloc_pools(Core& m, Arena& a, QsaState& q, const KvPlan& kvp) {
    const Geo& G = *m.g;
    const uint64_t page_vals = (uint64_t) G.NKV * G.PAGE * G.HD;
    const uint64_t total_pages = (uint64_t) (m.opt.max_cells / G.PAGE);
    const uint64_t pool_vals = total_pages * page_vals;
    const uint64_t vb = m.opt.kv_int8 ? 1 : 2;               // bytes a cached value takes
    const Dtype vt = m.opt.kv_int8 ? Dtype::U8 : Dtype::F16;   // the pools hold int8 codes, or halves
    if (kvp.banks <= 1) {
        q.kpool = a.bytes_fresh(pool_vals * vb, vt, pool_vals);
        q.vpool = a.bytes_fresh(pool_vals * vb, vt, pool_vals);
    } else {   // the pools above one binding: banks of whole pages
        q.banks.pages_per_bank = kvp.pages_per_bank;
        for (uint64_t first = 0; first < total_pages; first += (uint64_t) kvp.pages_per_bank) {
            const uint64_t n = std::min<uint64_t>((uint64_t) kvp.pages_per_bank, total_pages - first) * page_vals;
            q.banks.k.push_back(a.bytes_fresh(n * vb, vt, n));
            q.banks.v.push_back(a.bytes_fresh(n * vb, vt, n));
        }
    }
    if (m.opt.kv_int8) {   // one f16 scale per 64 values, [page][kv head][row][head_dim / 64], for the whole pool (the banks are cut by whole pages)
        q.kscale = a.bytes_fresh(pool_vals / 64 * 2, Dtype::F16, pool_vals / 64);
        q.vscale = a.bytes_fresh(pool_vals / 64 * 2, Dtype::F16, pool_vals / 64);
    }
}

}  // namespace

void Core::alloc_seq(Seq& s) {
    const Geo& G = *g;
    Arena& a = s.mem;
    a.dev = dev;
    s.qsa.resize((size_t) G.L);
    s.gdn.resize((size_t) G.L);
    const KvPlan kvp = kv_plan(G, opt);
    s.pages.resize((size_t) opt.max_cells / G.PAGE);   // the identity table: page p of the sequence is page p of the pool
    for (size_t i = 0; i < s.pages.size(); ++i) s.pages[i] = (int32_t) i;
    for (int l = 0; l < G.L; ++l) {
        if (!G.qsa(l)) {
            s.gdn[(size_t) l].state = a.fresh_f32((size_t) G.S * G.HV * G.S);
            s.gdn[(size_t) l].hist = a.fresh_f32((size_t) G.C * 3);
            continue;
        }
        QsaState& q = s.qsa[(size_t) l];
        alloc_pools(*this, a, q, kvp);
        q.page_table = a.i32_fresh(s.pages.size());
        a.note(dev->upload(q.page_table.buf, 0, s.pages.data(), s.pages.size() * 4, dev->queue()));
        q.tail = a.fresh_f32((size_t) (G.IBLK - 1) * G.IDX);
        q.dead = a.fresh_f32((size_t) G.IDX);
        q.pooled = a.fresh_f32((size_t) (opt.max_cells / G.IBLK + 2) * G.IDX);
        q.block_pos = a.i32_fresh(1);
    }
    s.phist = a.fresh_f32((size_t) G.D * backend::kPleHistoryRows);
}

// the rewind log of a sequence: its running state, the n-gram history and the rotation table
bool Core::open_rewind(Seq& s, const std::string& path, const kernels::RopeScaling& scaling, std::string& err) {
    const Geo& G = *g;
    std::vector<RewindLayer> running((size_t) G.L);
    for (int l = 0; l < G.L; ++l) {
        running[(size_t) l].sparse = G.qsa(l);
        if (G.qsa(l)) { running[(size_t) l].tail = s.qsa[(size_t) l].tail; running[(size_t) l].dead = s.qsa[(size_t) l].dead; }
        else { running[(size_t) l].state = s.gdn[(size_t) l].state; running[(size_t) l].hist = s.gdn[(size_t) l].hist; }
    }
    // the pack by its path, the rotation the pooled keys were made with and the form of the K/V the state came from: a checkpoint of another is refused
    const uint64_t identity = std::hash<std::string>{}(path + "|" + rope_text(scaling, opt.kv_int8 ? "int8" : "fp16"));
    const Outcome r = s.rewind.open(*dev, rewind_shape(G, opt), std::move(running), s.phist, ropet, opt.rewind_windows, identity);
    if (!r.ok) { err = r.why; return false; }
    return true;
}

// the sequences after the first: each its cells, its state, its undo log and the place of its step's logits (a window's rows' come when one first asks for them)
bool Core::open_more(const std::string& path, const kernels::RopeScaling& scaling, std::string& err) {
    if (opt.sequences < 1) { err = std::to_string(opt.sequences) + " sequences: a model holds one or more"; return false; }
    for (int i = 1; i < opt.sequences; ++i) {
        more.push_back(std::make_unique<Seq>());
        Seq& s = *more.back();
        alloc_seq(s);
        s.left.step_logits = s.mem.fresh_f32((size_t) g->V);
        const bool room = std::all_of(s.mem.owned.begin(), s.mem.owned.end(), [](const Span& x) { return x.buf.id != 0; });
        if (!room) { err = "the device has no room for sequence " + std::to_string(i + 1) + " of " + std::to_string(opt.sequences); return false; }
        if (!open_rewind(s, path, scaling, err) || !zero_state(s, err)) return false;
    }
    return true;
}

// the alternative kernel forms (backend::KernelChoices), when an option asks for one: the device selects them and says what it did
/// The choices of the options: what a form asks for on top of the device's defaults (an option only ever turns a form on).
static backend::KernelChoices asked_choices(const VulkanOptions& o, backend::KernelChoices kc) {
    kc.hazard_barriers = kc.hazard_barriers || o.hazard_barriers;
    kc.argmax_split = kc.argmax_split || o.argmax_split;
    kc.route_rank = kc.route_rank || o.route_rank;
    kc.act_lanes = kc.act_lanes || o.act_lanes;
    kc.fusion = kc.fusion || o.fusion;
    kc.expert_rows = o.expert_rows != 0 ? o.expert_rows : kc.expert_rows;
    kc.dense_rows = kc.dense_rows || o.dense_rows;
    kc.dense_tokens = kc.dense_tokens || o.dense_tokens;
    kc.dense_tokens_min_rows = o.dense_tokens_min_rows;
    kc.dense_matrix = kc.dense_matrix || o.dense_matrix;
    kc.int8_matrix = kc.int8_matrix || o.int8_matrix;
    kc.shuffle_tree = kc.shuffle_tree || o.shuffle_tree;
    kc.attend_lanes = kc.attend_lanes || o.attend_lanes;
    kc.flush_layers = o.flush_layers != 0 ? o.flush_layers : kc.flush_layers;
    kc.ple_late = kc.ple_late || o.ple_late;
    kc.expert_one_token = kc.expert_one_token || o.expert_one_token;
    return kc;
}

static bool asks_any(const backend::KernelChoices& c) {
    return c.expert_kernel != backend::ExpertKernel::Plain || c.expert_rows != 0 || c.dense_rows || c.dense_tokens || c.dense_matrix || c.int8_matrix || c.shuffle_tree || c.attend_lanes || c.hazard_barriers || c.argmax_split || c.route_rank || c.act_lanes || c.fusion || c.flush_layers != 0 || c.ple_late || c.expert_one_token;
}

// the kernel forms (backend::KernelChoices): the device's defaults (the proven forms it can take), plus what the options ask for, minus what kernels_off turns off; the device selects them and
// says what it did. One place decides, for model_run, the program and the server alike.
bool Core::select_kernels(std::string& err) {
    std::string why;
    backend::KernelChoices kc = asked_choices(opt, dev->default_kernels(&why));
    kc.expert_kernel = opt.expert_kernel;
    kc.expert_format = stq_experts(pack) ? backend::ExpertFormat::Stq : backend::ExpertFormat::Nvfp4;
    kc.expert_n_embd = g->N;
    kc.expert_n_ff = g->FF;
    if (opt.expert_act_f16 && kc.expert_kernel == backend::ExpertKernel::Auto) {   // the coded experts round the activations themselves; by name the hand-off refuses the two together
        std::printf("the f16 expert activations go with the plain expert kernel only: it runs\n");
        kc.expert_kernel = backend::ExpertKernel::Plain;
    }
    const backend::Outcome off = backend::kernel_choices_off(kc, opt.kernels_off);
    if (!off.ok) { err = off.why; return false; }
    opt.flush_layers = kc.flush_layers;   // the model runs these three itself: they are decided here, with the others
    opt.ple_late = kc.ple_late;
    opt.fusion = kc.fusion;
    std::string said;
    const backend::Outcome ko = dev->select_kernels(kc, &said);
    if (!ko.ok && asks_any(kc)) { err = "the kernel choices: " + ko.why; return false; }
    if (ko.ok) kernels_line = said + (why.empty() ? "" : " | " + why) + (opt.kernels_off.empty() ? "" : " | turned off by --kernels-off " + opt.kernels_off);
    return true;   // startup() prints kernels_line
}

// ---------------------------------------------------------------------------------------------------------------------------------- open

// the model's open: the pack is read and checked, the weights, the experts and the n-gram rows are placed, the scratch and the first conversation's state are allocated, the rewind log is
// opened and the drafter read. Every buffer it makes is given back when it fails.
static bool open_model(Core& m, backend::Device& device, const offload::PackProfile& profile, const std::string& path, const VulkanOptions& options_in, std::string& err) {
    m.dev = &device;
    m.shared.dev = &device;
    m.opt = options_in;
    if (m.opt.binding_range_bytes == 0) m.opt.binding_range_bytes = device.desc().caps.max_storage_range_bytes;
    if (m.opt.allocation_limit_bytes == 0) m.opt.allocation_limit_bytes = device.desc().caps.max_buffer_bytes;
    m.profile = profile;
    if (!check_start(m, device, path, err)) return false;
    if (!m.select_kernels(err)) return false;   // before the hand-off opens: it makes the scratch of the expert kernel that runs, and a refusal comes before the pack is read
    if (!m.place_weights(Groups(*m.g), err) || !m.place_experts(err) || !m.place_ple(err)) return false;
    m.alloc_seq(m.seq);
    m.alloc_scratch();
    if (const std::string why = m.alloc_failure(); !why.empty()) {
        err = "the model's own buffers: " + why;   // a buffer that could not be made or filled leaves the model unusable
        return false;
    }
    kernels::RopeScaling scaling;
    if (!resolve_rope(path, m.profile, m.opt, scaling, err)) return false;
    std::printf("%s\n", rope_text(scaling, "from the model file's rope keys").c_str());
    m.ropet = m.shared.f32_upload(backend::build_rope_table(scaling, m.g->NROT, m.opt.max_cells + 8));
    if (!m.open_rewind(m.seq, path, scaling, err) || !m.zero_state(m.seq, err) || !m.open_more(path, scaling, err)) return false;
    if (const std::string why = m.alloc_failure(); !why.empty()) {
        err = "the model's own buffers: " + why;
        return false;
    }
    // the step's commands are submitted in batches, not one by one (a device that does not batch says so, and the step runs as it always did)
    if (m.opt.batch_commands) m.batched = device.set_batching(true).ok;
    m.opt.batch_commands = m.batched;   // what the device does, not what was asked: the start line says it
    m.batching_now = m.batched;
    if (!m.open_drafter(err)) return false;
    m.opened = true;
    return true;
}

bool VulkanModel::open(backend::Device& device, const offload::PackProfile& profile, const std::string& path, const VulkanOptions& options_in, std::string& err) {
    Core& m = *impl_;
    if (m.opened) { err = "already open"; return false; }
    err.clear();
    if (!open_model(m, device, profile, path, options_in, err)) {
        m.give_back();   // every buffer made until then is given back: a refused open leaves nothing on the device
        if (err.empty()) err = "the device refused a buffer or a copy of the model and gave no reason";
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4a3b
