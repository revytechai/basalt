// src/models/qwen4a3b/vulkan_model.cpp - Qwen4-35B-A3B on the backend interface (see include/basalt/models/qwen4a3b/vulkan_model.hpp): the model's public face.
//
// The token path is the engine's decode (src/models/qwen4exp/decode/layer_run.cpp, read and not changed):
//   embedding (Q8_0 rows) broadcast to the hyper-connection streams; per layer: [layer 1: the n-gram block on the stack], hc_read of the attention half, the block
//   (delta-net: qkv, z, alpha/beta, conv/SiLU/L2, the recurrence; sparse: the indexer's raw key, K and V, the cache append and pooling, the query, the indexer's query,
//   block scores and selection, attention, the gate, the output projection), hc_write, hc_read of the feed-forward half, the router, the experts (the card's through the
//   banked ops, the host's through the CPU pool) and the shared expert, hc_write; then the final mixer (no injection), the int8 head on its output and the pick.
// The hyper-connection read's output goes straight into the block: hc_attn_norm / hc_ffn_norm are the per-stream norm weights inside the read, not a further norm.
//
// The files: vulkan_model_core.hpp (the model's parts: Core, Seq), _plan.cpp (the pack and the options, no device), _open.cpp (placing it), _step1.cpp (one token), _stepn.cpp (a
// window of rows), _cells.cpp (a sequence's cells to the host); this file holds the calls that read or change a sequence's own state.
#include "vulkan_model_core.hpp"

#include <algorithm>
#include <sstream>
#include <utility>

namespace basalt::models::qwen4a3b {

namespace {

// from the span's own place on: a delta-net layer's history can stand behind its state in one buffer (RewindLog::place)
Outcome zero_bytes(Core& m, const Span& s, uint64_t bytes) {
    const uint64_t element = s.dtype == Dtype::U8 ? 1 : s.dtype == Dtype::F16 || s.dtype == Dtype::BF16 ? 2 : 4;   // f32 and i32
    std::vector<uint8_t> z((size_t) bytes, 0);
    return m.dev->upload(s.buf, s.offset * element, z.data(), (size_t) bytes, m.dev->queue());
}

// an attention layer's cells and pooled keys of a sequence, as they are before its first token
Outcome zero_attention(Core& m, const QsaState& q) {
    const Geo& G = *m.g;
    const VulkanOptions& opt = m.opt;
    const uint64_t vb = opt.kv_int8 ? 1 : 2;   // bytes a cached value takes (a code or a half)
    const uint64_t pool = (uint64_t) (opt.max_cells / G.PAGE) * G.NKV * G.PAGE * G.HD * vb;
    Outcome o;
    if (q.banks.k.empty()) {
        o = zero_bytes(m, q.kpool, pool);
        if (o.ok) o = zero_bytes(m, q.vpool, pool);
    }
    for (size_t b = 0; b < q.banks.k.size() && o.ok; ++b) {
        o = zero_bytes(m, q.banks.k[b], q.banks.k[b].count * vb);
        if (o.ok) o = zero_bytes(m, q.banks.v[b], q.banks.v[b].count * vb);
    }
    if (opt.kv_int8 && o.ok) {   // the scales of an unwritten cell are 0: it reads as 0
        o = zero_bytes(m, q.kscale, q.kscale.count * 2);
        if (o.ok) o = zero_bytes(m, q.vscale, q.vscale.count * 2);
    }
    if (o.ok) o = zero_bytes(m, q.tail, (uint64_t) (G.IBLK - 1) * G.IDX * 4);
    if (o.ok) o = zero_bytes(m, q.dead, (uint64_t) G.IDX * 4);
    if (o.ok) o = zero_bytes(m, q.pooled, (uint64_t) (opt.max_cells / G.IBLK + 2) * G.IDX * 4);
    return o;
}

}  // namespace

bool Core::zero_state(Seq& s, std::string& err) {
    const Geo& G = *g;
    s.logits_fresh = false;
    Outcome o;
    for (int l = 0; l < G.L && o.ok; ++l) {
        if (G.qsa(l)) {
            o = zero_attention(*this, s.qsa[(size_t) l]);
            continue;
        }
        const RewindLog::Place at = s.rewind.place(l);
        o = zero_bytes(*this, at.state, (uint64_t) G.S * G.HV * G.S * 4);
        if (o.ok) o = zero_bytes(*this, at.hist, (uint64_t) G.C * 3 * 4);
    }
    if (o.ok) o = zero_bytes(*this, s.phist, (uint64_t) G.D * backend::kPleHistoryRows * 4);
    if (!o.ok) { err = o.why; return false; }
    s.pos = 0;
    s.tokens.clear();
    s.rewind.clear();
    return true;
}

void Core::enter(Seq& s) {
    if (&s == inside) return;
    const auto trade = [this](Left& of) {
        std::swap(of.step_logits, one.logits);
        std::swap(of.row_logits, bt.logits);
        std::swap(of.pass, pass);
    };
    trade(inside->left);   // what stands here goes home, and what `s` left comes in
    trade(s.left);
    inside = &s;
}

VulkanModel::VulkanModel() : impl_(new Impl), seq_(&impl_->seq) {}
VulkanModel::~VulkanModel() = default;
bool VulkanModel::open_beside(VulkanModel& first, std::string& err) {
    if (impl_->opened) { err = "already open"; return false; }
    Core& m = *first.impl_;
    if (!m.opened) { err = "the model is not open"; return false; }
    if (m.given == m.more.size()) {
        err = "every one of the model's " + std::to_string(m.more.size() + 1) + " sequences is in use (VulkanOptions::sequences)";
        return false;
    }
    impl_ = first.impl_;
    seq_ = m.more[m.given++].get();
    return true;
}
std::unique_ptr<backend::OpModel> VulkanModel::beside(std::string& err) {
    auto other = std::make_unique<VulkanModel>();
    if (!other->open_beside(*this, err)) return nullptr;
    return other;
}
bool VulkanModel::is_open() const { return impl_->opened; }
int VulkanModel::position() const { return seq_->pos; }
int VulkanModel::vocab() const { return impl_->g ? impl_->g->V : 0; }
bool VulkanModel::last_logits(std::vector<float>& out, std::string& err) {
    Core& m = *impl_;
    if (!m.opened || !seq_->logits_fresh) { err = "the last step left no logits"; return false; }
    m.enter(*seq_);
    out.assign((size_t) m.g->V, 0.0f);
    (void) m.dev->sync();
    const Outcome o = m.dev->download(m.one.logits.buf, 0, out.data(), (size_t) m.g->V * 4, m.dev->queue());
    if (!o.ok) { err = "reading the logits: " + o.why; return false; }
    return true;
}
Outcome Core::keep_hidden(int l, const Span& mixed, int rows) {
    const uint64_t N = (uint64_t) g->N, kept = opt.hidden_layers.size();
    Outcome o;
    if (pass.hidden.count == 0) return o;   // a sequence whose rows no drafter reads
    for (uint64_t k = 0; k < kept && o.ok; ++k) {
        if (opt.hidden_layers[k] + 1 != l) continue;
        Span to = pass.hidden;
        to.offset += k * N;
        to.count -= k * N;
        o = dev->ops().copy_rows(*dev, dev->queue(), to, mixed, rows, (int) N, (int) (kept * N), (int) N);
    }
    return o;
}
VulkanModel::LastPass VulkanModel::last_pass() const {
    impl_->enter(*seq_);
    const PassRows& p = impl_->pass;
    if (p.hidden.count == 0 || p.tokens.empty()) return {};
    return {p.hidden, p.tokens.data(), (int) p.tokens.size()};
}
bool VulkanModel::row_logits(int row, std::vector<float>& out, std::string& err) {
    Core& m = *impl_;
    const uint64_t V = m.g ? (uint64_t) m.g->V : 0;
    m.enter(*seq_);
    if (row < 0 || V == 0 || ((uint64_t) row + 1) * V > m.pass.logits.count) { err = "the last pass left no logits of row " + std::to_string(row); return false; }
    out.assign((size_t) V, 0.0f);
    Outcome o = m.dev->sync();
    if (o.ok) o = m.dev->download(m.pass.logits.buf, (m.pass.logits.offset + (uint64_t) row * V) * 4, out.data(), V * 4, m.dev->queue());
    if (!o.ok) err = "reading a row's logits: " + o.why;
    return o.ok;
}
backend::Device& VulkanModel::device() { return *impl_->dev; }
int VulkanModel::max_rows() const { return std::max(1, impl_->opt.prefill_chunk); }
int VulkanModel::window_rows() const { return std::min(max_rows(), kDecodeWindowRows); }
int VulkanModel::draft_rows() const { return impl_->opt.rewind_windows > 0 ? window_rows() : 1; }
int VulkanModel::capacity() const { return impl_->opt.max_cells; }
const Pack& VulkanModel::pack() const { return impl_->pack; }
const MemoryReport& VulkanModel::memory() const { return impl_->mem; }
const VulkanOptions& VulkanModel::options() const { return impl_->opt; }
offload::HandoffReport VulkanModel::handoff_report() const { return impl_->handoff ? impl_->handoff->report() : offload::HandoffReport{}; }
StepTimes VulkanModel::step_times() const { return impl_->times; }
offload::RingCounters VulkanModel::ring_counters() const { return impl_->ring ? impl_->ring->counters() : offload::RingCounters{}; }

std::string VulkanModel::startup() const {
    const Core& m = *impl_;
    std::ostringstream s;
    s << "qwen4-35b-a3b on " << (m.dev ? m.dev->desc().name : "no device") << ": " << m.g->L << " layers (" << (m.g->L - m.g->L / m.g->interval) << " delta-net, " << m.g->L / m.g->interval
      << " sparse attention), " << m.g->E << " experts a layer, " << m.opt.expert_card_slots << " on the card\n" << m.mem.text() << "\n";
    if (!m.kernels_line.empty()) s << m.kernels_line << "\n";
    if (m.ring) s << offload::ring_report(m.ring->plan(), offload::ring_ceiling(m.ring->plan(), 0, false, false)) << "\n";
    return s.str();
}

bool VulkanModel::reset(std::string& err) { return impl_->opened ? impl_->zero_state(*seq_, err) : (err = "the model is not open", false); }

void VulkanModel::arm_rewind(bool on) { seq_->rewind.arm(on); }
void VulkanModel::set_stop(std::function<bool()> stop) { seq_->stop = std::move(stop); }
bool VulkanModel::stopped() const { return seq_->stopped; }
bool VulkanModel::rewind_to(int pos, std::string& err) {
    Core& m = *impl_;
    if (!m.opened) { err = "the model is not open"; return false; }
    Seq& s = *seq_;
    const Outcome o = s.rewind.to(m.dev->queue(), pos, s.pos);
    if (!o.ok) { err = o.why; return false; }
    s.pos = pos;
    s.tokens.resize((size_t) pos);
    return true;
}
uint64_t VulkanModel::running_bytes() const { return impl_->opened ? seq_->rewind.checkpoint_bytes() : 0; }
bool VulkanModel::save_running(uint8_t* dst, uint64_t bytes, std::string& err) {
    Core& m = *impl_;
    if (!m.opened) { err = "the model is not open"; return false; }
    const Outcome o = seq_->rewind.save(m.dev->queue(), seq_->pos, seq_->tokens, dst, bytes);
    if (!o.ok) err = o.why;
    return o.ok;
}
bool VulkanModel::restore_running(int pos, const uint8_t* src, uint64_t bytes, std::string& err) {
    Core& m = *impl_;
    if (!m.opened) { err = "the model is not open"; return false; }
    Seq& s = *seq_;
    const Outcome o = s.rewind.restore(m.dev->queue(), pos, s.pos, s.tokens, src, bytes);
    if (!o.ok) { err = o.why; return false; }
    s.pos = pos;
    s.tokens.resize((size_t) pos);
    return true;
}

std::vector<backend::OpModel::CellLayer> VulkanModel::cell_layers() const {
    std::vector<CellLayer> out;
    if (!impl_->opened) return out;
    const Geo& G = *impl_->g;
    for (int l = 0; l < G.L; ++l)
        if (G.qsa(l)) {
            CellLayer c;
            const uint64_t values = (uint64_t) G.NKV * G.PAGE * G.HD;   // of K a page, and as many of V
            c.format = impl_->opt.kv_int8 ? 1 : 0;
            c.page_bytes = impl_->opt.kv_int8 ? values : values * 2;
            c.scale_page_bytes = impl_->opt.kv_int8 ? values / 64 * 2 : 0;
            c.heads = G.NKV; c.head_dim = G.HD; c.page = G.PAGE;
            c.index_block = G.IBLK; c.index_dim = G.IDX;
            out.push_back(c);
        }
    return out;
}

bool VulkanModel::read_cells(int layer, CellPart part, uint64_t offset, void* host, uint64_t bytes, std::string& err) {
    return impl_->cells(*seq_, layer, part, offset, static_cast<uint8_t*>(host), nullptr, bytes, err);
}
bool VulkanModel::write_cells(int layer, CellPart part, uint64_t offset, const void* host, uint64_t bytes, std::string& err) {
    if (seq_->pos != 0) { err = "cells are written into an empty sequence: this one is at position " + std::to_string(seq_->pos); return false; }
    return impl_->cells(*seq_, layer, part, offset, nullptr, static_cast<const uint8_t*>(host), bytes, err);
}
bool VulkanModel::adopt(const int32_t* tokens, int n, const uint8_t* running, uint64_t bytes, std::string& err) {
    Core& m = *impl_;
    if (!m.opened) { err = "the model is not open"; return false; }
    Seq& s = *seq_;
    if (s.pos != 0 || n < 0 || n > m.opt.max_cells || (n > 0 && tokens == nullptr)) { err = "a conversation of " + std::to_string(n) + " tokens cannot start at position " + std::to_string(s.pos) + " of " + std::to_string(m.opt.max_cells) + " cells"; return false; }
    std::vector<int32_t> taken(tokens, tokens + n);
    const Outcome o = s.rewind.restore(m.dev->queue(), n, n, taken, running, bytes);   // refused when the state was not saved after these tokens
    if (!o.ok) { err = o.why; return false; }
    s.logits_fresh = false;
    s.pos = n;
    s.tokens = std::move(taken);
    return true;
}

bool VulkanModel::prefill(const int32_t* tokens, int n, std::vector<float>* logits_last, int& greedy_last, std::string& err) {
    Core& m = *impl_;
    if (!m.opened) { err = "the model is not open"; return false; }
    const int chunk = std::max(1, m.opt.prefill_chunk);
    for (int at = 0; at < n;) {
        const int T = std::min(chunk, n - at);
        const bool last = at + T == n;
        if (T == 1) {
            if (!step(tokens[at], last ? logits_last : nullptr, greedy_last, err)) return false;
        } else {
            std::vector<int> pick;
            if (!step_batch(tokens + at, T, last ? HeadRows::Last : HeadRows::None, last ? logits_last : nullptr, &pick, err)) return false;
            if (last && !pick.empty()) greedy_last = pick[0];
        }
        at += T;
    }
    return true;
}

bool VulkanModel::step(int token, std::vector<float>* logits_out, int& greedy, std::string& err, StepTrace* trace) {
    Core& m = *impl_;
    if (!m.opened) { err = "the model is not open"; return false; }
    m.batching_for(true);   // a decode step
    m.enter(*seq_);
    return run_step(m, *seq_, token, logits_out, greedy, err, trace);
}

bool VulkanModel::step_batch(const int32_t* tokens, int T, HeadRows head, std::vector<float>* logits_out, std::vector<int>* greedy_out, std::string& err, StepTrace* trace) {
    Core& m = *impl_;
    if (!m.opened) { err = "the model is not open"; return false; }
    m.batching_for(false);   // the prompt's rows
    const BatchArgs a{tokens, T, head, logits_out, greedy_out, trace};
    m.enter(*seq_);
    return run_step_batch(m, *seq_, a, err);
}

}  // namespace basalt::models::qwen4a3b
