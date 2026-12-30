// src/model/op_session.cpp - OpSession (model/op_session.hpp): the session interface over a backend::OpModel.
#include "basalt/model/op_session.hpp"

#include "basalt/backend/sampler_reference.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/redraw_counter.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::model {

namespace {

bool penalised(const kernels::SamplerParams& s) {
    return s.penalty_last_n > 0 && (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f);
}

}  // namespace

bool backend_sampler_params(const kernels::SamplerParams& in, backend::SamplerParams& out, std::string& why) {
    if (in.logit_bias != nullptr) { why = "a request's own logit-bias array is a CUDA device pointer: the server's host bias (set_logit_bias) is the form this backend takes"; return false; }
    if (in.allow_mask != nullptr) { why = "a request's own token-mask array is a CUDA device pointer: the server's host mask (resample_row) is the form this backend takes"; return false; }
    // (draw_drafts alone is leave to draw them, which the server gives with every request that names no seed: nothing is drawn, the text is the seed's)
    if (in.n_drawn != 0) { why = "speculative sampling is not available on this backend"; return false; }
    out = backend::SamplerParams{};
    out.top_k = in.top_k;   // any value: 1 to 64 the narrow list, 0 or above 64 the whole row sorted (the reference sampler's wide path, as the engine's)
    out.top_p = in.top_p;
    out.min_p = in.min_p;
    out.temperature = (in.greedy || in.temperature <= 0.0f) ? 0.0f : in.temperature;
    out.min_keep = in.min_keep;
    out.penalty_last_n = in.penalty_last_n;
    out.penalty_repeat = in.penalty_repeat;
    out.penalty_freq = in.penalty_freq;
    out.penalty_present = in.penalty_present;
    out.seed = in.seed;
    out.counter = in.counter;
    out.top_a = in.top_a;
    out.tfs_z = in.tfs_z;
    out.typical_p = in.typical_p;
    out.xtc_prob = in.xtc_prob;
    out.xtc_thresh = in.xtc_thresh;
    out.dyna_low = in.dyna_low;
    out.dyna_high = in.dyna_high;
    out.dyna_exp = in.dyna_exp;
    out.smooth_factor = in.smooth_factor;
    out.smooth_curve = in.smooth_curve;
    return true;
}

void OpSession::Phase::reset(const kernels::SamplerParams* sp) {
    *this = Phase{};
    if (sp == nullptr || sp->think_temperature < 0.0f) return;
    temperature = sp->think_temperature;
    close_id = sp->think_close_id;
    seq_n = sp->think_close_seq_n > 0 && sp->think_close_seq_n <= 4 ? sp->think_close_seq_n : 0;
    for (int i = 0; i < 4; ++i) seq[i] = i < seq_n ? sp->think_close_seq[i] : -1;
    enabled = close_id >= 0 || seq_n > 0;
}

void OpSession::Phase::observe(int32_t token) {
    if (!active()) return;
    bool hit = token == close_id;
    if (!hit && seq_n > 0) {
        if (token == seq[matched]) hit = ++matched == seq_n;
        else matched = token == seq[0] ? 1 : 0;
    }
    if (hit) answer = true;
}

void OpSession::keep(const int32_t* tokens, int n, int64_t pos) {
    history_.resize((size_t) pos);
    history_.insert(history_.end(), tokens, tokens + n);
}

int OpSession::pass_rows() const {
    const int most = std::max(1, model_.max_rows());
    return pace_.timed() ? std::min(pass_rows_, most) : most;
}

bool OpSession::read_pass(const int32_t* tokens, int n, std::string& err) {
    const double began = pace_.now();
    int greedy = 0;
    if (!(n == 1 ? model_.step(tokens[0], nullptr, greedy, err) : model_.step_batch(tokens, n, backend::HeadRows::None, nullptr, nullptr, err))) return false;
    const double ms = pace_.now() - began;
    if (n < pass_rows()) return true;   // the rest of a prompt: no measure of a whole pass
    if (ms <= kPassMs) pass_rows_ = std::min(2 * n, std::max(1, model_.max_rows()));
    else if (ms > kPassLongMs) pass_rows_ = std::max(n / 2, 1);
    return true;
}

Result OpSession::replay(int64_t upto) {
    std::string err;
    if (!model_.reset(err)) return {Status::Error, label_ + ": " + err};
    rows_at_ = RowsAt::None;
    for (int64_t done = 0; done < upto;) {
        const int n = (int) std::min<int64_t>(pass_rows(), upto - done);
        if (!read_pass(history_.data() + done, n, err)) return {Status::Error, label_ + ": replaying position " + std::to_string(done) + ": " + err};
        done += n;
    }
    return {};
}

Result OpSession::failed_call(const std::string& why) {
    failed_ = true;
    rows_at_ = RowsAt::None;
    drawn_ = false;
    rows_.clear();
    return {Status::Error, label_ + ": " + why};
}

Result OpSession::place(int64_t pos, int64_t n) {
    if (pos < 0 || n < 0) return {Status::Error, label_ + ": no pass of " + std::to_string(n) + " tokens at position " + std::to_string(pos)};
    restoring_ = -1;   // a conversation whose restore stopped halfway: its cells stand past position 0 of an empty sequence, and are written over
    const int64_t here = failed_ ? (int64_t) history_.size() : model_.position();   // (a failed call's tokens were never kept)
    if (pos > here)
        return {Status::Error, label_ + ": the request starts at position " + std::to_string(pos) + " and the model is at " + std::to_string(here) + ": the positions between are unknown"};
    // What this one request may not have is Status::Refused, before anything of the session moves: the server ends the request and serves on. It ends itself on any other failure.
    const int cap = model_.capacity();
    if (cap > 0 && pos + n > cap)
        return {Status::Refused, label_ + ": position " + std::to_string(pos + n) + " is past the " + std::to_string(cap) + " cells this backend holds (--max-context)"};
    // Inside the last window the request goes on, less the rows whose drafts were not confirmed: the thinking phase is the one the last kept row left. Any other earlier position begins
    // a request, whose phase starts over from its first window's settings.
    const int64_t kept = pos - rows_pos_;
    if (!failed_ && kept > 0 && kept <= (int64_t) rows_.size()) phase_ = rows_[(size_t) kept - 1].after;
    else if (pos == 0 || pos < here) {
        new_request_ = true;
        drafts_.next_request();
    }
    if ((int64_t) history_.size() < pos)
        return {Status::Error, label_ + ": position " + std::to_string(pos) + " is not one this session took: it kept " + std::to_string(history_.size()) + " tokens"};
    drafts_.settle(pos);   // the drafter reads what the last pass left of the rows kept, before the model runs again
    if (pos < here || failed_) {
        std::string err;
        if (!model_.rewind_to((int) pos, err)) {
            failed_ = true;   // until the replay is through: a token of it that fails leaves the model short of its position
            if (const Result r = replay(pos); !r.ok()) return r;   // no rewind: the replay is the same state, at the cost of reading the tokens again
        }
        failed_ = false;
        rows_at_ = RowsAt::None;
        history_.resize((size_t) pos);
    }
    return {};
}

Result OpSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    const Result none{Status::NotImplemented, label_ + ": no drafts of the model's own here"};
    if (window_ < 2 || drafts_.block() < 1 || !pace_.draft()) return none;
    const double t0 = pace_.now();
    if (!drafts_.begin(anchor, pos, n)) return none;
    pace_.drafting(pace_.now() - t0);
    return {};
}

Result OpSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    (void) need;   // a block of drafts is made at once: there is no later one to leave out
    n = 0;
    if (max_n < 0 || (max_n > 0 && (ids == nullptr || conf == nullptr))) return {Status::Error, label_ + ": no place for " + std::to_string(max_n) + " drafts"};
    const double t0 = pace_.now();
    n = drafts_.end(ids, conf, max_n);
    pace_.drafting(pace_.now() - t0);
    pace_.drafts(ids, n);
    return {};
}

Result OpSession::prefill_chunk(const PrefillRequest& r) {
    if (r.n_tokens < 0 || (r.n_tokens > 0 && r.tokens == nullptr)) return {Status::Error, label_ + ": a prefill without tokens"};
    if (r.images != nullptr && r.n_images > 0) return {Status::Refused, label_ + ": images are not available on this backend yet"};
    if (const Result a = place(r.pos, r.n_tokens); !a.ok()) return a;
    pace_.stop();
    new_request_ = true;   // a prompt is read, wherever it goes on from
    rows_.clear();
    std::string err;
    struct Asking {   // the model asks the request's stop inside a long pass too; the request does not outlive this call
        backend::OpModel& model;
        ~Asking() { model.set_stop({}); }
    } asking{model_};
    model_.set_stop(r.stop);
    const double t0 = pace_.now();
    for (int done = 0; done < r.n_tokens;) {
        if (r.stop && r.stop()) {   // the client is gone: no error, and what was read stays. The server ends the request and goes on from a checkpoint, as with the engine's sessions
            basalt::log::info("basalt serve", "a prompt read stopped at position %lld, %d of its %d tokens read", (long long) (r.pos + done), done, r.n_tokens);
            return {};
        }
        const int n = std::min(pass_rows(), r.n_tokens - done);
        rows_at_ = RowsAt::None;
        if (!read_pass(r.tokens + done, n, err)) {
            const bool stopped = model_.stopped();
            const Result failed = failed_call(err);   // stopped inside a pass, the model is at no position either: the next request restores a checkpoint, or the tokens are read again
            if (!stopped) return failed;
            basalt::log::info("basalt serve", "a prompt read stopped inside the pass at position %lld (%s), %d of its %d tokens read", (long long) (r.pos + done), err.c_str(), done, r.n_tokens);
            return {};
        }
        keep(r.tokens + done, n, r.pos + done);
        drafts_.passed(r.pos + done, n);
        done += n;
        drafts_.settle(r.pos + done);   // a prompt's rows are all kept
        if (r.progress) r.progress(done);
    }
    if (r.n_tokens >= kPartStep) row_ms_ = (pace_.now() - t0) / r.n_tokens;   // (a few rows cost more each: they say nothing of a part's time)
    return {};
}

int OpSession::part_rows() const {
    if (row_ms_ <= 0) return kPartFirst;
    return (int) std::clamp(kPartMs / row_ms_, (double) kPartStep, (double) kPartMost) / kPartStep * kPartStep;
}

int OpSession::pick(std::vector<float>& l, const std::vector<float>& bias, const uint32_t* mask, const backend::SamplerParams& draw, const int32_t* history, int n_history,
                    std::string& why) const {
    for (size_t i = 0; i < l.size() && i < bias.size(); ++i) l[i] += bias[i];
    if (mask != nullptr) {
        size_t allowed = 0;
        for (size_t v = 0; v < l.size(); ++v) {
            if ((mask[v >> 5] >> (v & 31)) & 1u) ++allowed;
            else l[v] = -INFINITY;
        }
        if (allowed == 0) { why = "the token mask bans every token"; return -1; }
    }
    return backend::sample_reference(l.data(), (int) l.size(), history, n_history, draw, 0, &why);
}

Result OpSession::rows_logits(int row, const float*& out) {
    const size_t V = (size_t) model_.vocab();
    const Result none{Status::NotImplemented, label_ + ": the last window kept no logits for row " + std::to_string(row)};
    if (rows_at_ == RowsAt::None || row < 0 || row >= window_rows_) return none;
    if (rows_at_ == RowsAt::Device && fetched_ != row) {
        std::string err;
        fetched_ = -1;
        if (!(window_rows_ == 1 ? model_.last_logits(logits_, err) : model_.row_logits(row, logits_, err))) return {Status::Error, label_ + ": " + err};
        fetched_ = row;
    }
    const size_t at = rows_at_ == RowsAt::Host ? (size_t) row * V : 0;
    if (logits_.size() < at + V) return none;
    out = logits_.data() + at;
    return {};
}

bool OpSession::row_draw(const kernels::SamplerParams* sp, const Phase& phase, int t, backend::SamplerParams& out, bool& on_host, std::string& why) const {
    // the thinking temperature in force until the closing tag, as the engine's phase: its draws are sampled even where the answer's are greedy
    kernels::SamplerParams eff = sp != nullptr ? *sp : kernels::SamplerParams{};
    if (sp == nullptr) eff.greedy = true;
    if (phase.active()) {
        eff.temperature = phase.temperature;
        eff.greedy = phase.temperature <= 0.0f;
    }
    on_host = !(eff.greedy || eff.temperature <= 0.0f) || penalised(eff) || !bias_.empty();
    if (!backend_sampler_params(eff, out, why)) return false;
    out.counter += (uint64_t) t;   // row t draws token number counter + t, as the engine's windows do
    return true;
}

Result OpSession::decode_window(const DecodeRequest& r) {
    const int T = r.n_tokens;
    if (T < 1 || T > std::max(1, model_.window_rows()) || r.tokens == nullptr)
        return {Status::Error, label_ + ": this backend runs 1 to " + std::to_string(std::max(1, model_.window_rows())) + " tokens a window (got " + std::to_string(T) + ")"};
    const double t0 = pace_.now();
    if (const Result a = place(r.pos, T); !a.ok()) return a;
    const double t1 = pace_.now();
    pace_.placed(r.pos, t1 - t0);
    const kernels::SamplerParams* sp = r.sampling;
    if (new_request_) phase_.reset(sp);
    Row first;
    first.before = phase_;
    bool host_pick = false;
    std::string why;
    if (!row_draw(sp, phase_, 0, first.draw, host_pick, why)) return {Status::Refused, label_ + ": " + why};
    std::vector<int> device_picks;
    new_request_ = false;
    rows_.clear();
    if (const Result a = run_rows(r, host_pick || r.logits != nullptr, device_picks); !a.ok()) return a;
    keep(r.tokens, T, r.pos);
    draw_history_len_ = r.history != nullptr ? std::max(0, r.history_len) : 0;
    draw_history_.assign(r.history, r.history + (size_t) draw_history_len_ * (size_t) T);
    drawn_ = true;
    if (const Result a = pick_rows(r, first, host_pick, device_picks); !a.ok()) return a;
    const size_t V = (size_t) model_.vocab();
    if (r.logits != nullptr) std::memcpy(r.logits, logits_.data() + (size_t) (T - 1) * V, V * sizeof(float));
    pace_.window(r.tokens, T, r.pos, pace_.now() - t1);
    return {};
}

Result OpSession::run_rows(const DecodeRequest& r, bool want_logits, std::vector<int>& device_picks) {
    std::string err;
    bool ok;
    if (r.n_tokens == 1) {
        int pick_id = -1;
        ok = model_.step(r.tokens[0], want_logits ? &logits_ : nullptr, pick_id, err);
        device_picks.assign(1, pick_id);
    } else {   // a window of rows (a teacher-forced scoring window, or drafts): every row's device pick in one pass, and the logits; the next window's position may drop its last rows
        want_logits = want_logits || !model_.keeps_row_logits();
        model_.arm_rewind(true);
        ok = model_.step_batch(r.tokens, r.n_tokens, backend::HeadRows::All, want_logits ? &logits_ : nullptr, &device_picks, err);
        model_.arm_rewind(false);
    }
    if (!ok) return failed_call(err);
    window_rows_ = r.n_tokens;
    rows_at_ = want_logits ? RowsAt::Host : RowsAt::Device;
    fetched_ = -1;
    drafts_.passed(r.pos, r.n_tokens);
    return {};
}

Result OpSession::pick_rows(const DecodeRequest& r, const Row& first, bool host_pick, const std::vector<int>& device_picks) {
    const kernels::SamplerParams* sp = r.sampling;
    const size_t V = (size_t) model_.vocab();
    std::string why;
    int32_t last_pick = -1;
    rows_pos_ = r.pos;
    for (int t = 0; t < r.n_tokens; ++t) {
        // a row's phase is the one the picks before it left: right for every row that is kept, whose tokens those picks are
        Row row = first;
        if (t > 0) {
            row.before = phase_;
            if (!row_draw(sp, phase_, t, row.draw, host_pick, why)) return {Status::Error, label_ + ": " + why};
        }
        int pick_id = device_picks[(size_t) t];
        if (host_pick) {   // (a greedy thought that ends inside the window leaves rows of a sampled answer: their logits come one by one)
            const float* row_l = nullptr;
            if (const Result g = rows_logits(t, row_l); !g.ok()) return g;
            std::vector<float> l(row_l, row_l + V);
            pick_id = pick(l, bias_, nullptr, row.draw, draw_history_len_ > 0 ? draw_history_.data() + (size_t) t * (size_t) draw_history_len_ : nullptr, draw_history_len_, why);
            if (pick_id < 0) return {Status::Error, label_ + ": " + why};
        }
        phase_.observe(pick_id);
        row.after = phase_;
        rows_.push_back(row);
        if (r.row_tokens != nullptr) r.row_tokens[t] = pick_id;
        last_pick = pick_id;
    }
    if (r.next_token != nullptr) *r.next_token = last_pick;
    return {};
}

// ---- the server's caches

Result OpSession::running_state(int64_t pos, bool save, core::RunningState& s) {
    const uint64_t bytes = model_.running_bytes();
    if (bytes == 0) return {Status::NotImplemented, label_ + ": this model keeps no checkpoint"};
    s = core::RunningState{};
    s.host_only = true;
    if (!save) {
        s.head.resize((size_t) bytes);
        return {};
    }
    std::string err;
    if (failed_) return {Status::Error, label_ + ": the last window failed, there is no state at position " + std::to_string(pos)};
    if (pos != model_.position() && (pos > model_.position() || !model_.rewind_to((int) pos, err)))
        return {Status::Error, label_ + ": no running state at position " + std::to_string(pos) + ", the model is at " + std::to_string(model_.position()) + (err.empty() ? "" : " (" + err + ")")};
    if ((int64_t) history_.size() > pos) { history_.resize((size_t) pos); rows_at_ = RowsAt::None; }
    s.head.resize((size_t) bytes);
    if (!model_.save_running(s.head.data(), bytes, err)) return {Status::Error, label_ + ": " + err};
    return {};
}

Result OpSession::running_restored(int64_t pos, const uint8_t* head) {
    const uint64_t bytes = model_.running_bytes();
    if (bytes == 0 || head == nullptr) return {Status::NotImplemented, label_ + ": this model keeps no checkpoint"};
    if (restoring_ >= 0) {   // the cells came first: the model takes the conversation over once its tokens are here
        if (pos != restoring_) return {Status::Error, label_ + ": the cells restored are of " + std::to_string(restoring_) + " positions, the running state of " + std::to_string(pos)};
        restoring_state_.assign(head, head + bytes);
        return {};
    }
    std::string err;
    if ((int64_t) history_.size() < pos) return {Status::Error, label_ + ": position " + std::to_string(pos) + " is not one this session took: it kept " + std::to_string(history_.size()) + " tokens"};
    if (!model_.restore_running((int) pos, head, bytes, err)) return {Status::Error, label_ + ": " + err};
    history_.resize((size_t) pos);
    failed_ = false;
    rows_at_ = RowsAt::None;
    drawn_ = false;
    rows_.clear();
    new_request_ = true;
    return {};
}

namespace {

/// The sizes of a cell layer's image at `positions`, as the engine's own: whole pages, and the index's completed rows with the open block's after them.
struct CellSizes {
    struct Piece { backend::OpModel::CellPart part; core::ConversationBuffer core::ConversationKv::* buffer; size_t bytes; };
    int64_t cells = 0, index_rows = 0;
    std::vector<Piece> pieces;   ///< every buffer of the image, the empty ones too
};
CellSizes cell_sizes(const backend::OpModel::CellLayer& l, int64_t positions) {
    using Part = backend::OpModel::CellPart;
    using Kv = core::ConversationKv;
    CellSizes z;
    const int64_t pages = l.page > 0 ? (positions + l.page - 1) / l.page : 0;
    z.cells = pages * l.page;
    z.index_rows = l.index_dim > 0 && l.index_block > 0 ? positions / l.index_block + 1 : 0;
    const size_t kv = (size_t) pages * (size_t) l.page_bytes, scales = (size_t) pages * (size_t) l.scale_page_bytes;
    z.pieces = {{Part::K, &Kv::k, kv}, {Part::V, &Kv::v, kv}, {Part::KScale, &Kv::k_scale, scales}, {Part::VScale, &Kv::v_scale, scales},
                {Part::Index, &Kv::pooled, (size_t) z.index_rows * (size_t) l.index_dim * 4}};
    return z;
}

/// Why `image` cannot stand for a layer's cells below `positions`; empty when it can. A conversation saved with another K/V form (the server started with other flags since) is one.
std::string cells_refused(const core::ConversationKv& image, const backend::OpModel::CellLayer& l, int64_t positions) {
    if (image.format != l.format) return "the conversation's cells are of KV format " + std::to_string(image.format) + ", this start keeps format " + std::to_string(l.format);
    const CellSizes z = cell_sizes(l, positions);
    bool fits = image.heads == l.heads && image.head_dim == l.head_dim && image.page_size == l.page && image.idx_dim == l.index_dim && image.cells >= z.cells;
    for (const CellSizes::Piece& p : z.pieces) fits = fits && (p.bytes == 0 ? (image.*p.buffer).empty() : (image.*p.buffer).size() >= p.bytes);
    return fits ? std::string() : "the conversation's cells are of another layout";
}

}  // namespace

size_t OpSession::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (const backend::OpModel::CellLayer& l : model_.cell_layers())
        for (const CellSizes::Piece& p : cell_sizes(l, positions).pieces) n += p.bytes;
    return n;
}

int64_t OpSession::disk_row_cells() const {
    const std::vector<backend::OpModel::CellLayer> layers = model_.cell_layers();
    return layers.empty() || layers[0].index_dim == 0 ? 1 : layers[0].index_block;
}

Result OpSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const std::vector<backend::OpModel::CellLayer> layers = model_.cell_layers();
    if (layers.empty()) return {Status::NotImplemented, label_ + ": this model keeps no cells"};
    if (failed_ || positions < 0 || positions > model_.position())
        return {Status::Error, label_ + ": no cells of " + std::to_string(positions) + " positions: " + (failed_ ? "the last window failed" : "the model is at " + std::to_string(model_.position()))};
    kv.clear();
    kv.resize(layers.size());
    std::string err;
    for (size_t i = 0; i < layers.size(); ++i) {
        const CellSizes z = cell_sizes(layers[i], positions);
        core::ConversationKv& image = kv[i];
        image.format = layers[i].format;
        image.cells = z.cells;
        image.heads = layers[i].heads;
        image.head_dim = layers[i].head_dim;
        image.page_size = layers[i].page;
        image.pooled_rows = z.index_rows;
        image.idx_dim = layers[i].index_dim;
        for (const CellSizes::Piece& p : z.pieces) {
            core::ConversationBuffer& to = image.*p.buffer;
            to.resize_for_overwrite(p.bytes);
            if (!to.visit(0, p.bytes, [&](uint8_t* host, size_t n, size_t at) { return model_.read_cells((int) i, p.part, at, host, n, err); })) return {Status::Error, label_ + ": " + err};
        }
    }
    return {};
}

Result OpSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const std::vector<backend::OpModel::CellLayer> layers = model_.cell_layers();
    if (layers.empty()) return {Status::NotImplemented, label_ + ": this model keeps no cells"};
    if (positions < 0 || (model_.capacity() > 0 && positions > model_.capacity()))
        return {Status::Error, label_ + ": a conversation of " + std::to_string(positions) + " positions, this backend holds " + std::to_string(model_.capacity())};
    // the whole image is checked before anything of the session goes
    std::string err = kv.size() == layers.size() ? "" : "the conversation has cells of " + std::to_string(kv.size()) + " layers, the model " + std::to_string(layers.size());
    for (size_t i = 0; err.empty() && i < layers.size(); ++i) err = cells_refused(kv[i], layers[i], positions);
    if (!err.empty()) return {Status::Error, label_ + ": " + err};
    if (const Result r = place(0, positions); !r.ok()) return r;
    for (size_t i = 0; i < layers.size(); ++i)
        for (const CellSizes::Piece& p : cell_sizes(layers[i], positions).pieces)
            if (!(kv[i].*p.buffer).visit(0, p.bytes, [&](const uint8_t* host, size_t n, size_t at) { return model_.write_cells((int) i, p.part, at, host, n, err); }))
                return {Status::Error, label_ + ": " + err};
    restoring_ = positions;
    restoring_state_.clear();
    return {};
}

Result OpSession::set_history(const int32_t* tokens, int64_t n) {
    if (restoring_ < 0) return {};
    const int64_t want = restoring_;
    restoring_ = -1;
    const std::vector<uint8_t> state = std::move(restoring_state_);
    restoring_state_ = {};
    if (n != want || tokens == nullptr || state.empty())
        return {Status::Error, label_ + ": a conversation of " + std::to_string(want) + " positions came back with " + std::to_string(n) + " tokens" + (state.empty() ? " and no running state" : "")};
    std::string err;
    if (!model_.adopt(tokens, (int) n, state.data(), state.size(), err)) return {Status::Error, label_ + ": " + err};
    history_.assign(tokens, tokens + n);
    rows_at_ = RowsAt::None;
    drawn_ = false;
    rows_.clear();
    new_request_ = true;
    return {};
}

Result OpSession::set_logit_bias(const float* bias) {
    new_request_ = true;   // the server sets it once a request, before the prompt: a request whose whole prefix is held reads no prompt at all
    drafts_.next_request();
    if (bias == nullptr) { bias_.clear(); return {}; }
    bias_.assign(bias, bias + model_.vocab());
    return {};
}

Result OpSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!drawn_) return {Status::NotImplemented, label_ + ": there is no last window to draw again"};
    const float* src = nullptr;
    if (const Result g = rows_logits(row, src); !g.ok()) return g;
    const size_t V = (size_t) model_.vocab();
    std::vector<float> l(src, src + V);
    std::string why;
    std::vector<float> own;   // this draw's bias replaces the session's
    if (bias != nullptr) own.assign(bias, bias + V);
    if (row >= (int) rows_.size()) return {Status::NotImplemented, label_ + ": the last window has no row " + std::to_string(row)};
    Row& at = rows_[(size_t) row];
    // the row keeps its own number: a redraw draws with that number and the bit of what refused the token, so the refused draw is not used again
    backend::SamplerParams draw = at.draw;
    draw.counter = core::redraw_counter(draw.counter, allow_mask != nullptr, bias != nullptr);
    const int t = pick(l, bias != nullptr ? own : bias_, allow_mask, draw,
                       draw_history_len_ > 0 ? draw_history_.data() + (size_t) row * (size_t) draw_history_len_ : nullptr, draw_history_len_, why);
    if (t < 0) return {Status::Error, label_ + ": " + why};
    token = t;
    at.after = at.before;   // the reply goes on from this token, not from the one drawn first
    at.after.observe(t);
    if (row + 1 == (int) rows_.size()) phase_ = at.after;
    return {};
}

Result OpSession::copy_logits(int row, float* out) {
    const float* src = nullptr;
    if (out == nullptr) return {Status::Error, label_ + ": copy_logits without a buffer"};
    if (const Result g = rows_logits(row, src); !g.ok()) return g;
    std::memcpy(out, src, (size_t) model_.vocab() * sizeof(float));
    return {};
}

Result OpSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    constexpr int S = kernels::kLogprobStride;
    if (top < 0 || top > kernels::kLogprobMaxTop || picks == nullptr || out == nullptr) return {Status::Error, label_ + ": row_logprobs with a bad request"};
    const size_t V = (size_t) model_.vocab();
    for (int i = 0; i < n; ++i) {
        const float* l = nullptr;
        if (const Result g = rows_logits(row0 + i, l); !g.ok()) return g;
        float* o = out + (size_t) i * S;
        for (int k = 0; k < S; ++k) o[k] = 0.0f;
        // the row's raw logits: the log of the softmax's denominator in double (sum in the row's order), then the pick and the likeliest `top`, ties to the lower id
        float mx = -INFINITY;
        for (size_t v = 0; v < V; ++v) if (l[v] > mx) mx = l[v];
        double sum = 0.0;
        for (size_t v = 0; v < V; ++v) sum += std::exp((double) l[v] - (double) mx);
        const float lse = (float) ((double) mx + std::log(sum));
        const int32_t pk = picks[i];
        o[0] = pk >= 0 && (size_t) pk < V ? l[pk] - lse : -INFINITY;
        o[1] = lse;
        const size_t have = std::min<size_t>((size_t) top, V);
        std::vector<int32_t> order(V);
        for (size_t v = 0; v < V; ++v) order[v] = (int32_t) v;
        std::partial_sort(order.begin(), order.begin() + (ptrdiff_t) have, order.end(), [&](int32_t x, int32_t y) { return l[x] > l[y] || (l[x] == l[y] && x < y); });
        for (int k = 0; k < top; ++k) {
            const int32_t id = (size_t) k < have ? order[(size_t) k] : -1;
            std::memcpy(&o[2 + 2 * k], &id, sizeof id);
            o[3 + 2 * k] = id >= 0 ? l[id] - lse : -INFINITY;
        }
    }
    return {};
}

}  // namespace basalt::model
