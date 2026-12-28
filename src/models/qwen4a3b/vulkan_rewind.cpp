// src/models/qwen4a3b/vulkan_rewind.cpp - see vulkan_rewind.hpp.
#include "vulkan_rewind.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::qwen4a3b {

using backend::Buffer;
using backend::Dtype;
using backend::Outcome;
using backend::Queue;
using backend::Span;

namespace {

constexpr uint32_t kMagic = 0x34445752;   // "RWD4"
struct Header {
    uint32_t magic = kMagic;
    int32_t pos = 0;
    uint64_t bytes = 0, history = 0;
};

// floats of one layer's part of a window: the state's copy, then the rows' inputs
uint64_t gdn_copy(const RewindShape& s) { return s.state_floats() + 3 * s.channels(); }
uint64_t gdn_rows(const RewindShape& s) { return s.rows < 2 ? 0 : (uint64_t) s.rows * (2 * s.channels() + 2 * (uint64_t) s.gdn_v_heads); }
uint64_t idx_rows(const RewindShape& s) { return s.rows < 2 ? 0 : (uint64_t) s.rows * s.idx_dim; }
// the replay appends its cells at their places inside a block, from the second block on (the first cell of a sequence is a case of its own, and already done)
int idx_cells(const RewindShape& s) { return 3 * s.idx_block + s.rows; }
uint64_t zero_floats(const RewindShape& s) { return std::max<uint64_t>({4 * s.channels(), (uint64_t) s.rows * s.gdn_v_heads * s.gdn_dim, (uint64_t) s.idx_dim}); }
uint64_t unread_floats(const RewindShape& s) { return (uint64_t) s.rows * s.channels(); }
uint64_t idx_unread_floats(const RewindShape& s) { return (uint64_t) (idx_cells(s) / s.idx_block + 2) * s.idx_dim; }

}  // namespace

uint64_t rewind_state_bytes(const RewindShape& s, int gdn_layers, int sparse_layers) {
    return 4 * ((uint64_t) gdn_layers * gdn_copy(s) + (uint64_t) sparse_layers * (s.tail_floats() + s.idx_dim) + s.ngram_floats);
}

uint64_t rewind_window_bytes(const RewindShape& s, int gdn_layers, int sparse_layers, int windows) {
    if (windows <= 0) return 0;
    const uint64_t one = (uint64_t) gdn_layers * (gdn_copy(s) + gdn_rows(s)) + (uint64_t) sparse_layers * (s.tail_floats() + idx_rows(s)) + (uint64_t) s.rows * s.ngram_floats;
    const uint64_t shared = zero_floats(s) + unread_floats(s) + idx_unread_floats(s) + 1 + (uint64_t) idx_cells(s);
    return 4 * ((uint64_t) windows * one + shared);
}

Outcome RewindLog::alloc(uint64_t bytes, Buffer& out) {
    Outcome o = dev_->alloc(bytes, false, out);
    return o.ok ? o : Outcome{false, "rewind: no room for " + std::to_string(bytes) + " bytes: " + o.why};
}
Outcome RewindLog::alloc_filled(const void* data, uint64_t bytes, Buffer& out) {
    Outcome o = alloc(bytes, out);
    return o.ok ? dev_->upload(out, 0, data, bytes, dev_->queue()) : o;
}

Outcome RewindLog::open(backend::Device& dev, const RewindShape& shape, std::vector<RewindLayer> layers, Span ngram, Span rope_table, int windows, uint64_t identity) {
    close();
    dev_ = &dev;
    shape_ = shape;
    layers_ = std::move(layers);
    ngram_ = ngram;
    rope_ = rope_table;
    identity_ = identity;
    if (windows <= 0) return {};
    idx_cells_ = idx_cells(shape_);
    const std::vector<float> zeros((size_t) zero_floats(shape_), 0.0f);
    std::vector<int32_t> cells((size_t) idx_cells_);
    for (int i = 0; i < idx_cells_; ++i) cells[(size_t) i] = shape_.idx_block + i;
    Outcome o = alloc_filled(zeros.data(), zeros.size() * 4, zeros_);
    if (o.ok) o = alloc(unread_floats(shape_) * 4, unread_);
    if (o.ok) o = alloc(idx_unread_floats(shape_) * 4, idx_unread_);
    if (o.ok) o = alloc(4, block_pos_);
    if (o.ok) o = alloc_filled(cells.data(), cells.size() * 4, cells_);
    windows_.resize((size_t) windows);
    for (Window& w : windows_) {
        w.layer.resize(layers_.size());
        for (size_t l = 0; l < layers_.size() && o.ok; ++l) o = alloc(4 * (layers_[l].sparse ? shape_.tail_floats() + idx_rows(shape_) : gdn_copy(shape_) + gdn_rows(shape_)), w.layer[l]);
        if (o.ok) o = alloc((uint64_t) shape_.rows * shape_.ngram_floats * 4, w.ngram);
    }
    if (!o.ok) {
        close();
        return o;
    }
    if (trades()) {
        other_.assign(layers_.size(), RewindLayer{});
        for (size_t l = 0; l < layers_.size(); ++l) {
            if (layers_[l].sparse) continue;
            other_[l].state = part(windows_[0].layer[l], 0, shape_.state_floats());
            other_[l].hist = part(windows_[0].layer[l], shape_.state_floats(), 3 * shape_.channels());
        }
    }
    return o;
}

void RewindLog::trade() {
    for (size_t l = 0; l < layers_.size(); ++l) {
        if (layers_[l].sparse) continue;
        std::swap(layers_[l].state, other_[l].state);
        std::swap(layers_[l].hist, other_[l].hist);
    }
}

RewindLog::Place RewindLog::place(int l) const {
    const RewindLayer& a = layers_[(size_t) l];
    Place p{a.state, a.hist, {}, {}};
    if (cur_ != nullptr && trades()) p.state_out = other_[(size_t) l].state, p.hist_out = other_[(size_t) l].hist;
    return p;
}

void RewindLog::close() {
    if (dev_ == nullptr) return;
    (void) dev_->sync();   // a buffer is freed only when no queued work uses it
    const auto drop = [&](Buffer& b) { if (b.id != 0) dev_->free(b); b = Buffer{}; };
    for (Window& w : windows_) {
        for (Buffer& b : w.layer) drop(b);
        drop(w.ngram);
    }
    for (Buffer* b : {&zeros_, &unread_, &idx_unread_, &block_pos_, &cells_}) drop(*b);
    if (staging_.ptr != nullptr) dev_->free_host(staging_);
    staging_ = {};
    windows_.clear();
    other_.clear();
    cur_ = nullptr;
    armed_ = broken_ = false;
    dev_ = nullptr;
}

void RewindLog::clear() {
    for (Window& w : windows_) w.live = false;
    cur_ = nullptr;
    broken_ = false;
}

void RewindLog::drop_from(int pos) {
    for (Window& w : windows_)
        if (w.live && w.pos >= pos) w.live = false;
}

Span RewindLog::part(const Buffer& b, uint64_t at, uint64_t count, Dtype t) const {
    Span s;
    s.buf = b;
    s.offset = at;
    s.count = count;
    s.dtype = t;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------- a window

Outcome RewindLog::begin(int pos, int rows) {
    cur_ = nullptr;
    broken_ = true;   // until end()
    drop_from(pos);   // what stood at or after this position belonged to tokens that are gone
    if (!armed_ || windows_.empty()) return {};
    if (rows < 1 || rows > shape_.rows) return {false, "rewind: a window of " + std::to_string(rows) + " rows, the log holds " + std::to_string(shape_.rows)};
    Window* w = &windows_[0];
    for (Window& o : windows_) {   // a free one, else the oldest
        if (!o.live) { w = &o; break; }
        if (o.pos < w->pos) w = &o;
    }
    w->pos = pos;
    w->rows = rows;
    w->layers = w->ngrams = 0;
    w->live = true;
    w->whole = false;
    cur_ = w;
    return {};
}

Outcome RewindLog::layer(Queue& q, int l, const Rows* rows) {
    if (cur_ == nullptr) return {};
    const RewindLayer& a = layers_[(size_t) l];
    const Buffer& to = cur_->layer[(size_t) l];
    const uint64_t R = (uint64_t) shape_.rows, C = shape_.channels(), HV = (uint64_t) shape_.gdn_v_heads;
    Outcome o;
    if (a.sparse) {
        o = dev_->copy_async(q, to, 0, a.tail.buf, a.tail.offset * 4, shape_.tail_floats() * 4);
        if (rows != nullptr) *rows->idx_raw = part(to, shape_.tail_floats(), R * shape_.idx_dim);
    } else {
        if (!trades()) {
            o = dev_->copy_async(q, to, 0, a.state.buf, a.state.offset * 4, shape_.state_floats() * 4);
            if (o.ok) o = dev_->copy_async(q, to, shape_.state_floats() * 4, a.hist.buf, a.hist.offset * 4, 3 * C * 4);
        }
        if (rows != nullptr) {
            const uint64_t at = gdn_copy(shape_);
            *rows->qkv = part(to, at, R * C);
            *rows->h = part(to, at + R * C, R * C);
            *rows->gate = part(to, at + 2 * R * C, R * HV);
            *rows->beta = part(to, at + 2 * R * C + R * HV, R * HV);
        }
    }
    if (o.ok) cur_->layers = l + 1;
    return o.ok ? o : Outcome{false, "rewind: keeping layer " + std::to_string(l) + ": " + o.why};
}

Outcome RewindLog::ngram(Queue& q, int row) {
    if (cur_ == nullptr) return {};
    const uint64_t bytes = shape_.ngram_floats * 4;
    const Outcome o = dev_->copy_async(q, cur_->ngram, (uint64_t) row * bytes, ngram_.buf, ngram_.offset * 4, bytes);
    if (o.ok) cur_->ngrams = row + 1;
    return o.ok ? o : Outcome{false, "rewind: keeping the n-gram history: " + o.why};
}

void RewindLog::end() {
    if (cur_ != nullptr) {
        cur_->whole = true;
        if (trades()) trade();   // only now: a call that failed in the middle leaves the state where it was
    }
    cur_ = nullptr;
    broken_ = false;
}

Outcome RewindLog::replay_keys(Queue& q, int l, const Window& w, int keep) {
    const RewindLayer& a = layers_[(size_t) l];
    const Buffer& from = w.layer[(size_t) l];
    const uint64_t D = (uint64_t) shape_.idx_dim, K = (uint64_t) keep;
    const Outcome o = dev_->copy_async(q, a.tail.buf, a.tail.offset * 4, from, 0, shape_.tail_floats() * 4);
    if (!o.ok || keep == 0) return o;
    return dev_->ops().idx_key_append_pool(*dev_, q, {.raw = part(from, shape_.tail_floats(), K * D), .pos = part(cells_, (uint64_t) (w.pos % shape_.idx_block), K, Dtype::I32), .pos_base = 0, .gamma = part(zeros_, 0, D), .eps = 1e-6f, .tail = a.tail, .dead = part(idx_unread_, 0, D), .pooled = part(idx_unread_, D, idx_unread_floats(shape_) - D), .block_pos = part(block_pos_, 0, 1, Dtype::I32), .rope_table = rope_, .rows = keep, .idx_dim = shape_.idx_dim, .idx_block = shape_.idx_block, .n_rot = shape_.n_rot, .max_cells = idx_cells_});
}

Outcome RewindLog::replay_state(Queue& q, int l, const Window& w, int keep) {
    const backend::OpTable& t = dev_->ops();
    const uint64_t C = shape_.channels(), HV = (uint64_t) shape_.gdn_v_heads, S = (uint64_t) shape_.gdn_dim, R = (uint64_t) shape_.rows, K = (uint64_t) keep;
    const RewindLayer& a = layers_[(size_t) l];
    const Buffer& from = w.layer[(size_t) l];
    Place p{a.state, a.hist, {}, {}};
    Outcome o;
    if (trades()) {
        if (!w.whole || keep == 0) return o;   // the old state is there untouched: replay() trades the places, or they never were
        const RewindLayer& old = other_[(size_t) l];
        p = Place{old.state, old.hist, a.state, a.hist};
    } else {
        o = dev_->copy_async(q, a.state.buf, a.state.offset * 4, from, 0, shape_.state_floats() * 4);
        if (o.ok) o = dev_->copy_async(q, a.hist.buf, a.hist.offset * 4, from, shape_.state_floats() * 4, 3 * C * 4);
        if (!o.ok || keep == 0) return o;
    }
    const uint64_t at = gdn_copy(shape_);
    // the history takes the rows as they are, whatever the weights; the recurrence reads h, gate and beta, and z and gamma only shape its output
    o = t.gdn_conv_silu_l2(*dev_, q, {.history = p.hist, .qkv = part(from, at, K * C), .conv_w = part(zeros_, 0, C * 4), .h = part(unread_, 0, K * C), .history_out = p.hist_out, .rows = keep, .channels = (int) C,
                                      .head_dim = (int) S, .l2_groups = 2 * shape_.gdn_k_heads, .eps = 1e-6f});
    if (o.ok) o = t.gdn_step_norm(*dev_, q, {.state = p.state, .h = part(from, at + R * C, K * C), .gate = part(from, at + 2 * R * C, K * HV), .beta = part(from, at + 2 * R * C + R * HV, K * HV),
                                             .z = part(zeros_, 0, K * HV * S), .gamma = part(zeros_, 0, S), .y = part(unread_, 0, K * HV * S), .state_out = p.state_out, .rows = keep,
                                             .h_k = shape_.gdn_k_heads, .h_v = shape_.gdn_v_heads, .head_dim = (int) S, .eps = 1e-6f});
    return o;
}

// What was before the window back in its place, then the first `keep` rows through the ops that advance it. A call that failed in the middle had touched only the layers noted.
Outcome RewindLog::replay(Queue& q, const Window& w, int keep) {
    Outcome o;
    for (int l = 0; l < w.layers && o.ok; ++l) {
        o = layers_[(size_t) l].sparse ? replay_keys(q, l, w, keep) : replay_state(q, l, w, keep);
        if (!o.ok) o.why = "layer " + std::to_string(l) + ": " + o.why;
    }
    if (o.ok && w.ngrams > keep) o = dev_->copy_async(q, ngram_.buf, ngram_.offset * 4, w.ngram, (uint64_t) keep * shape_.ngram_floats * 4, shape_.ngram_floats * 4);
    if (o.ok && trades() && w.whole && keep == 0) trade();
    return o;
}

RewindLog::Window* RewindLog::window_at(int pos) {
    Window* w = nullptr;
    for (Window& o : windows_)
        if (o.live && pos >= o.pos && pos < o.pos + o.rows && (o.whole || pos == o.pos)) w = &o;
    return w;
}

std::string RewindLog::gone(int pos, int now) const {
    int from = now;
    for (const Window& o : windows_)
        if (o.live) from = std::min(from, o.pos);
    return std::string("its running state is gone: ") + (broken_ ? "a call failed in the middle at " + std::to_string(now) + "; " : std::string()) +
           (from < now ? "position " + std::to_string(from) + " is the earliest of the calls that can be taken back, and " + std::to_string(pos) + " is not one of their rows"
                       : std::string("no call that can be taken back is kept")) +
           " (rewind_windows " + std::to_string(windows_.size()) + "; a checkpoint restores any position it was saved at)";
}

Outcome RewindLog::to(Queue& q, int pos, int now) {
    const std::string who = "rewind to position " + std::to_string(pos);
    if (dev_ == nullptr) return {false, who + ": the log is not open"};
    if (pos < 0 || pos > now) return {false, who + ": the sequence ends at " + std::to_string(now)};
    Window* const w = window_at(pos);
    if (pos == now && !broken_) return {};   // already there; a call that failed at this position left its window open, and is taken back
    Outcome o;
    if (pos == 0) {   // the empty sequence, whatever window holds it: a window does not keep what is written once (RewindLayer::dead)
        for (const Region& r : regions())
            if (o.ok) o = dev_->fill_async(q, r.buf, r.offset, r.bytes, 0);
    } else if (w != nullptr) {
        const int keep = pos - w->pos;
        o = replay(q, *w, keep);
        if (o.ok) {
            w->rows = keep;
            w->live = keep > 0;
        }
    } else {
        return {false, who + ": " + gone(pos, now)};
    }
    if (!o.ok) return {false, who + ": " + o.why};
    drop_from(std::max(pos, 1));
    if (pos == 0) clear();
    cur_ = nullptr;
    broken_ = false;
    return {};
}

// ---------------------------------------------------------------------------------------------------------------- checkpoints

std::vector<RewindLog::Region> RewindLog::regions() const {
    std::vector<Region> r;
    for (const RewindLayer& a : layers_) {
        if (a.sparse) {
            r.push_back({a.tail.buf, a.tail.offset * 4, shape_.tail_floats() * 4});
            r.push_back({a.dead.buf, a.dead.offset * 4, (uint64_t) shape_.idx_dim * 4});
        } else {
            r.push_back({a.state.buf, a.state.offset * 4, shape_.state_floats() * 4});
            r.push_back({a.hist.buf, a.hist.offset * 4, 3 * shape_.channels() * 4});
        }
    }
    r.push_back({ngram_.buf, ngram_.offset * 4, shape_.ngram_floats * 4});
    return r;
}

uint64_t RewindLog::checkpoint_bytes() const {
    uint64_t n = sizeof(Header);
    for (const Region& r : regions()) n += r.bytes;
    return n;
}

// FNV-1a over the pack's identity and the tokens before `pos`
uint64_t RewindLog::history_hash(const std::vector<int32_t>& tokens, int pos) const {
    uint64_t h = 1469598103934665603ull;
    const auto add = [&](uint64_t v, int bytes) { for (int i = 0; i < bytes; ++i) h = (h ^ ((v >> (8 * i)) & 0xFF)) * 1099511628211ull; };
    add(identity_, 8);
    for (int i = 0; i < pos; ++i) add((uint32_t) tokens[(size_t) i], 4);
    return h;
}

Outcome RewindLog::save(Queue& q, int pos, const std::vector<int32_t>& tokens, uint8_t* dst, uint64_t bytes) {
    const uint64_t need = checkpoint_bytes();
    if (dst == nullptr || bytes != need) return {false, "a checkpoint is " + std::to_string(need) + " bytes, the buffer " + std::to_string(bytes)};
    if (broken_) return {false, "a checkpoint at " + std::to_string(pos) + ": a call failed in the middle, the running state is of no position"};
    if ((size_t) pos > tokens.size()) return {false, "a checkpoint at " + std::to_string(pos) + ": the history holds " + std::to_string(tokens.size()) + " tokens"};
    Outcome o;
    if (staging_.ptr == nullptr) o = dev_->alloc_host(need - sizeof(Header), staging_);
    uint64_t at = 0;
    for (const Region& r : regions()) {   // every piece in one batch, then one wait
        if (o.ok) o = dev_->copy_async(q, staging_, at, r.buf, r.offset, r.bytes);
        at += r.bytes;
    }
    if (o.ok) o = dev_->sync();
    if (!o.ok) return {false, "a checkpoint at " + std::to_string(pos) + ": " + o.why};
    Header h;
    h.pos = pos;
    h.bytes = need;
    h.history = history_hash(tokens, pos);
    std::memcpy(dst, &h, sizeof h);
    std::memcpy(dst + sizeof h, staging_.ptr, (size_t) (need - sizeof h));
    return {};
}

Outcome RewindLog::restore(Queue& q, int pos, int now, const std::vector<int32_t>& tokens, const uint8_t* src, uint64_t bytes) {
    const std::string who = "restoring position " + std::to_string(pos);
    const uint64_t need = checkpoint_bytes();
    if (src == nullptr || bytes != need) return {false, who + ": a checkpoint is " + std::to_string(need) + " bytes, this one " + std::to_string(bytes)};
    Header h;
    std::memcpy(&h, src, sizeof h);
    if (h.magic != kMagic || h.bytes != need) return {false, who + ": these bytes are not a checkpoint of this model"};
    if (h.pos != pos) return {false, who + ": the checkpoint was saved at " + std::to_string(h.pos)};
    if (pos < 0 || pos > now || (size_t) pos > tokens.size()) return {false, who + ": the sequence has read " + std::to_string(now) + " tokens, the cells after them are gone"};
    if (h.history != history_hash(tokens, pos)) return {false, who + ": the sequence has read other tokens since (or the checkpoint is another pack's): its cells are not the checkpoint's"};
    Outcome o;
    if (staging_.ptr == nullptr) o = dev_->alloc_host(need - sizeof(Header), staging_);
    if (o.ok) o = dev_->sync();   // copies of an earlier restore may still read the staging memory
    if (!o.ok) return {false, who + ": " + o.why};
    std::memcpy(staging_.ptr, src + sizeof h, (size_t) (need - sizeof h));
    uint64_t at = 0;
    for (const Region& r : regions()) {
        if (o.ok) o = dev_->copy_async(q, r.buf, r.offset, staging_, at, r.bytes);
        at += r.bytes;
    }
    if (!o.ok) return {false, who + ": " + o.why};
    drop_from(pos);
    for (Window& w : windows_)   // a window the position is inside keeps the rows before it
        if (w.live) w.rows = std::min(w.rows, pos - w.pos);
    cur_ = nullptr;
    broken_ = false;
    return {};
}

}  // namespace basalt::models::qwen4a3b
