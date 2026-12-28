// src/models/qwen4a3b/dflash2_pass.cpp - see dflash2_pass.hpp.
#include "basalt/models/qwen4a3b/dflash2_pass.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>

namespace basalt::models::qwen4a3b {

using backend::Buffer;
using backend::Device;
using backend::Dtype;
using backend::Outcome;
using backend::Span;

namespace {

uint64_t bytes_of(Dtype t) { return t == Dtype::F32 || t == Dtype::I32 ? 4 : t == Dtype::U8 ? 1 : 2; }

Span part(Span s, uint64_t offset, uint64_t count) {
    s.offset += offset;
    s.count = count;
    return s;
}

bool said(const Outcome& o, std::string& err) {
    if (!o.ok) err = "dflash2: " + o.why;
    return o.ok;
}

template <class T>
Outcome write(Device& d, const Span& to, const std::vector<T>& v) {
    return d.upload(to.buf, to.offset * sizeof(T), v.data(), v.size() * sizeof(T), d.queue());
}

constexpr int kPage = 64, kChunk = 64;

uint64_t stored(uint64_t count, Dtype type) { return (count * bytes_of(type) + 3) / 4 * 4; }   // a buffer of whole words

/// The head's rows of a drafter that lists its tokens: the listed ones and the room for the noted ones.
int gathered_rows(const Dflash2Weights& w) { return (int) w.listed.size() + (int) core::Dflash2CtxRows::kRows; }

/// The rows of the pass, in the order Dflash2Pass::allocate takes them, and the ring: worked out in one place for the plan and for the device.
struct Room {
    struct Piece { uint64_t count; Dtype type; };
    int seen = 0, ring = 0;   // the most cells one row looks at; the ring's cells
    uint64_t half = 0;        // the f16 values of a layer's keys, and of its values
    std::array<Piece, 23> rows{};
};

Room room_of(const Dflash2Shape& s, uint64_t N, int head_rows) {
    const uint64_t T = (uint64_t) std::max(Dflash2Pass::kCommitRows, s.block), heads = (uint64_t) (s.n_head * s.head_dim), kv = (uint64_t) (s.n_kv * s.head_dim), B = (uint64_t) s.block;
    Room r;
    r.seen = s.causal ? s.window : s.window + s.block - 1;
    r.ring = (s.window + s.block + kPage - 1) / kPage * kPage;   // a block's rows and the window before them, each in a cell of its own
    r.half = (uint64_t) r.ring * kv;
    r.rows = {{{B, Dtype::I32}, {T, Dtype::I32}, {T, Dtype::I32}, {T * (uint64_t) s.head_dim, Dtype::F32}, {(uint64_t) (r.ring / kPage), Dtype::I32}, {B * (uint64_t) (1 + r.seen), Dtype::I32},
               {B * N, Dtype::F32}, {T * N, Dtype::F32}, {T * N, Dtype::F32}, {B * 4 * (N / (uint64_t) s.conv_group), Dtype::F32}, {B * std::max(N, heads), Dtype::F32}, {B * heads, Dtype::F32},
               {B * heads, Dtype::F32}, {T * kv, Dtype::F32}, {T * kv, Dtype::F32}, {T * kv, Dtype::F32}, {backend::qsa_attend_scratch_floats(s.block, r.seen, kChunk, s.n_head, s.head_dim), Dtype::F32},
               {B * (uint64_t) s.ff, Dtype::F32}, {B * (uint64_t) s.ff, Dtype::F32}, {(B - 1) * (uint64_t) head_rows, Dtype::F32},
               {backend::row_topk_scratch_floats(s.block - 1, head_rows, s.top_k), Dtype::F32}, {(B - 1) * (uint64_t) (2 * s.top_k + s.rank), Dtype::F32},
               {(uint64_t) Dflash2Pass::kCommitRows * N * s.targets.size(), Dtype::F32}}};
    return r;
}

}  // namespace

Dflash2Pass::~Dflash2Pass() {
    if (dev_ == nullptr || owned_.empty()) return;
    (void) dev_->sync();
    for (Buffer& b : owned_) dev_->free(b);
}

Outcome Dflash2Pass::fresh(uint64_t count, Dtype type, Span& out) {
    Buffer b;
    const Outcome o = dev_->alloc(stored(count, type), false, b);
    if (!o.ok) return o;
    owned_.push_back(b);
    out = Span{b, 0, count, type};
    return o;
}

Outcome Dflash2Pass::put(const std::vector<float>& v, Span& out) {
    Outcome o = fresh(v.size(), Dtype::F32, out);
    if (o.ok) o = write(*dev_, out, v);
    return o;
}

bool Dflash2Pass::load(const Dflash2Matrix& m, Product& out, std::string& err) {
    constexpr int64_t kAtOnce = 1024;
    out.rows = (int) m.rows;
    out.cols = (int) m.cols;
    out.scale = m.scale;
    if (!said(fresh((uint64_t) (m.rows * m.cols), Dtype::BF16, out.w), err)) return false;
    std::vector<uint16_t> v;
    for (int64_t r = 0; r < m.rows; r += kAtOnce) {
        const int64_t n = std::min(kAtOnce, m.rows - r);
        if (!weights_.rows(m, r, n, v, err) || !said(write(*dev_, part(out.w, (uint64_t) (r * m.cols), v.size()), v), err)) return false;
    }
    return true;
}

bool Dflash2Pass::load_layer(const Dflash2Weights::Layer& from, Layer& to, std::string& err) {
    const struct { const Dflash2Matrix& m; Product& p; } matrices[] = {{from.q, to.q}, {from.k, to.k}, {from.v, to.v}, {from.o, to.o}, {from.gate, to.gate}, {from.up, to.up},
                                                                       {from.down, to.down}, {from.conv_attn, to.conv_attn}, {from.conv_mlp, to.conv_mlp}};
    const struct { const std::vector<float>& v; Span& s; } vectors[] = {{from.attn_norm, to.attn_norm}, {from.mlp_norm, to.mlp_norm}, {from.q_norm, to.q_norm}, {from.k_norm, to.k_norm},
                                                                        {from.base_attn, to.base_attn}, {from.base_mlp, to.base_mlp}};
    for (const auto& one : matrices)
        if (!load(one.m, one.p, err)) return false;
    for (const auto& one : vectors)
        if (!said(put(one.v, one.s), err)) return false;
    return true;
}

Outcome Dflash2Pass::head_row(int32_t id, int row) {
    const uint64_t N = (uint64_t) n_embd_, from = target_.head.offset, codes = (uint64_t) target_.n_vocab * N;
    Outcome o = dev_->copy_async(dev_->queue(), head_.buf, (uint64_t) row * N, target_.head.buf, from + (uint64_t) id * N, N);
    if (o.ok) o = dev_->copy_async(dev_->queue(), head_.buf, (uint64_t) head_rows_ * N + (uint64_t) row * 4, target_.head.buf, from + codes + (uint64_t) id * 4, 4);
    return o;
}

// The listed tokens' rows together, so that a draft reads those alone, and room for the noted ones. A row that holds no token has a scale that is no number, which row_topk never lists.
Outcome Dflash2Pass::gather_head() {
    if (weights_.listed.empty()) {
        head_ = target_.head;
        head_rows_ = target_.n_vocab;
        return {};
    }
    const uint64_t N = (uint64_t) n_embd_;
    head_rows_ = gathered_rows(weights_);
    noted_.reset(target_.n_vocab, weights_.listed.data(), (int64_t) weights_.listed.size());
    Outcome o = fresh((uint64_t) head_rows_ * (N + 4), Dtype::U8, head_);
    if (o.ok) o = dev_->fill_async(dev_->queue(), head_.buf, 0, (uint64_t) head_rows_ * N, 0);
    if (o.ok) o = dev_->fill_async(dev_->queue(), head_.buf, (uint64_t) head_rows_ * N, (uint64_t) head_rows_ * 4, 0x7fc00000u);
    for (size_t i = 0; i < weights_.listed.size(); ++i)
        if (o.ok) o = head_row(weights_.listed[i], (int) i);
    return o;
}

void Dflash2Pass::note(const int32_t* ids, int n) {
    if (weights_.listed.empty()) return;
    for (int i = 0; i < n; ++i) noted_.note(ids[i]);
}

Outcome Dflash2Pass::fetch_noted() {
    if (weights_.listed.empty()) return {};
    std::vector<int32_t> ids((size_t) core::Dflash2CtxRows::kRows);
    const core::Dflash2CtxRows::Upload u = noted_.stage(ids.data());
    noted_.released();
    Outcome o;
    for (int k = 0; k < u.spans; ++k)
        for (int64_t i = u.first[k]; i < u.first[k] + u.n[k]; ++i)
            if (o.ok) o = head_row(ids[(size_t) i], (int) weights_.listed.size() + (int) i);
    if (o.ok) noted_.sent(u);
    return o;
}

int32_t Dflash2Pass::token_of(int32_t row) const {
    const int32_t listed = (int32_t) weights_.listed.size();
    if (row < 0 || listed == 0) return row;
    return row < listed ? weights_.listed[(size_t) row] : noted_.row(row - listed);
}

Outcome Dflash2Pass::allocate() {
    const Dflash2Shape& s = weights_.shape;
    const Room room = room_of(s, (uint64_t) n_embd_, head_rows_);
    const uint64_t T = (uint64_t) std::max(kCommitRows, s.block), B = (uint64_t) s.block;
    seen_ = room.seen;
    ring_ = room.ring;
    Span* const rows[] = {&ids_, &cells_, &rows_, &angles_, &pages_, &sel_, &x_, &n_, &in_, &dyn_, &y_, &q_, &qn_, &k_, &kn_, &v_, &part_, &gate_, &up_, &logits_, &topk_, &found_, &waiting_taps_};
    static_assert(sizeof(rows) / sizeof(rows[0]) == std::tuple_size_v<decltype(room.rows)>, "a span for every piece of room_of, in its order");
    Outcome o;
    for (size_t i = 0; i < room.rows.size(); ++i)
        if (o.ok) o = fresh(room.rows[i].count, room.rows[i].type, *rows[i]);
    const uint64_t each = (B - 1) * (uint64_t) s.top_k;   // what the host reads of a draft, in one buffer: one readback
    best_ = part(found_, 0, each);
    best_.dtype = Dtype::I32;
    best_score_ = part(found_, each, each);
    sel_h_ = part(found_, 2 * each, (B - 1) * (uint64_t) s.rank);
    for (Layer& l : layers_) {
        if (o.ok) o = fresh(room.half, Dtype::F16, l.keys);
        if (o.ok) o = fresh(room.half, Dtype::F16, l.values);
    }
    std::vector<int32_t> count((size_t) std::max<uint64_t>(T, (uint64_t) (ring_ / kPage)));
    for (size_t i = 0; i < count.size(); ++i) count[i] = (int32_t) i;
    if (o.ok) o = write(*dev_, rows_, std::vector<int32_t>(count.begin(), count.begin() + (std::ptrdiff_t) T));
    if (o.ok) o = write(*dev_, pages_, std::vector<int32_t>(count.begin(), count.begin() + ring_ / kPage));
    return o;
}

bool Dflash2Pass::open(Device& device, const Dflash2Weights& weights, const Dflash2TargetSpans& target, std::string& err) {
    if (dev_ != nullptr) { err = "dflash2: opened twice"; return false; }
    if (weights.layers.empty() || weights.fc.rows <= 0) { err = "dflash2: no weights"; return false; }
    if (target.n_vocab != (int) weights.predecessor.rows) { err = "dflash2: a drafter of " + std::to_string(weights.predecessor.rows) + " tokens for a target of " + std::to_string(target.n_vocab); return false; }
    dev_ = &device;
    weights_ = weights;
    target_ = target;
    n_embd_ = weights.fc.rows;
    layers_.assign(weights.layers.size(), Layer{});
    if (!load(weights_.fc, fc_, err) || !load(weights_.selector, selector_, err) || !said(put(weights_.context_norm, context_norm_), err) || !said(put(weights_.norm, norm_), err)) return false;
    for (size_t i = 0; i < layers_.size(); ++i)
        if (!load_layer(weights_.layers[i], layers_[i], err)) return false;
    return said(gather_head(), err) && said(allocate(), err);
}

uint64_t Dflash2Pass::plan_bytes(const Dflash2Weights& w, int n_vocab) {
    const uint64_t N = (uint64_t) w.fc.rows;
    const int gathered = w.listed.empty() ? 0 : gathered_rows(w);
    const Room room = room_of(w.shape, N, gathered > 0 ? gathered : n_vocab);
    uint64_t n = w.bf16_bytes() + (uint64_t) gathered * (N + 4) + (uint64_t) w.layers.size() * 2 * stored(room.half, Dtype::F16);
    for (const Room::Piece& p : room.rows) n += stored(p.count, p.type);
    n += (w.context_norm.size() + w.norm.size()) * 4;
    for (const Dflash2Weights::Layer& l : w.layers)
        n += (l.attn_norm.size() + l.mlp_norm.size() + l.q_norm.size() + l.k_norm.size() + l.base_attn.size() + l.base_mlp.size()) * 4;
    return n;
}

uint64_t Dflash2Pass::device_bytes() const {
    uint64_t n = 0;
    for (const Buffer& b : owned_) n += b.bytes;
    return n;
}

void Dflash2Pass::reset() { empty_ = true, waiting_ = 0, begun_ = 0; }   // the tokens noted stay, as the CUDA drafter keeps them: they only widen what the head may name

Outcome Dflash2Pass::place(int64_t pos, int rows) {
    const Dflash2Shape& s = weights_.shape;
    const int half = s.head_dim / 2;
    std::vector<int32_t> cells;
    std::vector<float> angles((size_t) (rows * s.head_dim));
    for (int t = 0; t < rows; ++t) {
        cells.push_back((int32_t) ((pos + t) % ring_));
        for (int i = 0; i < half; ++i) {
            const double a = (double) (pos + t) * std::pow((double) s.theta, -(double) i / half);
            angles[(size_t) (t * s.head_dim + i)] = (float) std::cos(a);
            angles[(size_t) (t * s.head_dim + half + i)] = (float) std::sin(a);
        }
    }
    const Outcome o = write(*dev_, cells_, cells);
    return o.ok ? write(*dev_, angles_, angles) : o;
}

Outcome Dflash2Pass::select(int64_t pos, int rows) {
    const Dflash2Shape& s = weights_.shape;
    std::vector<int32_t> sel((size_t) (rows * (1 + seen_)), 0);
    for (int t = 0; t < rows; ++t) {
        const int64_t last = s.causal ? pos + t : pos + rows - 1, first = std::max(from_, pos + t - s.window + 1);
        int32_t* row = &sel[(size_t) (t * (1 + seen_))];
        row[0] = (int32_t) (last - first + 1);
        for (int64_t p = first; p <= last; ++p) row[1 + p - first] = (int32_t) (p % ring_);
        std::sort(row + 1, row + 1 + row[0]);
    }
    return write(*dev_, sel_, sel);
}

Outcome Dflash2Pass::times(const Product& p, Span x, Span y, int rows) {
    const auto& t = dev_->ops();
    y.count = (uint64_t) rows * (uint64_t) p.rows;
    Outcome o = t.matvec_tokens(*dev_, dev_->queue(), backend::MatvecTokensArgs{.kind = backend::MatvecKind::Bf16, .w = p.w, .scales = Span{}, .x = x, .y = y, .rows = p.rows, .K = p.cols, .tokens = rows});
    if (o.ok && p.scale != 1.0f) o = t.scale(*dev_, dev_->queue(), y, p.scale);
    return o;
}

Outcome Dflash2Pass::turn(Span heads, int rows, int n_heads) {
    const int hd = weights_.shape.head_dim;
    const backend::RopeArgs a{.x = heads, .table = angles_, .positions = rows_, .rows = rows, .n_heads = n_heads, .head_dim = hd, .n_rot = hd, .neox = true};
    return dev_->ops().rope(*dev_, dev_->queue(), a);
}

Outcome Dflash2Pass::store(const Layer& l, Span x, int rows) {
    const Dflash2Shape& s = weights_.shape;
    const auto& t = dev_->ops();
    Outcome o = times(l.k, x, k_, rows);
    if (o.ok) o = times(l.v, x, v_, rows);
    if (o.ok) o = t.rms_norm_rows(*dev_, dev_->queue(), k_, l.k_norm, rows * s.n_kv, s.head_dim, s.eps, kn_);
    if (o.ok) o = turn(kn_, rows, s.n_kv);
    const backend::KvAppendArgs a{.k_pool = l.keys, .v_pool = l.values, .k_scale = {}, .v_scale = {}, .page_table = pages_, .pos = cells_, .kcur = kn_, .vcur = v_,
                                  .rows = rows, .n_head_kv = s.n_kv, .head_dim = s.head_dim, .page_size = kPage};
    if (o.ok) o = t.kv_append(*dev_, dev_->queue(), a);
    return o;
}

Outcome Dflash2Pass::attend(const Layer& l, int rows) {
    const Dflash2Shape& s = weights_.shape;
    const auto& t = dev_->ops();
    Outcome o = times(l.q, in_, q_, rows);
    if (o.ok) o = t.rms_norm_rows(*dev_, dev_->queue(), q_, l.q_norm, rows * s.n_head, s.head_dim, s.eps, qn_);
    if (o.ok) o = turn(qn_, rows, s.n_head);
    if (o.ok) o = store(l, in_, rows);
    backend::QsaAttendArgs a;
    a.q = qn_; a.k = l.keys; a.v = l.values; a.page_table = pages_; a.sel = sel_; a.partials = part_; a.out = q_;
    a.n_q = rows; a.n_head = s.n_head; a.n_head_kv = s.n_kv; a.head_dim = s.head_dim; a.page_size = kPage; a.cap = seen_; a.chunk = kChunk;
    a.scale = 1.0f / std::sqrt((float) s.head_dim);
    if (o.ok) o = t.qsa_attend_splitk(*dev_, dev_->queue(), a);
    if (o.ok) o = t.qsa_merge(*dev_, dev_->queue(), a);
    if (o.ok) o = times(l.o, q_, y_, rows);
    return o;
}

Outcome Dflash2Pass::mlp(const Layer& l, int rows) {
    Outcome o = times(l.gate, in_, gate_, rows);
    if (o.ok) o = times(l.up, in_, up_, rows);
    if (o.ok) o = dev_->ops().swiglu(*dev_, dev_->queue(), gate_, up_, gate_, rows * weights_.shape.ff);
    if (o.ok) o = times(l.down, gate_, y_, rows);
    return o;
}

Outcome Dflash2Pass::enter(const Wrap& w, int rows) {
    const auto& t = dev_->ops();
    const int N = (int) n_embd_, groups = N / weights_.shape.conv_group;
    Outcome o = t.rms_norm_rows(*dev_, dev_->queue(), x_, w.norm, rows, N, weights_.shape.eps, n_);
    if (o.ok) o = times(w.kernel, n_, dyn_, rows);
    const backend::DynConv2Args a{.x = n_, .dyn = dyn_, .ld_dyn = 4 * groups, .base = part(w.base, 0, 2 * (uint64_t) N), .out = in_,
                                  .rows = rows, .n = N, .group = weights_.shape.conv_group};
    if (o.ok) o = t.dyn_conv2(*dev_, dev_->queue(), a);
    return o;
}

Outcome Dflash2Pass::leave(const Wrap& w, int rows) {
    const int N = (int) n_embd_, groups = N / weights_.shape.conv_group;
    const Span second = part(dyn_, 2 * (uint64_t) groups, dyn_.count - 2 * (uint64_t) groups);
    const backend::DynConv2Args a{.x = y_, .dyn = second, .ld_dyn = 4 * groups, .base = part(w.base, 2 * (uint64_t) N, 2 * (uint64_t) N), .out = x_,
                                  .rows = rows, .n = N, .group = weights_.shape.conv_group, .add = true};
    return dev_->ops().dyn_conv2(*dev_, dev_->queue(), a);
}

bool Dflash2Pass::commit(Span taps, int64_t pos, int rows, std::string& err) {
    if (rows < 1 || rows > kCommitRows || pos < 0) { err = "dflash2: a commit of " + std::to_string(rows) + " rows at " + std::to_string(pos); return false; }
    if (!empty_ && pos != end_) { err = "dflash2: a commit at " + std::to_string(pos) + ", after the tokens up to " + std::to_string(end_); return false; }
    Outcome o;
    if (waiting_ + rows > kCommitRows || rows == kCommitRows) o = read_waiting();
    if (rows == kCommitRows) {
        if (o.ok) o = read(taps, pos, rows);
    } else if (o.ok) {
        const uint64_t row = (uint64_t) taps_width() * 4;
        o = dev_->copy_async(dev_->queue(), waiting_taps_.buf, (uint64_t) waiting_ * row, taps.buf, taps.offset * 4, (uint64_t) rows * row);
        waiting_ += rows;
    }
    if (!said(o, err)) return false;
    if (empty_) from_ = pos;
    empty_ = false;
    end_ = pos + rows;
    return true;
}

Outcome Dflash2Pass::read(Span taps, int64_t pos, int rows) {
    Outcome o = place(pos, rows);
    if (o.ok) o = times(fc_, taps, n_, rows);
    if (o.ok) o = dev_->ops().rms_norm_rows(*dev_, dev_->queue(), n_, context_norm_, rows, (int) n_embd_, weights_.shape.eps, in_);
    for (const Layer& l : layers_)
        if (o.ok) o = store(l, in_, rows);
    return o;
}

// The rows committed and not read yet are the last before end_. Reading costs about the same for one row as for 16, so where nothing is drafted they gather.
Outcome Dflash2Pass::read_waiting() {
    const int rows = waiting_;
    waiting_ = 0;
    return rows > 0 ? read(waiting_taps_, end_ - rows, rows) : Outcome{};
}

Outcome Dflash2Pass::block(int32_t anchor, int64_t pos, int rows) {
    std::vector<int32_t> ids((size_t) rows, weights_.shape.mask_id);
    ids[0] = anchor;
    Outcome o = write(*dev_, ids_, ids);
    if (o.ok) o = place(pos, rows);
    if (o.ok) o = select(pos, rows);
    if (o.ok) o = dev_->ops().embed_gather(*dev_, dev_->queue(), target_.embedding, ids_, x_, rows, (int) n_embd_);
    for (const Layer& l : layers_) {
        const Wrap first{l.conv_attn, l.attn_norm, l.base_attn}, second{l.conv_mlp, l.mlp_norm, l.base_mlp};
        if (o.ok) o = enter(first, rows);
        if (o.ok) o = attend(l, rows);
        if (o.ok) o = leave(first, rows);
        if (o.ok) o = enter(second, rows);
        if (o.ok) o = mlp(l, rows);
        if (o.ok) o = leave(second, rows);
    }
    return o;
}

// the rows after the anchor, 0 to n - 1: the head's best tokens and the selector's projection
Outcome Dflash2Pass::score(int n) {
    const auto& t = dev_->ops();
    const int N = (int) n_embd_;
    Outcome o = t.rms_norm_rows(*dev_, dev_->queue(), part(x_, (uint64_t) N, x_.count - (uint64_t) N), norm_, n, N, weights_.shape.eps, n_);
    if (o.ok) o = times(selector_, n_, sel_h_, n);
    if (o.ok) o = t.head_i8_w8a8(*dev_, dev_->queue(), head_, n_, logits_, head_rows_, N, n);
    const backend::RowTopkArgs a{.logits = logits_, .scratch = topk_, .ids = best_, .scores = best_score_, .rows = n, .n = head_rows_, .top = weights_.shape.top_k};
    if (o.ok) o = t.row_topk(*dev_, dev_->queue(), a);
    return o;
}

// Each position's candidates after the pick before it: the head's score and the selector's word on the pair. A row's scores differ from its log probabilities by one number, which moves
// neither the pick nor its share.
bool Dflash2Pass::walk(int32_t anchor, int n, Dflash2Drafts& out, std::string& err) {
    const int top = weights_.shape.top_k, rank = weights_.shape.rank;
    std::vector<float> found(found_.count);
    if (!said(dev_->download(found_.buf, 0, found.data(), found.size() * 4, dev_->queue()), err)) return false;
    std::vector<int32_t> best(best_.count);
    std::memcpy(best.data(), found.data(), best.size() * 4);
    const float* const scores = found.data() + best_score_.offset;
    const float* const h = found.data() + sel_h_.offset;
    std::vector<uint16_t> before, after;
    int32_t last = anchor;
    for (int t = 0; t < n; ++t) {
        if (!weights_.rows(weights_.predecessor, last, 1, before, err)) return false;
        float most = -std::numeric_limits<float>::infinity();
        std::vector<float> all;
        for (int c = 0; c < top; ++c) {
            const int32_t id = token_of(best[(size_t) (t * top + c)]);
            if (id < 0) continue;
            if (!weights_.rows(weights_.successor, id, 1, after, err)) return false;
            float s = scores[(size_t) (t * top + c)];
            for (int r = 0; r < rank; ++r)
                s += kernels::f32_from_bf16(before[(size_t) r]) * h[(size_t) (t * rank + r)] * kernels::f32_from_bf16(after[(size_t) r]);
            all.push_back(s);
            if (s > most) most = s, last = id;
        }
        if (!std::isfinite(most)) { err = "dflash2: a draft row without a finite score"; return false; }
        float total = 0;
        for (const float s : all) total += std::exp(s - most);
        out.ids.push_back(last);
        out.chance.push_back(1.0f / total);
    }
    return true;
}

bool Dflash2Pass::begin(int32_t anchor, int64_t pos, int n, std::string& err) {
    const Dflash2Shape& s = weights_.shape;
    begun_ = 0;
    if (n < 1 || n >= s.block || anchor < 0 || anchor >= weights_.predecessor.rows) { err = "dflash2: " + std::to_string(n) + " drafts after token " + std::to_string(anchor); return false; }
    if (empty_ || pos != end_) { err = "dflash2: a draft at " + std::to_string(pos) + ", where the text read does not end"; return false; }
    const int rows = s.causal ? n + 1 : s.block;   // a causal block's later rows change nothing before them
    note(&anchor, 1);
    Outcome o = read_waiting();
    if (o.ok) o = fetch_noted();
    if (o.ok) o = block(anchor, pos, rows);
    if (o.ok) o = score(n);
    if (o.ok) o = dev_->flush(dev_->queue());
    if (!said(o, err)) return false;
    anchor_ = anchor;
    begun_ = n;
    return true;
}

bool Dflash2Pass::end(Dflash2Drafts& out, std::string& err) {
    out = Dflash2Drafts{};
    const int n = begun_;
    begun_ = 0;
    if (n == 0) { err = "dflash2: no block was begun"; return false; }
    return walk(anchor_, n, out, err);
}

}  // namespace basalt::models::qwen4a3b
