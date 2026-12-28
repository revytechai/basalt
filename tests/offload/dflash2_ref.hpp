// tests/offload/dflash2_ref.hpp - the DFlash 2 drafter in double, from its definition: what the backend's drafter is compared with. Host only, plain loops, no attempt at speed.
//
// What it computes (src/models/qwen4exp/decode/dflash2.cpp is the engine's): five taps of a kept token's hidden states -> fc -> a norm gives the token's context row, whose key and value
// each layer keeps at the token's position. A draft is one pass over a block, the anchor's embedding and then the mask token's, at the positions from the anchor's on. Each layer:
//     n = norm(x); d = conv_attn n;    q, k, v from conv(n, d, first half); heads normed and rotated; attention over the context and the block; o; x += conv(o, d, second half)
//     n = norm(x); d = conv_mlp n;     g, u from conv(n, d, first half);    silu(g) u; down;                                                      x += conv(down, d, second half)
// and conv(y, d, h)[t][c] = sum over the row itself and the one before of (base[h][o][c] + d[t][h, o, c / group]) y[t - o][c]. The block's rows after the anchor, normed, score the target's
// head; the selector walks their best candidates, each scored with its predecessor, and picks the best.
//
// It was written from a reading of the engine's code. With the real drafter, over a greedy text of 470 tokens, it was then held against the engine's --draft-log: the same number of drafts
// right in 62 of 63 windows, and 97% of the 421 stated chances within 0.05 (half of them within 0.0001). The log has no tokens and the hidden states were another backend's, so this is no
// proof bit for bit. Its limits: with the real drafter it has read no text longer than the window (2048 tokens), so there the window has been tried with the small drafter alone; it has no
// sampled drafts.
#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/qwen4a3b/dflash2_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace dflash2_ref {

using basalt::models::qwen4a3b::Dflash2Matrix;
using basalt::models::qwen4a3b::Dflash2Shape;
using basalt::models::qwen4a3b::Dflash2Weights;
using Rows = std::vector<std::vector<double>>;

/// One matrix, its scale multiplied in.
struct Mat {
    int64_t rows = 0, cols = 0;
    std::vector<double> v;
    std::vector<double> times(const std::vector<double>& x) const {
        std::vector<double> y((size_t) rows, 0.0);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < cols; ++c) y[(size_t) r] += v[(size_t) (r * cols + c)] * x[(size_t) c];
        return y;
    }
    Rows times(const Rows& x) const {
        Rows y;
        for (const std::vector<double>& row : x) y.push_back(times(row));
        return y;
    }
};

inline std::vector<double> rms_norm(const std::vector<double>& x, const std::vector<double>& w, double eps, size_t from = 0) {
    double sum = 0;
    for (size_t i = 0; i < w.size(); ++i) sum += x[from + i] * x[from + i];
    std::vector<double> y(w.size());
    for (size_t i = 0; i < w.size(); ++i) y[i] = x[from + i] * w[i] / std::sqrt(sum / (double) w.size() + eps);
    return y;
}

/// A head turned by its position: pairs (i, i + half), the angle position x theta^(-i / half).
inline void rotate(std::vector<double>& head, double theta, int64_t pos) {
    const size_t half = head.size() / 2;
    for (size_t i = 0; i < half; ++i) {
        const double a = (double) pos * std::pow(theta, -(double) i / (double) half), x = head[i], y = head[i + half];
        head[i] = x * std::cos(a) - y * std::sin(a);
        head[i + half] = x * std::sin(a) + y * std::cos(a);
    }
}

/// Half `half` (0 or 1) of a layer's two-tap grouped convolution over the block's rows. `dyn` rows are [half][tap][group], `base` is [half][tap][width].
inline Rows convolve(const Rows& x, const Rows& dyn, const std::vector<double>& base, int half, int group) {
    const size_t width = x[0].size(), groups = width / (size_t) group;
    Rows y(x.size(), std::vector<double>(width, 0.0));
    for (size_t t = 0; t < x.size(); ++t)
        for (size_t tap = 0; tap < 2 && tap <= t; ++tap)   // there is no row before the block's first
            for (size_t c = 0; c < width; ++c)
                y[t][c] += (base[((size_t) half * 2 + tap) * width + c] + dyn[t][((size_t) half * 2 + tap) * groups + c / (size_t) group]) * x[t - tap][c];
    return y;
}

struct Draft {
    std::vector<int32_t> ids;            ///< one a position after the anchor
    std::vector<double> chance;          ///< the best score's share among the row's candidates
    std::vector<double> margin;          ///< how far the best score lies above the next: a draft closer than another arithmetic's rounding may fall either way there
    Rows hidden;                         ///< the block's rows after the last layer, before the final norm
};

class Drafter {
public:
    /// The target's part: the embedding of a token, and its head's scores of every token for a normed row.
    std::function<std::vector<double>(int32_t)> embed;
    std::function<std::vector<double>(const std::vector<double>&)> head;

    bool load(const Dflash2Weights& w, std::string& err) {
        shape_ = w.shape;
        bool ok = take(w, w.fc, fc_, err) && take(w, w.selector, selector_, err) && take(w, w.predecessor, predecessor_, err) && take(w, w.successor, successor_, err);
        context_norm_.assign(w.context_norm.begin(), w.context_norm.end());
        norm_.assign(w.norm.begin(), w.norm.end());
        listed_ = w.listed;
        layers_.assign(w.layers.size(), Layer{});
        for (size_t i = 0; ok && i < layers_.size(); ++i) {
            const Dflash2Weights::Layer& from = w.layers[i];
            Layer& l = layers_[i];
            ok = take(w, from.q, l.q, err) && take(w, from.k, l.k, err) && take(w, from.v, l.v, err) && take(w, from.o, l.o, err) && take(w, from.gate, l.gate, err) && take(w, from.up, l.up, err) &&
                 take(w, from.down, l.down, err) && take(w, from.conv_attn, l.conv_attn, err) && take(w, from.conv_mlp, l.conv_mlp, err);
            l.attn_norm.assign(from.attn_norm.begin(), from.attn_norm.end());
            l.mlp_norm.assign(from.mlp_norm.begin(), from.mlp_norm.end());
            l.q_norm.assign(from.q_norm.begin(), from.q_norm.end());
            l.k_norm.assign(from.k_norm.begin(), from.k_norm.end());
            l.base_attn.assign(from.base_attn.begin(), from.base_attn.end());
            l.base_mlp.assign(from.base_mlp.begin(), from.base_mlp.end());
        }
        reset(0);
        return ok;
    }

    /// Forgets the text: the next commit is of position `pos`.
    void reset(int64_t pos) {
        from_ = pos;
        for (Layer& l : layers_) l.keys.clear(), l.values.clear();
    }
    int64_t end() const { return from_ + (int64_t) layers_[0].keys.size(); }

    /// A kept token's taps, one after the other in the order of the target layers, at position end().
    void commit(const std::vector<double>& taps) {
        const std::vector<double> context = rms_norm(fc_.times(taps), context_norm_, shape_.eps);
        const int64_t pos = end();
        for (Layer& l : layers_) {
            l.keys.push_back(keys(l, l.k.times(context), pos));
            l.values.push_back(l.v.times(context));
        }
    }

    /// A token the text uses: where the drafter lists its tokens, the head scores the last 1024 others the text used as well. An anchor is noted by its draft; a prompt's are the caller's to note. They outlive a reset(), as the engine keeps them from one request to the next.
    void note(int32_t id) {
        const auto in = [id](const std::vector<int32_t>& v) { return std::find(v.begin(), v.end(), id) != v.end(); };
        if (listed_.empty() || in(listed_) || in(noted_)) return;
        if (noted_.size() == 1024) noted_.erase(noted_.begin());
        noted_.push_back(id);
    }

    /// The drafts after `anchor`, the token at position end().
    Draft draft(int32_t anchor) {
        note(anchor);
        Rows x{embed(anchor)};
        for (int t = 1; t < shape_.block; ++t) x.push_back(embed(shape_.mask_id));
        for (const Layer& l : layers_) {
            attention_half(l, x);
            mlp_half(l, x);
        }
        Draft d;
        d.hidden = x;
        int32_t before = anchor;
        for (int t = 1; t < shape_.block; ++t) {
            const std::vector<double> row = rms_norm(x[(size_t) t], norm_, shape_.eps);
            before = pick(row, before, d);
        }
        return d;
    }

private:
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_attn, conv_mlp;
        std::vector<double> attn_norm, mlp_norm, q_norm, k_norm, base_attn, base_mlp;
        Rows keys, values;   // of the context, position by position from from_
    };

    static bool take(const Dflash2Weights& w, const Dflash2Matrix& m, Mat& out, std::string& err) {
        std::vector<uint16_t> raw;
        if (!w.rows(m, 0, m.rows, raw, err)) return false;
        out.rows = m.rows;
        out.cols = m.cols;
        out.v.resize(raw.size());
        std::transform(raw.begin(), raw.end(), out.v.begin(), [&](uint16_t h) { return (double) basalt::kernels::f32_from_bf16(h) * (double) m.scale; });
        return true;
    }

    /// Heads side by side in `flat`, each normed and turned at `pos`.
    std::vector<double> heads(const std::vector<double>& flat, const std::vector<double>& norm, int64_t pos) const {
        std::vector<double> out;
        for (size_t at = 0; at < flat.size(); at += norm.size()) {
            std::vector<double> head = rms_norm(flat, norm, shape_.eps, at);
            rotate(head, shape_.theta, pos);
            out.insert(out.end(), head.begin(), head.end());
        }
        return out;
    }
    std::vector<double> keys(const Layer& l, const std::vector<double>& flat, int64_t pos) const { return heads(flat, l.k_norm, pos); }

    /// Row t of the block looks at the `window` positions that end with its own: the context it still reaches and the block's rows up to t (every row of the block, if not causal).
    std::vector<double> attend(const Layer& l, const Rows& q, const Rows& k, const Rows& v, size_t t) const {
        const int hd = shape_.head_dim, share = shape_.n_head / shape_.n_kv;
        const int64_t pos = end() + (int64_t) t, first = pos - shape_.window + 1, last = shape_.causal ? pos : end() + shape_.block - 1;
        std::vector<double> out;
        for (int h = 0; h < shape_.n_head; ++h) {
            const size_t kv = (size_t) (h / share * hd);
            std::vector<double> score, sum((size_t) hd, 0.0);
            std::vector<const std::vector<double>*> value;
            for (int64_t p = std::max(first, from_); p <= last; ++p) {
                const bool own = p >= end();
                const std::vector<double>& key = own ? k[(size_t) (p - end())] : l.keys[(size_t) (p - from_)];
                double dot = 0;
                for (int i = 0; i < hd; ++i) dot += q[t][(size_t) (h * hd + i)] * key[kv + (size_t) i];
                score.push_back(dot / std::sqrt((double) hd));
                value.push_back(own ? &v[(size_t) (p - end())] : &l.values[(size_t) (p - from_)]);
            }
            const double top = *std::max_element(score.begin(), score.end());
            double total = 0;
            for (double& s : score) total += s = std::exp(s - top);
            for (size_t j = 0; j < score.size(); ++j)
                for (int i = 0; i < hd; ++i) sum[(size_t) i] += score[j] / total * (*value[j])[kv + (size_t) i];
            out.insert(out.end(), sum.begin(), sum.end());
        }
        return out;
    }

    Rows normed(const Rows& x, const std::vector<double>& w) const {
        Rows y;
        for (const std::vector<double>& row : x) y.push_back(rms_norm(row, w, shape_.eps));
        return y;
    }
    static void add(Rows& x, const Rows& y) {
        for (size_t t = 0; t < x.size(); ++t)
            for (size_t c = 0; c < x[t].size(); ++c) x[t][c] += y[t][c];
    }

    void attention_half(const Layer& l, Rows& x) const {
        const Rows n = normed(x, l.attn_norm), dyn = l.conv_attn.times(n), in = convolve(n, dyn, l.base_attn, 0, shape_.conv_group), v = l.v.times(in);
        Rows q = l.q.times(in), k = l.k.times(in), out;
        for (size_t t = 0; t < x.size(); ++t) {
            q[t] = heads(q[t], l.q_norm, end() + (int64_t) t);
            k[t] = keys(l, k[t], end() + (int64_t) t);
        }
        for (size_t t = 0; t < x.size(); ++t) out.push_back(attend(l, q, k, v, t));
        add(x, convolve(l.o.times(out), dyn, l.base_attn, 1, shape_.conv_group));
    }
    void mlp_half(const Layer& l, Rows& x) const {
        const Rows n = normed(x, l.mlp_norm), dyn = l.conv_mlp.times(n), in = convolve(n, dyn, l.base_mlp, 0, shape_.conv_group), u = l.up.times(in);
        Rows g = l.gate.times(in);
        for (size_t t = 0; t < g.size(); ++t)
            for (size_t c = 0; c < g[t].size(); ++c) g[t][c] = g[t][c] / (1.0 + std::exp(-g[t][c])) * u[t][c];
        add(x, convolve(l.down.times(g), dyn, l.base_mlp, 1, shape_.conv_group));
    }

    /// The best of the row's candidates after `before`: the head's top_k tokens (of the listed and then the noted ones, where there is a list; the earlier first among equals), each with the selector's word on
    /// the pair. The head's scores stand in for their log probabilities: the two differ by one number a row, which moves neither the pick nor the chance.
    int32_t pick(const std::vector<double>& row, int32_t before, Draft& d) const {
        const std::vector<double> scores = head(row), h = selector_.times(row);
        std::vector<int32_t> ids = listed_;
        ids.insert(ids.end(), noted_.begin(), noted_.end());
        if (ids.empty())
            for (size_t i = 0; i < scores.size(); ++i) ids.push_back((int32_t) i);
        std::stable_sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) { return scores[(size_t) a] > scores[(size_t) b]; });
        ids.resize(std::min(ids.size(), (size_t) shape_.top_k));
        int32_t best = ids[0];
        double best_score = -std::numeric_limits<double>::infinity(), total = 0;
        std::vector<double> all;
        for (const int32_t id : ids) {
            double s = scores[(size_t) id];
            for (int r = 0; r < shape_.rank; ++r) s += predecessor_.v[(size_t) ((int64_t) before * shape_.rank + r)] * h[(size_t) r] * successor_.v[(size_t) ((int64_t) id * shape_.rank + r)];
            all.push_back(s);
            if (s > best_score) best_score = s, best = id;
        }
        for (const double s : all) total += std::exp(s - best_score);
        d.ids.push_back(best);
        d.chance.push_back(1.0 / total);
        std::sort(all.begin(), all.end(), std::greater<double>());
        d.margin.push_back(all.size() > 1 ? all[0] - all[1] : std::numeric_limits<double>::infinity());
        return best;
    }

    Dflash2Shape shape_;
    Mat fc_, selector_, predecessor_, successor_;
    std::vector<double> context_norm_, norm_;
    std::vector<int32_t> listed_, noted_;
    std::vector<Layer> layers_;
    int64_t from_ = 0;
};

}  // namespace dflash2_ref
