// include/basalt/models/qwen4a3b/dflash2_pass.hpp - the DFlash 2 block drafter on a backend: its context rings and its draft pass, on the backend's ops.
//
// commit() turns a kept token's hidden states into a key and a value per layer, at the token's position in a ring; draft() runs the block (the anchor, then mask tokens) through the layers
// and walks the head's best tokens with the selector. The walk is the host's: seven positions of sixteen candidates, whose codebook rows are read from the pack.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/models/qwen4a3b/dflash2_weights.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4a3b {

/// What the drafter reads of its target, on the same device.
struct Dflash2TargetSpans {
    backend::Span embedding;   ///< the table embed_gather reads, [n_vocab][n_embd]
    backend::Span head;        ///< the target's own plane head_i8_w8a8 reads: [n_vocab][n_embd] codes, then their scales
    int n_vocab = 0;
};

struct Dflash2Drafts {
    std::vector<int32_t> ids;
    std::vector<float> chance;   ///< the best score's share among the row's candidates
};

class Dflash2Pass {
public:
    static constexpr int kCommitRows = 16;   ///< the most rows one commit takes

    Dflash2Pass() = default;
    Dflash2Pass(const Dflash2Pass&) = delete;
    Dflash2Pass& operator=(const Dflash2Pass&) = delete;
    ~Dflash2Pass();

    /// Puts the weights on the device and allocates the rings and the scratch. `weights` is kept (its codebooks are read at every draft).
    bool open(backend::Device& device, const Dflash2Weights& weights, const Dflash2TargetSpans& target, std::string& err);
    /// The device bytes open() takes for `weights` beside a target of `n_vocab` tokens, without a device; and the bytes this one took.
    static uint64_t plan_bytes(const Dflash2Weights& weights, int n_vocab);
    uint64_t device_bytes() const;

    /// Forgets the text: the next commit may be of any position.
    void reset();
    /// Tokens the text uses. Where the drafter lists its tokens, the head scores the last 1024 others that were noted as well; a draft notes its anchor.
    void note(const int32_t* ids, int n);
    /// The hidden states of the tokens at pos, pos + 1, ...: f32 [rows][targets x n_embd]. Positions follow each other without a gap. Fewer than kCommitRows rows are copied and wait: they are
    /// read into the ring together, once there are as many or a block needs them.
    bool commit(backend::Span taps, int64_t pos, int rows, std::string& err);
    /// Up to `n` (1 to block - 1) drafts of the tokens after `anchor`, the token at `pos`, the position after the last committed one.
    bool draft(int32_t anchor, int64_t pos, int n, Dflash2Drafts& out, std::string& err) { return begin(anchor, pos, n, err) && end(out, err); }
    /// The same in two halves: the block goes to the device; its drafts are read and walked.
    bool begin(int32_t anchor, int64_t pos, int n, std::string& err);
    bool end(Dflash2Drafts& out, std::string& err);
    const Dflash2Shape& shape() const { return weights_.shape; }
    int64_t taps_width() const { return weights_.fc.cols; }   ///< the values commit() reads of a row

    /// The last draft's rows after the last layer, f32 [n + 1][n_embd]: what a test compares.
    backend::Span hidden() const { return x_; }

private:
    using Span = backend::Span;
    struct Product { Span w; int rows = 0, cols = 0; float scale = 1.0f; };
    struct Layer {
        Product q, k, v, o, gate, up, down, conv_attn, conv_mlp;
        Span attn_norm, mlp_norm, q_norm, k_norm, base_attn, base_mlp;
        Span keys, values;   // the ring, f16 [page][kv head][cell of the page][head_dim]
    };
    struct Wrap { const Product& kernel; Span norm, base; };   // what a layer's half is wrapped in

    backend::Outcome fresh(uint64_t count, backend::Dtype type, Span& out);
    backend::Outcome put(const std::vector<float>& v, Span& out);
    bool load(const Dflash2Matrix& m, Product& out, std::string& err);
    bool load_layer(const Dflash2Weights::Layer& from, Layer& to, std::string& err);
    backend::Outcome gather_head();                         // head_: the rows of the tokens the drafter may propose
    backend::Outcome head_row(int32_t id, int row);         // the target's row `id` into head_'s row `row`
    backend::Outcome fetch_noted();                         // the rows of the tokens noted since the last draft
    int32_t token_of(int32_t row) const;                    // of a row of head_ (-1: none)
    backend::Outcome allocate();
    backend::Outcome read(Span taps, int64_t pos, int rows);   // hidden states into the ring
    backend::Outcome read_waiting();
    backend::Outcome place(int64_t pos, int rows);         // the rows' positions: their cells, and their angles
    backend::Outcome select(int64_t pos, int rows);         // the cells each row of the block looks at
    backend::Outcome times(const Product& p, Span x, Span y, int rows);
    backend::Outcome turn(Span heads, int rows, int n_heads);   // each row's heads by its position
    backend::Outcome store(const Layer& l, Span x, int rows);   // the rows' keys and values into the ring
    backend::Outcome attend(const Layer& l, int rows);          // in_ -> y_
    backend::Outcome mlp(const Layer& l, int rows);             // in_ -> y_
    backend::Outcome enter(const Wrap& w, int rows);            // x_ -> in_
    backend::Outcome leave(const Wrap& w, int rows);            // x_ += y_
    backend::Outcome block(int32_t anchor, int64_t pos, int rows);
    backend::Outcome score(int rows);
    bool walk(int32_t anchor, int n, Dflash2Drafts& out, std::string& err);

    backend::Device* dev_ = nullptr;
    std::vector<backend::Buffer> owned_;
    Dflash2Weights weights_;
    Dflash2TargetSpans target_;
    core::Dflash2CtxRows noted_;   // the tokens in head_'s rows after the listed ones
    Span head_;
    int head_rows_ = 0;
    int64_t n_embd_ = 0;
    int ring_ = 0, seen_ = 0;   // the ring's cells; the most cells one row looks at
    int64_t from_ = 0, end_ = 0;
    bool empty_ = true;
    int waiting_ = 0;       // the last committed rows, whose hidden states are in waiting_taps_ and not in the ring
    Span waiting_taps_;
    int32_t anchor_ = 0;   // of the block begun, and its drafts (0: none begun)
    int begun_ = 0;

    Product fc_, selector_;
    Span context_norm_, norm_;
    std::vector<Layer> layers_;
    // rows of the pass
    Span ids_, cells_, rows_, angles_, pages_, sel_;
    Span x_, n_, in_, dyn_, y_, q_, qn_, k_, kn_, v_, part_, gate_, up_;
    Span logits_, topk_;
    Span found_, best_, best_score_, sel_h_;   // found_ holds the other three
};

}  // namespace basalt::models::qwen4a3b
