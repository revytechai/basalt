// src/models/qwen4a3b/vulkan_rewind.hpp - taking back tokens a sequence of VulkanModel has read, and checkpoints of its running state.
//
// What a token leaves behind is of two kinds:
//   * positional: the K and V cells and the pooled keys of the completed index blocks, each at a place its position gives. They stay right below any earlier position, and the
//     positions after it are written again before anything reads them (the selection stops at the query's own position, and the open block scores with `dead`). Nothing is kept.
//   * running: the delta-net's recurrent state and convolution history, the n-gram block's history and the raw keys of the open index block (`tail`). Each token writes over them.
// For the running kind a window (one call of T rows, made while armed) keeps:
//   * delta-net state and history: a copy from before the window, and each row's inputs of the two ops that advance them (the model writes those rows into the window's own
//     buffers, so they cost no copy). Keeping K rows puts the copy back and runs the two ops over the K rows, as the engine's commit does
//     (src/models/qwen4exp/decode/verify/commit.cpp:163).
//     A log of ONE window, a drafting one, makes no copy of them. The window leaves the new state and history where the copy would be, and the two places trade: the old ones are still
//     there. Taking the window back trades again, and rows that are kept run from the old state into the new one's place. So these spans move from window to window, and place() alone
//     says where they are. A log of more windows needs each one's own copy of what was before it, and copies.
//   * the open block's raw keys: the same (commit.cpp:161: the snapshot, then the kept rows appended).
//   * the n-gram history: a copy from before every row, so it is put back without a replay.
// A replay gives the bits of the rows' own run: the ops take their rows in order, and row t reads nothing after t.
//
// One log belongs to one sequence and holds nothing shared: two sequences on a device have a log and a token history each.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4a3b {

/// The sizes the running state follows from.
struct RewindShape {
    int gdn_dim = 0, gdn_k_heads = 0, gdn_v_heads = 0;   ///< the delta-net's head width S, key heads and value heads
    int idx_dim = 0, idx_block = 0, n_rot = 0;           ///< the index: a key's width, cells to a block, rotated dims
    uint64_t ngram_floats = 0;                           ///< the n-gram block's whole history
    int rows = 1;                                        ///< the most rows of one call
    uint64_t channels() const { return (uint64_t) (2 * gdn_k_heads + gdn_v_heads) * gdn_dim; }
    uint64_t state_floats() const { return (uint64_t) gdn_dim * gdn_v_heads * gdn_dim; }
    uint64_t tail_floats() const { return (uint64_t) (idx_block - 1) * idx_dim; }
};

/// A layer's running state on the device: a delta-net layer's recurrent state and history, or an attention layer's raw keys.
struct RewindLayer {
    bool sparse = false;
    backend::Span state, hist;
    backend::Span tail;
    /// The key of the sequence's first cell, which the open block scores with. A checkpoint carries it, as the engine's does, so that a sequence taken over is whole; no reply
    /// depends on it today: the open block is always taken, and an empty one counts no cells (qsa_block_topk.comp).
    backend::Span dead;
};

/// Device bytes of `windows` windows (and the replay's scratch), and the bytes of the running state itself.
uint64_t rewind_window_bytes(const RewindShape& s, int gdn_layers, int sparse_layers, int windows);
uint64_t rewind_state_bytes(const RewindShape& s, int gdn_layers, int sparse_layers);

class RewindLog {
public:
    /// The spans one call writes its rows' inputs to: layer() points them at the window's buffers.
    struct Rows { backend::Span *qkv, *h, *gate, *beta, *idx_raw; };
    /// Where a delta-net layer's state and history are, and where a call has to leave them (count 0: in the same place).
    struct Place { backend::Span state, hist, state_out, hist_out; };

    RewindLog() = default;
    ~RewindLog() { close(); }
    RewindLog(const RewindLog&) = delete;
    RewindLog& operator=(const RewindLog&) = delete;

    /// `identity` names the pack the state belongs to: a checkpoint of another one is refused. `windows` may be 0 (checkpoints only). `dev` and the spans outlive the log.
    backend::Outcome open(backend::Device& dev, const RewindShape& shape, std::vector<RewindLayer> layers, backend::Span ngram, backend::Span rope_table, int windows, uint64_t identity);
    void close();
    /// The log forgets its windows (the sequence starts over).
    void clear();

    // ---- one call of the model, while armed
    void arm(bool on) { armed_ = on; }
    bool recording() const { return cur_ != nullptr; }
    backend::Outcome begin(int pos, int rows);                                    ///< nothing unless armed
    backend::Outcome layer(backend::Queue& q, int l, const Rows* rows);           ///< before layer l advances its state; `rows` null for the one-row call
    Place place(int l) const;                                                     ///< for the call running, or between two calls
    backend::Outcome ngram(backend::Queue& q, int row);                         ///< before the n-gram block reads row `row`
    void end();                                                                   ///< the call ran to its end

    /// A call began and did not run to its end: the running state is of no position until it is taken back, restored or cleared.
    bool broken() const { return broken_; }

    /// Puts the running state back to position `pos`: 0, or a row of a kept window. `now` is the sequence's position. Refused with nothing changed when the state is gone.
    backend::Outcome to(backend::Queue& q, int pos, int now);

    // ---- checkpoints: the running state as host bytes, with the position and a hash of the tokens before it
    uint64_t checkpoint_bytes() const;
    backend::Outcome save(backend::Queue& q, int pos, const std::vector<int32_t>& tokens, uint8_t* dst, uint64_t bytes);
    /// Refused, with nothing changed, unless the sequence has read these same tokens up to `pos`: its cells are then the ones the checkpoint was made with.
    backend::Outcome restore(backend::Queue& q, int pos, int now, const std::vector<int32_t>& tokens, const uint8_t* src, uint64_t bytes);

private:
    struct Window {
        int pos = 0, rows = 0;            // rows kept in it (fewer once a rewind dropped the end)
        int layers = 0, ngrams = 0;       // what is saved so far, for a call that failed in the middle
        bool live = false, whole = false; // whole: the call ran to its end
        std::vector<backend::Buffer> layer;   // [layer]: the state's copy, then the rows
        backend::Buffer ngram;                // [row]: the history before it
    };
    struct Region { backend::Buffer buf; uint64_t offset = 0, bytes = 0; };

    backend::Span part(const backend::Buffer& b, uint64_t at, uint64_t count, backend::Dtype t = backend::Dtype::F32) const;
    std::vector<Region> regions() const;
    backend::Outcome alloc(uint64_t bytes, backend::Buffer& out);
    backend::Outcome alloc_filled(const void* data, uint64_t bytes, backend::Buffer& out);
    backend::Outcome replay(backend::Queue& q, const Window& w, int keep);
    backend::Outcome replay_keys(backend::Queue& q, int l, const Window& w, int keep);    // an attention layer's open block
    backend::Outcome replay_state(backend::Queue& q, int l, const Window& w, int keep);   // a delta-net layer's state and history
    bool trades() const { return windows_.size() == 1; }   // one window: the state changes places with it, more: copies
    void trade();
    Window* window_at(int pos);                    // the call kept that has `pos` among the rows it can go back to, or null
    std::string gone(int pos, int now) const;      // why no call kept reaches `pos`
    void drop_from(int pos);
    uint64_t history_hash(const std::vector<int32_t>& tokens, int pos) const;

    backend::Device* dev_ = nullptr;
    RewindShape shape_;
    std::vector<RewindLayer> layers_;
    std::vector<RewindLayer> other_;      // trades(): the delta-net layers' second place, which holds what was before the window kept
    backend::Span ngram_, rope_;
    uint64_t identity_ = 0;
    bool armed_ = false, broken_ = false;
    std::vector<Window> windows_;
    Window* cur_ = nullptr;
    // the replay's operands: zeros for the weights that only shape the outputs, the outputs nobody reads, and the cells' places inside a block
    backend::Buffer zeros_, unread_, idx_unread_, block_pos_, cells_;
    int idx_cells_ = 0;
    backend::HostBuffer staging_;         // the checkpoint's bytes on their way, made at the first save or restore
};

}  // namespace basalt::models::qwen4a3b
