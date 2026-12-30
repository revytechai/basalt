// include/basalt/model/op_session.hpp - the serving session of a model that runs on a backend through its op table (backend/op_model.hpp).
//
// generate, serve, basalt-bench and the quality suite share one interface to a model, ModelSession (adapter.hpp). An OpSession is that
// interface over any backend::OpModel, so a model on the backends needs no session of its own. It serves one sequence, and the pick is the
// device's greedy pick or, for a sampled request, the host reference sampler over the returned logits (backend/sampler_reference.hpp),
// the Philox stream of the engine's GPU sampler, so one seed gives one text on either backend.
//
// A serving window is one token, or up to set_window_rows() of them for a model that can take rows back: the last accepted token and drafts of the tokens after it, whoever drafted
// them. Every row is picked as if it ran alone (its own logits, draw number, history and thinking phase), the server keeps the rows whose drafts the picks confirm, and the next
// window's position drops the rest: the text is the one of windows of one token.
//
// The server's caches work through it as through the engine's session, for a model that saves its running state (backend/op_model.hpp):
//   * the prompt cache: a checkpoint is the model's running state as host bytes, all of it in RunningState::head and no device region (a region is a CUDA pointer); a request
//     that shares a prefix goes on from the checkpoint and reads only what is new;
//   * a parked conversation: its cells in the store's own form (core::ConversationKv), then the running state, then its tokens (set_history), with which the model takes it over.
// A request that starts at an earlier position is placed by place(): the model's rewind when it can, else a reset and a replay of the tokens this session kept, so the text is
// right and the time is the prompt's again. A model call that failed leaves the model at no position: place() puts it right before the next request reads anything.
//
// The limits of this session, each a row of the feature-parity matrix and each a named refusal here, never a silent difference:
// the windows of several requests run one after another, not in one pass, and a device failure ends the engine for all of them; no cells copied from slot to slot (the server takes them
// through its conversation cache) or streamed to disk without an image in RAM; the model's own drafter follows the first slot alone; no drafts drawn from a drafter's own distribution (speculative sampling); no images; a request's
// own device arrays (SamplerParams::logit_bias, allow_mask: CUDA pointers) are refused, the host forms the server uses (set_logit_bias, resample_row) are served.
// Sampling follows the engine's chain: any top_k (above 64 or 0 the whole row is sorted on the host), top_p, min_p, penalties, the narrow list's top_a, tfs, typical, xtc,
// dynamic temperature and smoothing, and the thinking temperature until the closing tag.
//
// This header includes adapter.hpp, which still includes a CUDA header for its cudaStream_t; nothing here uses it.
#pragma once

#include "basalt/backend/op_model.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/draft_pace.hpp"
#include "basalt/model/draft_source.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::model {

/// The sampler of a request as the backends' reference sampler takes it, or the reason this session cannot run it (`why`, with false).
bool backend_sampler_params(const kernels::SamplerParams& in, backend::SamplerParams& out, std::string& why);

class OpSession final : public ModelSession {
public:
    /// `model` outlives the session. `label` names the model in the refusals ("qwen4").
    OpSession(backend::OpModel& model, std::string label) : model_(model), label_(std::move(label)), drafts_(model.drafter(), model.vocab(), label_) {}

    Result decode_window(const DecodeRequest& r) override;
    /// Reads in passes of max_rows() tokens and asks the request's `stop` before each, and the model asks it inside a long one (OpModel::set_stop): a client that goes away, and every request behind it, waits for no more than that.
    Result prefill_chunk(const PrefillRequest& r) override;
    Result copy_logits(int row, float* out) override;
    /// Rows row0.. of the last window: each pick's log probability and the row's `top` likeliest tokens, kernels::kLogprobStride floats a row (kernels/logprobs.hpp), from the raw logits.
    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    /// The widest window a scoring request (ppl=, score=) may send: every row is kept, so it needs no rewind.
    int max_verify_window() const override { return std::max(1, model_.window_rows()); }
    /// The rows of a serving window, the accepted token and its drafts (--spec). Never more than the model can take back (OpModel::draft_rows): without that it stays 1.
    void set_window_rows(int rows) { window_ = std::max(1, std::min(rows, model_.draft_rows())); }
    /// The rows of a window of the model's own drafts; without a drafter those of a lookup's, which the server draws from here for a sampled request.
    int max_window() const override { return drafts_.block() > 0 ? std::min(window_, drafts_.block() + 1) : window_; }
    int max_lookup_window() const override { return window_; }
    bool copy_drafts() const override { return window_ > 1; }
    /// The drafts of the model's own drafter (draft_source.hpp). NotImplemented, which the server takes as a round without drafts, where there is no drafter, where it has read too little
    /// of the text, until the next request once it has failed, and in the rounds that are faster without (draft_pace.hpp).
    Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    /// Whether the rounds without drafts are chosen by the clock (the default) or none is (--reproducible). `now`: a test's clock, in milliseconds.
    void set_timed_drafts(bool timed, DraftPace::Clock now = {}) { pace_.set(timed, std::move(now)); }
    /// The logit bias of the requests that follow (host array of n_vocab floats, -inf bans; null clears it): added to the logits before every draw, greedy ones too.
    Result set_logit_bias(const float* bias) override;
    /// The bias is this session's own, so a request in a slot (every served request runs in one) may carry one.
    bool slot_logit_bias() const override { return true; }
    /// Draws the last window's token again under a token mask (bit v & 31 of word v >> 5 clear bans v) and a bias over the same logits. The draw is the row's own number with the
    /// mask's bit (or the bias's, when there is no mask), so the refused draw is not used again.
    Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;

    int64_t positions() const { return model_.position(); }

    // ---- the server's caches
    /// --prompt-cache-every: a long message is also checkpointed every this many tokens (0: at its turn boundaries alone).
    int64_t prompt_checkpoint_rows() const override { return checkpoint_every_; }
    void set_prompt_checkpoint_rows(int64_t rows) { checkpoint_every_ = std::max<int64_t>(rows, 0); }
    /// Whether a checkpoint is cut where several held prompts part, for a session beside this one to go on from. There is no copy from session to session here: the server takes the cells through
    /// its conversation cache, and asks only where that is on.
    bool shares_prompt_prefixes() const override { return others_; }

    // ---- other requests beside this one
    /// Sessions of other sequences of the same model serve requests of their own (--max-running above 1), in turns with this one, on the server's one thread.
    void set_others(bool there) { others_ = there; }
    /// Beside running requests a prompt is read in parts, and their windows run between two parts: a part has the rows that take kPartMs at the speed of the last one, so the others wait about that
    /// long whatever the device. The rows of a part change no bit of the text. A lone request reads in the same parts: one that comes meanwhile need not wait for its end.
    int prefill_window_rows() const override { return others_ ? part_rows() : 0; }
    int prefill_beside_rows() const override { return others_ ? INT32_MAX : 1; }   ///< never on a second thread: the sequences share the model's scratch
    static constexpr double kPartMs = 1000;
    static constexpr int kPartStep = 16, kPartFirst = 64, kPartMost = 4096;   ///< a part's rows: a multiple of kPartStep; kPartFirst until a part was timed
    /// A prompt goes through the model in passes. The first has kPassFirst rows and says how fast the device is: a pass within kPassMs is followed by one of twice the rows, up to the model's
    /// max_rows(), and one over kPassLongMs by one of half. A fast device soon reads in long passes, where the kernels for many rows are, and a slow one never makes a pass that outlives the wait
    /// for it. Without the clock (--reproducible) every pass has max_rows().
    static constexpr int kPassFirst = 16;
    static constexpr double kPassMs = 1000, kPassLongMs = 4000;
    size_t running_bytes() const override { return (size_t) model_.running_bytes(); }
    /// The running state at `pos`, whole in `s.head` (no region). Without `save` the head has its size and no contents, which is what a restore asks for.
    Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    /// The state goes back into the model. After restore_cells() it waits for set_history(): the model takes a conversation over with its tokens.
    Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    Result set_history(const int32_t* tokens, int64_t n) override;
    int64_t disk_row_cells() const override;

private:
    /// The ONE place a request is put at its position: the model is at `pos` with room for n more. At the next position: nothing to do. Earlier: the model's rewind_to when it
    /// has one, else reset() and a replay of the first `pos` tokens kept in history_. Later than the next position: refused, for the tokens between are not known. After a call
    /// of the model that failed (failed_) every position is placed anew: rewound when the call can be taken back, else read again.
    Result place(int64_t pos, int64_t n);
    Result failed_call(const std::string& why);   ///< a model call failed: the model is at no position until place() or a restore puts it at one
    Result replay(int64_t upto);        ///< reset(), then the first `upto` tokens of history_ through the model
    void keep(const int32_t* tokens, int n, int64_t pos);   ///< history_ holds the tokens of positions 0 .. pos + n - 1 (those after pos are replaced)
    backend::OpModel& model_;
    std::string label_;
    /// The thinking phase of a request (the closing tag ends it): per request, reset when a request starts.
    struct Phase {
        bool enabled = false, answer = false;
        float temperature = -1.0f;
        int32_t close_id = -1, seq[4] = {-1, -1, -1, -1};
        int seq_n = 0, matched = 0;
        bool active() const { return enabled && !answer; }
        void reset(const kernels::SamplerParams* sp);
        void observe(int32_t token);
    };
    /// The pick over `logits` (a copy of the model's, the bias added, a mask applied) under the stored draw; -1 with `why` when it cannot.
    int pick(std::vector<float>& logits, const std::vector<float>& bias, const uint32_t* mask, const backend::SamplerParams& draw, const int32_t* history, int n_history,
             std::string& why) const;
    /// Row `row` of the last window's logits, downloaded now when the window needed only the picks. Good until the next call of it.
    Result rows_logits(int row, const float*& out);
    std::vector<int32_t> history_;       ///< the token at each position the model has taken, for the replay
    /// Where the logits of the last window's window_rows_ rows are: nowhere any more, all in logits_, or on the device, with row fetched_ of them (-1: none) in logits_.
    enum class RowsAt { None, Host, Device };
    RowsAt rows_at_ = RowsAt::None;
    std::vector<float> logits_;
    int window_rows_ = 1, fetched_ = -1;
    std::vector<float> bias_;            ///< set_logit_bias: n_vocab floats, empty for none
    Phase phase_;
    bool new_request_ = true;            ///< the next window starts a request: its phase is reset from that window's sampling
    int64_t checkpoint_every_ = 0;
    bool others_ = false;                ///< set_others
    double row_ms_ = 0;                  ///< a prompt row's time in the last part read, 0 before the first
    int part_rows() const;
    int pass_rows_ = kPassFirst;         ///< what the passes so far gave
    int pass_rows() const;               ///< the rows of the next pass, within max_rows()
    /// One pass over the `n` tokens of a prompt, timed: a whole one sets the rows of the next.
    bool read_pass(const int32_t* tokens, int n, std::string& err);
    bool failed_ = false;                ///< the last model call failed in the middle (or its recovery did)
    int64_t restoring_ = -1;             ///< restore_cells() put the cells of this many positions in; their running state and tokens are still to come
    std::vector<uint8_t> restoring_state_;   ///< that running state, until set_history() brings the tokens
    int window_ = 1;                     ///< set_window_rows
    /// A row of the last window: how its token was drawn (for resample_row) and the thinking phase before its pick and after it.
    struct Row { backend::SamplerParams draw; Phase before, after; };
    std::vector<Row> rows_;
    int64_t rows_pos_ = 0;               ///< the position of rows_[0]
    /// The settings row `t` of a window draws with in phase `phase`: the request's, the thinking temperature in force until the closing tag. False with `why` when the backend has not them.
    bool row_draw(const kernels::SamplerParams* sp, const Phase& phase, int t, backend::SamplerParams& out, bool& on_host, std::string& why) const;
    /// decode_window's two halves: the model's call over the rows (with `want_logits` every row's come to the host at once), then the token of each row, in rows_ and the request's outputs.
    Result run_rows(const DecodeRequest& r, bool want_logits, std::vector<int>& device_picks);
    Result pick_rows(const DecodeRequest& r, const Row& first, bool host_pick, const std::vector<int>& device_picks);
    std::vector<int32_t> draw_history_;   ///< the window's histories, draw_history_len_ tokens a row
    int draw_history_len_ = 0;
    bool drawn_ = false;
    DraftSource drafts_;                  ///< the model's own drafter, and what of the text it has read
    DraftPace pace_;                      ///< whether its drafts are worth their time
};

}  // namespace basalt::model
