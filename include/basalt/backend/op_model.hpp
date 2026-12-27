// include/basalt/backend/op_model.hpp - a model that runs on a backend::Device through its op table, as the serving session
// (model/op_session.hpp) needs it: one sequence of tokens, advanced by steps or by chunks, with the logits and the device's greedy pick.
//
// A second model on the backends implements this and gets generate, serve, the bench and the quality suite through the same session
// (OpSession): the session knows no model, the model knows no server.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::backend {

class OpDrafter;   // op_drafter.hpp

/// Which rows of a batched step get logits: none (a prompt's middle chunks), the last row's (the end of a prompt), or every row's (the parity tests).
enum class HeadRows { None, Last, All };

class OpModel {
public:
    virtual ~OpModel() = default;
    /// The device the model runs on (opened by the caller, outliving the model): the session samples on it.
    virtual Device& device() = 0;
    /// Runs one token at the next position: the logits of the next token (when `logits` is given) and the device's greedy pick.
    virtual bool step(int token, std::vector<float>* logits, int& greedy, std::string& err) = 0;
    /// Runs `n` tokens (1 to max_rows()) in one pass at the next positions; `head` picks the rows that get logits and a pick.
    virtual bool step_batch(const int32_t* tokens, int n, HeadRows head, std::vector<float>* logits, std::vector<int>* greedy, std::string& err) = 0;
    /// The logits of the last step() (not of a step_batch or a prompt), downloaded now: a session that did not ask for them with the step can still draw again over them
    /// (a grammar's masked resample). False with `err` when the last call left none.
    virtual bool last_logits(std::vector<float>& out, std::string& err) { (void) out; err = "this model keeps no logits after a step"; return false; }
    /// The most tokens one step_batch takes: the pass a prompt is read in.
    virtual int max_rows() const = 0;
    /// The most rows of a window whose every row is asked for (a verify window, a scoring request): a model whose prompt passes are longer says less here.
    virtual int window_rows() const { return max_rows(); }
    /// While `stop` is set, a step_batch without logits (HeadRows::None, a prompt's pass) may ask it inside the pass, and where it answers true the pass ends there: step_batch returns false,
    /// stopped() is true, nothing of the pass runs on, and the running state is of no position until a rewind, a restore or a reset, as after a pass that failed. A model without it runs each
    /// pass to its end.
    virtual void set_stop(std::function<bool()> stop) { (void) stop; }
    /// Whether the last step_batch ended because `stop` said so.
    virtual bool stopped() const { return false; }
    /// Forgets the sequence: the next step is position 0.
    virtual bool reset(std::string& err) = 0;
    /// Makes the next token position `pos` again (a position the sequence has passed) without replaying it, when the model can: false with `err` when it cannot
    /// (the default), the model then unchanged. The session falls back to reset() and the tokens it kept (op_session.hpp place()).
    virtual bool rewind_to(int pos, std::string& err) { (void) pos; err = "this model keeps no rewind"; return false; }
    /// While on, the calls made can be taken back row by row by rewind_to (a window whose drafts may be rejected). A model without it does nothing.
    virtual void arm_rewind(bool on) { (void) on; }
    /// The rows of the widest armed call whose last rows rewind_to can take back; 1: none, and no window may hold a draft.
    virtual int draft_rows() const { return 1; }
    /// Whether step_batch(.., HeadRows::All, nullptr, &greedy, ..) leaves every row's logits on the device until the next pass, for row_logits(): a window that needs only the picks
    /// then downloads only those.
    virtual bool keeps_row_logits() const { return false; }
    /// The logits of row `row` of that pass, downloaded now.
    virtual bool row_logits(int row, std::vector<float>& out, std::string& err) { (void) row; (void) out; err = "this model keeps no row's logits after a pass"; return false; }
    /// The model's own drafter, which lives as long as the model; null for none. What it reads of a token is left by every pass, step() or step_batch(), until the next one.
    virtual OpDrafter* drafter() { return nullptr; }
    /// Another sequence over this model's weights, for a request that runs beside this one's: with a position, a state, cells and last logits of its own, everything else shared, so calls of the
    /// two take turns and neither sees the other's. It may outlive this one. Null with `err` when the model has room for no more (the default: it holds one).
    virtual std::unique_ptr<OpModel> beside(std::string& err) { err = "this model holds one sequence"; return nullptr; }

    // ---- a conversation's state on the host, for the caches of the server: what the tokens before a position leave is the running state, which every token writes over, and
    // the cells, each at a place its position gives (they stay right below any earlier position)
    /// The bytes of the running state; 0 for a model that saves none.
    virtual uint64_t running_bytes() const { return 0; }
    /// The running state at position() into `dst`.
    virtual bool save_running(uint8_t* dst, uint64_t bytes, std::string& err) { (void) dst; (void) bytes; err = "this model saves no running state"; return false; }
    /// Back to `pos`, where the state was saved: the sequence must have read the same tokens up to there, and still hold their cells. False with `err`, the model unchanged.
    virtual bool restore_running(int pos, const uint8_t* src, uint64_t bytes, std::string& err) { (void) pos; (void) src; (void) bytes; err = "this model saves no running state"; return false; }
    /// The cells of a layer that has them, page after page in position order: K and V of one form and size, a form with scales in parts of their own (KScale, VScale), and the index's
    /// pooled keys as f32 [cells / index_block + 1][index_dim] (0, 0: none). The sizes are the model's to give: a caller reckons none from an element type.
    struct CellLayer {
        int format = 0;                  ///< the K/V form as the conversation store numbers it (core::ConversationKv::format): 0 fp16, 1 int8 codes with fp16 scales
        uint64_t page_bytes = 0;         ///< of K, and as many of V, a page (all heads)
        uint64_t scale_page_bytes = 0;   ///< of K's scales, and as many of V's, a page; 0: the form has none
        int heads = 0, head_dim = 0, page = 0;   ///< page: the cells of one
        int index_block = 0, index_dim = 0;
    };
    enum class CellPart { K, V, KScale, VScale, Index };
    virtual std::vector<CellLayer> cell_layers() const { return {}; }
    /// `bytes` bytes at `offset` of a part of cell layer `layer` to the host, or from it.
    virtual bool read_cells(int layer, CellPart part, uint64_t offset, void* host, uint64_t bytes, std::string& err) { (void) layer; (void) part; (void) offset; (void) host; (void) bytes; err = "this model gives no cells"; return false; }
    virtual bool write_cells(int layer, CellPart part, uint64_t offset, const void* host, uint64_t bytes, std::string& err) { (void) layer; (void) part; (void) offset; (void) host; (void) bytes; err = "this model takes no cells"; return false; }
    /// The model, at position 0, goes on as the sequence of `tokens[0..n)` whose cells were just written: its running state is the one saved with them.
    virtual bool adopt(const int32_t* tokens, int n, const uint8_t* running, uint64_t bytes, std::string& err) { (void) tokens; (void) n; (void) running; (void) bytes; err = "this model takes no cells"; return false; }

    /// The next position.
    virtual int position() const = 0;
    /// The most positions the sequence can hold (the KV capacity), 0 when unbounded.
    virtual int capacity() const = 0;
    virtual int vocab() const = 0;
    /// The start lines of the model: what it loaded and where it put it.
    virtual std::string startup() const = 0;
};

}  // namespace basalt::backend
