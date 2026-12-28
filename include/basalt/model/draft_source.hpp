// include/basalt/model/draft_source.hpp - a session's side of a model's drafter (backend/op_drafter.hpp): which tokens the drafter has read, when it may draft, and what becomes of its
// failures.
//
// The drafter follows the text at every pass of the model, not only when it drafts: the server's policy stops asking for drafts for a while when they do not pay. The rows of a pass are
// given to it once the next position is known, so it never reads a draft that was not confirmed. Where the text jumps (a request at an earlier position, a conversation from the cache) it
// starts over and drafts nothing until it has read enough again.
//
// A drafter that fails costs its drafts and nothing else: one line in the log, and no drafts until the next request.
#pragma once

#include "basalt/backend/op_drafter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model {

class DraftSource {
public:
    /// `drafter` may be null: every call then does nothing and no draft is made.
    DraftSource(backend::OpDrafter* drafter, int vocab, std::string label) : drafter_(drafter), vocab_(vocab), label_(std::move(label)) {}

    /// The most drafts a window can get from it; 0 without a drafter.
    int block() const { return drafter_ != nullptr ? drafter_->block() : 0; }
    /// A request begins: a drafter that failed may try again.
    void next_request();
    /// The model's pass read `rows` tokens at pos, pos + 1, ...
    void passed(int64_t pos, int rows);
    /// The text goes on at `pos`: the rows of the last pass before it are kept, the others are not. Before the model runs again, and before it is replayed. Another text begins at 0, a
    /// conversation from the cache too, whose cells are put in place there (OpSession::restore_cells).
    void settle(int64_t pos);
    /// Starts up to `n` drafts after `anchor`, the token at `pos`. False: there are none this time.
    bool begin(int32_t anchor, int64_t pos, int n);
    /// The drafts begin() started, at most `most`: their number. They stop at the first token that is none of the vocabulary; a chance is brought into 0 to 1.
    int end(int32_t* ids, float* chance, int most);

private:
    void failed(const char* doing, const std::string& why);
    bool enough() const;

    backend::OpDrafter* drafter_;
    int vocab_;
    std::string label_;
    int64_t from_ = 0, end_ = 0;   // the drafter has read the text's positions from_ .. end_ - 1; end_ -1: it must start over
    int64_t pass_pos_ = 0;         // the last pass, while its rows are not settled
    int pass_rows_ = 0;
    bool off_ = false, started_ = false;
    std::vector<int32_t> ids_;
    std::vector<float> chance_;
};

}  // namespace basalt::model
