// include/basalt/backend/op_drafter.hpp - a drafter of a model's own: it reads what the model's passes leave of each token (its hidden states) and proposes the tokens after them.
//
// The model makes it and hands it out (OpModel::drafter()). The session (model/op_session.hpp, through model/draft_source.hpp) tells it which tokens the sequence keeps and asks it for
// drafts; the server's policy picks how many of them a window checks. A draft is only ever checked, so a drafter changes how fast a text comes and never the text.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::backend {

class OpDrafter {
public:
    virtual ~OpDrafter() = default;
    /// Its kind, for the log ("DFlash 2").
    virtual std::string kind() const { return ""; }
    /// The most drafts one call makes.
    virtual int block() const = 0;
    /// The consecutive positions it must have read before its drafts are worth asking for. A text it has read from position 0 is always enough.
    virtual int min_context() const = 0;
    /// Forgets the text: the next commit may start at any position.
    virtual bool reset(std::string& err) = 0;
    /// The first `rows` rows of the model's last pass are the tokens at pos, pos + 1, ...: they belong to the text. Called for every kept row once, in order and without a gap, before the
    /// model's next pass. The model may have been taken back to an earlier position since the pass, which leaves what the pass left of its rows as it was.
    virtual bool commit(int64_t pos, int rows, std::string& err) = 0;
    /// Starts up to `n` (1 to block()) drafts of the tokens after `anchor`, the token at `pos`. It has read the positions before `pos`; the model reads `anchor` in its next pass.
    virtual bool begin(int32_t anchor, int64_t pos, int n, std::string& err) = 0;
    /// The drafts begin() started, in order, and the chance of each to be right, 0 to 1. `n` is the room (block()) and then their number.
    virtual bool end(int32_t* ids, float* chance, int& n, std::string& err) = 0;
};

}  // namespace basalt::backend
