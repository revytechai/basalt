// src/model/draft_source.cpp - see include/basalt/model/draft_source.hpp.
#include "basalt/model/draft_source.hpp"

#include "basalt/log.hpp"

#include <algorithm>

namespace basalt::model {

void DraftSource::failed(const char* doing, const std::string& why) {
    const std::string kind = drafter_->kind();
    basalt::log::warn("drafter", "%s: the %s%sdrafter failed while %s (%s): no drafts of its own until the next request", label_.c_str(), kind.c_str(), kind.empty() ? "" : " ", doing, why.c_str());
    off_ = true;
    started_ = false;
    pass_rows_ = 0;
}

void DraftSource::next_request() {
    if (!off_) return;
    off_ = false;
    end_ = -1;   // what it has read since is unknown
}

void DraftSource::passed(int64_t pos, int rows) {
    if (drafter_ == nullptr || off_) return;
    pass_pos_ = pos;
    pass_rows_ = rows;
}

void DraftSource::settle(int64_t pos) {
    if (drafter_ == nullptr || off_) return;
    started_ = false;
    std::string err;
    const int64_t kept = std::min<int64_t>(pos - pass_pos_, pass_rows_);
    if (kept > 0 && pass_pos_ == end_) {
        if (!drafter_->commit(pass_pos_, (int) kept, err)) return failed("reading the text", err);
        end_ += kept;
    }
    pass_rows_ = 0;
    if (pos == end_) return;
    if (!drafter_->reset(err)) return failed("starting over", err);
    from_ = end_ = pos;
}

bool DraftSource::enough() const { return from_ == 0 || end_ - from_ >= drafter_->min_context(); }

bool DraftSource::begin(int32_t anchor, int64_t pos, int n) {
    settle(pos);
    if (drafter_ == nullptr || off_ || n < 1 || block() < 1 || !enough()) return false;
    std::string err;
    if (!drafter_->begin(anchor, pos, std::min(n, block()), err)) {
        failed("starting its drafts", err);
        return false;
    }
    started_ = true;
    return true;
}

int DraftSource::end(int32_t* ids, float* chance, int most) {
    if (!started_) return 0;
    started_ = false;
    int n = block();
    ids_.assign((size_t) n, -1);
    chance_.assign((size_t) n, 0.0f);
    std::string err;
    if (!drafter_->end(ids_.data(), chance_.data(), n, err)) {
        failed("drafting", err);
        return 0;
    }
    n = std::clamp(n, 0, std::min(most, block()));
    for (int i = 0; i < n; ++i) {
        const int32_t id = ids_[(size_t) i];
        if (id < 0 || id >= vocab_) return i;   // the model's pass would fail on it, which ends the engine
        ids[i] = id;
        const float c = chance_[(size_t) i];
        chance[i] = c > 0.0f ? std::min(c, 1.0f) : 0.0f;   // (a NaN is no chance; the server reads one above 1.5 as a draft tree)
    }
    return n;
}

}  // namespace basalt::model
