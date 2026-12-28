// src/model/draft_pace.cpp - see include/basalt/model/draft_pace.hpp.
#include "basalt/model/draft_pace.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <utility>

namespace basalt::model {

namespace {

double steady_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr double kKeepWith = 0.98, kKeepPlain = 0.9;   // what a round leaves of the ones before: plain rounds are alike, one token each
constexpr int kTry = 8, kPlain = 4;                    // the rounds of a trial, with drafts and without
constexpr int kStretch = 32;                           // the rounds between two judgements while drafting pays
constexpr int kRestFirst = 16, kRestMost = 256;
constexpr long kPlainOld = 512;                        // plain rounds are measured again after this many rounds
constexpr double kSure = 1.5;                          // unless drafting is this much faster
constexpr double kClear = 1.3;                         // a trial this much faster than plain rounds is no luck

}  // namespace

DraftPace::DraftPace() : now_(steady_ms) {}

void DraftPace::set(bool timed, Clock now) {
    Clock clock = now ? std::move(now) : std::move(now_);
    *this = DraftPace{};
    timed_ = timed;
    now_ = std::move(clock);
}

void DraftPace::placed(int64_t pos, double ms) {
    const int64_t tokens = pos - pos_;
    const bool goes_on = open_ && tokens > 0 && tokens <= rows_;
    // a round where one kind changes to the other is neither
    if (goes_on && verified_ && drafted_) with_.add((double) tokens, ms_ + ms, kKeepWith), trial_.add((double) tokens, ms_ + ms, 1.0);
    else if (goes_on && !had_ && !drafted_ && rows_ == 1) plain_.add(1.0, ms_ + ms, kKeepPlain);
    had_ = goes_on && drafted_;
    open_ = false;
}

void DraftPace::window(const int32_t* tokens, int rows, int64_t pos, double ms) {
    // a longer window than the drafter's own drafts explain is the server's prompt lookup: it says nothing about the drafter
    const bool own = rows == 1 || (rows - 1 <= (int) next_.size() && std::equal(tokens + 1, tokens + rows, next_.begin()));
    verified_ = had_ && own;
    drafted_ = false;
    pos_ = pos;
    rows_ = rows;
    ms_ = ms;
    open_ = true;
    next_.clear();
}

void DraftPace::judge() {
    // the text may have changed while the drafter rested: a trial that is clearly faster stands alone, and the rounds before the rest are forgotten
    if (drafting_ && rest_ > 0 && trial_.rounds >= kTry / 2 && trial_.value() > kClear * plain_.value()) with_ = trial_;
    trial_ = Rate{};
    const double with = with_.value(), plain = plain_.value();
    const auto stretch = [this](bool drafts, int rounds) { drafting_ = drafts, left_ = rounds; };
    if (with_.rounds < kTry / 2) return stretch(true, kTry);
    if (plain_.rounds < kPlain / 2 || (asked_ - plain_at_ > kPlainOld && with < kSure * plain)) {
        plain_at_ = asked_;
        return stretch(false, kPlain);
    }
    if (with >= plain) {
        rest_ = 0;
        return stretch(true, kStretch);
    }
    if (!drafting_ && rest_ > 0) return stretch(true, kTry);   // a rest is over
    rest_ = rest_ == 0 ? kRestFirst : std::min(2 * rest_, kRestMost);
    plain_at_ = asked_;
    stretch(false, rest_);
}

bool DraftPace::draft() {
    if (!timed_) return true;
    ++asked_;
    if (left_ == 0) judge();
    --left_;
    return drafting_;
}

}  // namespace basalt::model
