// include/basalt/model/draft_pace.hpp - whether a round's drafts by a model's own drafter are worth their time: measured, on whole rounds, against rounds without them.
//
// The server chooses how many of the drafts a window checks, from each window size's own measured time. In the default start, one slot, it has the drafter run in every round all the same, and
// where that takes a third of a one-row window (10 ms beside 35, a GB10 on Vulkan) a text whose drafts are mostly wrong comes slower than without a drafter. So the session weighs it: the
// tokens a ms of the rounds that drafted and checked drafts, against those of plain rounds. A round it leaves out is one for which the session has no drafts, which the server knows.
//
// It drafts first, measures a few plain rounds, and goes on drafting while that is the faster way; else the drafter rests for a stretch, longer each time, and tries again. The solo loop's rule
// (spec::DraftPolicy::draft_next) has the same shape, judges by an average of about five rounds and begins it anew after every rest. The tokens of a round differ too much for that where drafting
// nearly pays: a lucky trial passes for speed, and a text came up to 7% slower in the calculation of op_session_pace_test. The sums here reach back over some fifty drafted rounds, the ones
// before a rest among them, and forget those only for a trial that is clearly faster.
//
// A round's time is the session's own: the window with its picks, the drafts after it, and taking back the rows whose drafts were wrong, which happens when the next window is placed. The time
// between the calls is the server's and the client's, and is not counted.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

namespace basalt::model {

class DraftPace {
public:
    using Clock = std::function<double()>;   ///< milliseconds from any start

    DraftPace();
    /// `timed` false: every round drafts, whatever it takes (--reproducible: the same rounds on every run). `now`: another clock, for a test.
    void set(bool timed, Clock now = {});
    double now() const { return now_(); }
    bool timed() const { return timed_; }

    /// The next window begins at `pos`; placing it there took `ms`. This ends the round before, whose window gave the tokens up to `pos`.
    void placed(int64_t pos, double ms);
    /// It read `rows` tokens, the first a kept one and the others drafts, whoever made them.
    void window(const int32_t* tokens, int rows, int64_t pos, double ms);
    /// Whether the drafter runs after this window: asked once a round.
    bool draft();
    /// The drafter ran, or part of it, for `ms`.
    void drafting(double ms) { drafted_ = true, ms_ += ms; }
    /// The drafts the server got.
    void drafts(const int32_t* ids, int n) { next_.assign(ids, ids + n); }
    /// The text jumps: the round under way is no measure.
    void stop() { open_ = false; }

private:
    /// Rounds of one kind: their tokens and their time, older ones fading.
    struct Rate {
        double tokens = 0, ms = 0;
        long rounds = 0;
        void add(double t, double m, double keep) { tokens = keep * tokens + t, ms = keep * ms + m, ++rounds; }
        double value() const { return ms > 0 ? tokens / ms : 0; }
    };
    void judge();   ///< a stretch ended: the next one

    bool timed_ = true;
    Clock now_;
    Rate with_, plain_, trial_;       // trial_: the drafted rounds of this stretch alone
    long asked_ = 0, plain_at_ = 0;   // the rounds asked about; the one a stretch of plain rounds last began at
    bool drafting_ = true;
    int left_ = 0, rest_ = 0;         // the rounds left of this stretch; the length of the last rest
    // the round under way
    bool open_ = false;
    bool verified_ = false;   // its window was the drafter's: its drafts, or none of those it had made
    bool drafted_ = false;    // the drafter ran after the window
    int64_t pos_ = 0;
    int rows_ = 0;
    double ms_ = 0;
    std::vector<int32_t> next_;   // the drafts for the next window
    bool had_ = false;            // the round before this one drafted
};

}  // namespace basalt::model
