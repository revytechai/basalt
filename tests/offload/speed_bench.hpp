// tests/offload/speed_bench.hpp - the timed protocol of `model_run --speed`: a warm-up, then N timed runs of (prefill the prompt, decode G tokens greedily), each from a reset sequence,
// and the median, the smallest and the largest tokens/s of the prefill and of the decode over the runs, as llama-bench does. It knows no device: the step, the reset and the clock are
// passed in, so the arithmetic of the protocol (what is counted in which phase, the median, the check that every run made the same tokens) is tested on a fake clock.
#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace speed {

struct Params {
    int prompt_len = 0;   ///< the prompt's tokens, fed one step each (the Vulkan adapter reads a prompt token by token)
    int gen = 0;          ///< tokens generated: the prefill's last step gives the first, each further one a decode step (gen - 1 of them)
    int runs = 3;         ///< timed runs
    int warmup = 0;       ///< steps of the warm-up (the first `warmup` prompt tokens, then a reset); 0: none
    int chunk = 1;        ///< prompt tokens a prefill call takes (run() with a `prefill` callable): 1 feeds one step each, as the plain run() does
};

struct Stats {
    double median = 0, min = 0, max = 0;
};

struct Run {
    double prefill_s = 0, decode_s = 0;
    std::vector<int> tokens;   ///< the generated tokens, gen of them
};

struct Result {
    bool ok = false;
    std::string why;
    std::vector<Run> runs;
    Stats prefill_tps, decode_tps;   ///< prompt_len / prefill_s and (gen - 1) / decode_s, over the runs
    bool same_tokens = false;        ///< every run generated the tokens the first did
    int warmup_steps = 0;
};

/// The median (the mean of the middle two of an even count), the smallest and the largest of `v`; zeros for none.
inline Stats stats_of(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    s.median = v.size() % 2 == 1 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    return s;
}

/// The state of the protocol: the token taken, the run being made, its phase times, and the reason of a failure.
struct Protocol {
    int greedy = 0;
    Run one;
    double t0 = 0, t1 = 0;
    std::string failure;
};

/// The warm-up: a reset, then the first `warmup` prompt tokens; no timing kept.
template <class Step, class Reset, class Prefill>
bool the_warmup(const std::vector<int>& prompt, const Params& p, Step step, Reset reset, Prefill prefill, Protocol& s) {
    std::string why;
    if (!reset(why)) { s.failure = "reset before the warm-up: " + why; return false; }
    const int n = std::min(p.warmup, p.prompt_len);
    if (p.chunk > 1) {
        for (int at = 0; at < n; at += p.chunk)
            if (!prefill(prompt.data() + at, std::min(p.chunk, n - at), s.greedy, why)) { s.failure = "warm-up chunk at " + std::to_string(at) + ": " + why; return false; }
    } else {
        for (int i = 0; i < n; ++i)
            if (!step(prompt[(size_t) i], s.greedy, why)) { s.failure = "warm-up step " + std::to_string(i) + ": " + why; return false; }
    }
    return true;
}

/// The prompt of a run: the prefill, timed as one phase.
template <class Step, class Prefill>
bool the_prompt(const std::vector<int>& prompt, const Params& p, int run_no, Step step, Prefill prefill, Protocol& s) {
    std::string why;
    if (p.chunk > 1) {
        for (int at = 0; at < p.prompt_len; at += p.chunk)
            if (!prefill(prompt.data() + at, std::min(p.chunk, p.prompt_len - at), s.greedy, why)) { s.failure = "run " + std::to_string(run_no + 1) + ", prompt chunk at " + std::to_string(at) + ": " + why; return false; }
    } else {
        for (int i = 0; i < p.prompt_len; ++i)
            if (!step(prompt[(size_t) i], s.greedy, why)) { s.failure = "run " + std::to_string(run_no + 1) + ", prompt token " + std::to_string(i) + ": " + why; return false; }
    }
    return true;
}

/// The generated tokens of a run: the decode, timed as the other phase.
template <class Step>
bool the_generated(const Params& p, int run_no, Step step, Protocol& s) {
    std::string why;
    s.one.tokens.push_back(s.greedy);
    for (int n = 1; n < p.gen; ++n) {
        if (!step(s.greedy, s.greedy, why)) { s.failure = "run " + std::to_string(run_no + 1) + ", generated token " + std::to_string(n) + ": " + why; return false; }
        s.one.tokens.push_back(s.greedy);
    }
    return true;
}

/// One timed run: a reset of its own, the prompt, then the generated tokens.
template <class Step, class Reset, class Clock, class Prefill>
bool one_run(const std::vector<int>& prompt, const Params& p, int run_no, Step step, Reset reset, Clock now, Prefill prefill, Protocol& s) {
    std::string why;
    if (!reset(why)) { s.failure = "reset before run " + std::to_string(run_no + 1) + ": " + why; return false; }
    s.one = Run{};
    s.t0 = now();
    if (!the_prompt(prompt, p, run_no, step, prefill, s)) return false;
    s.t1 = now();
    if (!the_generated(p, run_no, step, s)) return false;
    const double t2 = now();
    s.one.prefill_s = s.t1 - s.t0;
    s.one.decode_s = t2 - s.t1;
    return true;
}

/// step(token, greedy, why) -> false on a failure; reset(why) -> false on a failure; now() -> seconds on a steady clock.
/// The prompt must hold at least p.prompt_len ids (the first p.prompt_len are used). A warm-up (p.warmup > 0) is a reset, p.warmup prompt steps (no timing kept), and then each timed run
/// begins with its own reset. In a run the prompt's steps are the prefill (timed as one phase); the last of them gives the first generated token, and each of the other gen - 1
/// tokens is one decode step (timed as the other phase).
template <class Step, class Reset, class Clock, class Prefill>
Result run(const std::vector<int>& prompt, const Params& p, Step step, Reset reset, Clock now, Prefill prefill) {
    Result r;
    if (p.prompt_len < 1 || p.gen < 1 || p.runs < 1 || p.warmup < 0) {
        r.why = "the prompt length, the generated count and the runs must each be at least 1, the warm-up not negative";
        return r;
    }
    if ((int) prompt.size() < p.prompt_len) {
        r.why = "the prompt holds " + std::to_string(prompt.size()) + " ids, " + std::to_string(p.prompt_len) + " were asked for";
        return r;
    }
    Protocol s;
    if (p.warmup > 0) {
        if (!the_warmup(prompt, p, step, reset, prefill, s)) { r.why = s.failure; return r; }
        r.warmup_steps = std::min(p.warmup, p.prompt_len);
    }
    std::vector<double> pre, dec;
    for (int run_no = 0; run_no < p.runs; ++run_no) {
        if (!one_run(prompt, p, run_no, step, reset, now, prefill, s)) { r.why = s.failure; return r; }
        pre.push_back(s.one.prefill_s > 0 ? (double) p.prompt_len / s.one.prefill_s : 0.0);
        dec.push_back(p.gen > 1 && s.one.decode_s > 0 ? (double) (p.gen - 1) / s.one.decode_s : 0.0);
        r.runs.push_back(std::move(s.one));
    }
    r.prefill_tps = stats_of(pre);
    r.decode_tps = stats_of(dec);
    r.same_tokens = true;
    for (const Run& one : r.runs) r.same_tokens = r.same_tokens && one.tokens == r.runs[0].tokens;
    r.ok = true;
    return r;
}

/// The same protocol with the prompt fed one step each: no prefill callable.
template <class Step, class Reset, class Clock>
Result run(const std::vector<int>& prompt, const Params& p, Step step, Reset reset, Clock now) {
    Params one = p;
    one.chunk = 1;
    return run(prompt, one, step, reset, now, [](const int*, int, int&, std::string&) { return false; });
}

}  // namespace speed
