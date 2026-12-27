// tests/offload/speed_bench_test.cpp - the timed protocol of `model_run --speed` (tests/offload/speed_bench.hpp) on a fake step, reset and clock: what each phase counts, the warm-up, the
// median / smallest / largest over the runs, and the check that every run made the same tokens. No device.
#include "speed_bench.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
static bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::fmax(1.0, std::fabs(b)); }

// a fake sequence: a step costs `prefill_cost` seconds while the prompt is fed and `decode_cost(run)` after; the greedy pick is a function of the position (so runs agree unless told not to)
struct Fake {
    double clock = 0;
    int pos = 0, timed_run = 0, resets = 0, steps = 0;   // timed_run: the 1-based number of the timed run in progress (0 in the warm-up)
    int prompt_len = 0, warmup_resets = 0;                 // warmup_resets: resets that belong to the warm-up (1 when there is one)
    double prefill_cost = 0.01;
    bool vary_tokens = false;
    double decode_cost() const { return 0.05 * (double) timed_run; }   // run r: 0.05 r s a decode step
    bool step(int token, int& greedy, std::string&) {
        ++steps;
        clock += pos < prompt_len ? prefill_cost : decode_cost();
        ++pos;
        greedy = (token * 7 + pos) % 1000 + (vary_tokens && timed_run == 2 ? 1 : 0);
        return true;
    }
    bool reset(std::string&) {
        ++resets;
        pos = 0;
        timed_run = resets - warmup_resets;   // negative or zero while the warm-up runs
        return true;
    }
};

int main() {
    // the statistics
    {
        const speed::Stats s = speed::stats_of({3.0, 1.0, 2.0});
        CHECK(near(s.median, 2.0) && near(s.min, 1.0) && near(s.max, 3.0));
        const speed::Stats e = speed::stats_of({4.0, 1.0, 2.0, 3.0});   // even: the mean of the middle two
        CHECK(near(e.median, 2.5) && near(e.min, 1.0) && near(e.max, 4.0));
        const speed::Stats n = speed::stats_of({});
        CHECK(near(n.median, 0) && near(n.min, 0) && near(n.max, 0));
        const speed::Stats one = speed::stats_of({7.0});
        CHECK(near(one.median, 7.0) && near(one.min, 7.0) && near(one.max, 7.0));
    }
    // the protocol: 8 prompt tokens, 5 generated, 3 runs, a 3-step warm-up
    {
        Fake f;
        f.prompt_len = 8;
        f.warmup_resets = 1;
        const std::vector<int> prompt = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};   // longer than prompt_len: only the first 8 are used
        speed::Params p;
        p.prompt_len = 8;
        p.gen = 5;
        p.runs = 3;
        p.warmup = 3;
        const speed::Result r = speed::run(
            prompt, p, [&](int t, int& g, std::string& why) { return f.step(t, g, why); }, [&](std::string& why) { return f.reset(why); }, [&]() { return f.clock; });
        CHECK(r.ok);
        CHECK(r.warmup_steps == 3);
        CHECK(r.runs.size() == 3);
        CHECK(f.resets == 1 + 3);   // one before the warm-up, one starting each timed run
        CHECK(f.steps == 3 + 3 * (8 + 4));   // the warm-up's 3, then 8 prompt steps and 4 decode steps a run
        for (const speed::Run& run : r.runs) CHECK(run.tokens.size() == 5);
        CHECK(r.same_tokens);
        // the prefill is 8 steps of 0.01 s every run: 100 tokens/s; run r's decode is 4 steps of 0.05 r s: 4 / (0.2 r) = 20, 10, 6.67 tokens/s
        for (const speed::Run& run : r.runs) CHECK(near(run.prefill_s, 0.08));
        CHECK(near(r.prefill_tps.median, 100.0) && near(r.prefill_tps.min, 100.0) && near(r.prefill_tps.max, 100.0));
        CHECK(near(r.decode_tps.max, 20.0) && near(r.decode_tps.median, 10.0) && near(r.decode_tps.min, 20.0 / 3.0));
    }
    // a run that makes other tokens is reported
    {
        Fake f;
        f.prompt_len = 4;
        f.vary_tokens = true;
        speed::Params p;
        p.prompt_len = 4;
        p.gen = 3;
        p.runs = 3;
        const speed::Result r = speed::run(
            std::vector<int>{1, 2, 3, 4}, p, [&](int t, int& g, std::string& why) { return f.step(t, g, why); }, [&](std::string& why) { return f.reset(why); }, [&]() { return f.clock; });
        CHECK(r.ok);
        CHECK(!r.same_tokens);   // the second run's picks are shifted
    }
    // refusals: a prompt shorter than asked, a failing step
    {
        Fake f;
        speed::Params p;
        p.prompt_len = 10;
        p.gen = 2;
        p.runs = 1;
        const speed::Result r = speed::run(
            std::vector<int>{1, 2, 3}, p, [&](int t, int& g, std::string& why) { return f.step(t, g, why); }, [&](std::string& why) { return f.reset(why); }, [&]() { return f.clock; });
        CHECK(!r.ok && r.why.find("prompt") != std::string::npos);
        speed::Params q;
        q.prompt_len = 2;
        q.gen = 2;
        q.runs = 1;
        const speed::Result bad = speed::run(
            std::vector<int>{1, 2}, q, [&](int, int&, std::string& why) { why = "device lost"; return false; }, [&](std::string&) { return true; }, [&]() { return 0.0; });
        CHECK(!bad.ok && bad.why.find("device lost") != std::string::npos);
    }
    if (g_fail == 0) std::printf("speed_bench_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
