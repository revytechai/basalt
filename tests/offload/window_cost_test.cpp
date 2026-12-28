// tests/offload/window_cost_test.cpp - the protocol of `model_run --window-cost` (window_cost.hpp) on a fake clock: a window of n rows costs a + b n milliseconds (a = 35, b = 12), the warm-up windows are not
// timed, the sequence is prepared once a size, the median is the middle of the sorted times (not the mean), and a failure names the size.
#include "window_cost.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c)                                                                      \
    do {                                                                              \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// the fake clock, and the windows and the preparations it counts
struct Rig {
    double clock = 0;
    int prepared = 0, windows = 0;
    std::vector<int> prepared_for;
    int calls_for_8 = 0;
    double now() const { return clock; }
    bool prepare(int n, std::string&) { ++prepared; prepared_for.push_back(n); return true; }
    bool window(int n, std::string&) {
        ++windows;
        if (n == 8) ++calls_for_8;
        clock += (35.0 + 12.0 * n) / 1e3;
        return true;
    }
};

static void check_sizes(const windowcost::Result& r) {
    for (const windowcost::Size& s : r.sizes) {
        const double want = 35.0 + 12.0 * s.n;
        CHECK(s.median_ms > want - 1e-6 && s.median_ms < want + 1e-6 && s.min_ms > want - 1e-6 && s.max_ms < want + 1e-6);
        CHECK(s.per_row_ms() > want / s.n - 1e-6 && s.per_row_ms() < want / s.n + 1e-6);
    }
}

static void check_protocol(Rig& rig) {
    const auto now = [&] { return rig.now(); };
    const auto prepare = [&](int n, std::string& why) { return rig.prepare(n, why); };
    const auto window = [&](int n, std::string& why) { return rig.window(n, why); };
    const windowcost::Result r = windowcost::run({1, 4, 8}, 5, prepare, window, now);
    CHECK(r.ok && r.sizes.size() == 3);
    CHECK(rig.prepared == 3 && rig.prepared_for == std::vector<int>({1, 4, 8}));
    CHECK(rig.windows == 3 * (windowcost::kWarmup + 5) && rig.calls_for_8 == windowcost::kWarmup + 5);   // the warm-up windows run, and are not among the timed ones
    CHECK(r.sizes[0].n == 1 && r.sizes[2].n == 8);
    check_sizes(r);
    CHECK(windowcost::line(r.sizes[2]) == "WINDOW vulkan n=8 median_ms=131.00 min_ms=131.00 max_ms=131.00 per_row_ms=16.38");
}

// the median, not the mean: one slow window among five
static void check_median(Rig& rig) {
    int k = 0;
    double t = 0;
    const auto now2 = [&] { return t; };
    const auto prepare = [&](int n, std::string& why) { return rig.prepare(n, why); };
    const auto window2 = [&](int, std::string&) { const bool slow = k++ == windowcost::kWarmup + 2; t += slow ? 0.5 : 0.01; return true; };   // the third timed window takes 500 ms, the rest 10
    const windowcost::Result q = windowcost::run({4}, 5, prepare, window2, now2);
    CHECK(q.ok && q.sizes[0].median_ms > 9.9 && q.sizes[0].median_ms < 10.1 && q.sizes[0].max_ms > 499.0 && q.sizes[0].min_ms < 10.1);
}

// a failure names the size and the reason
static void check_failure(Rig& rig) {
    const auto now = [&] { return rig.now(); };
    const auto prepare = [&](int n, std::string& why) { return rig.prepare(n, why); };
    const auto window = [&](int n, std::string& why) { return rig.window(n, why); };
    const auto failing = [&](int n, std::string& why) { if (n == 4) { why = "no room"; return false; } return true; };
    const windowcost::Result q = windowcost::run({1, 4, 8}, 3, prepare, failing, now);
    CHECK(!q.ok && q.why.find("4 rows") != std::string::npos && q.why.find("no room") != std::string::npos && q.sizes.size() == 1);
    const auto bad_prepare = [&](int, std::string& why) { why = "no prompt"; return false; };
    const windowcost::Result p = windowcost::run({2}, 3, bad_prepare, window, now);
    CHECK(!p.ok && p.why.find("2 rows") != std::string::npos && p.why.find("no prompt") != std::string::npos);
}

// nothing to measure is refused, and nothing is timed: a count of zero, an empty list of sizes and a window of no rows
static void check_nothing_to_measure(Rig& rig) {
    const auto now = [&] { return rig.now(); };
    const auto prepare = [&](int n, std::string& why) { return rig.prepare(n, why); };
    const auto window = [&](int n, std::string& why) { return rig.window(n, why); };
    const int prepared = rig.prepared, windows = rig.windows;
    const windowcost::Result zero = windowcost::run({8}, 0, prepare, window, now);
    CHECK(!zero.ok && zero.why.find("count of 0") != std::string::npos && zero.sizes.empty());
    const windowcost::Result none = windowcost::run({}, 5, prepare, window, now);
    CHECK(!none.ok && none.why.find("no window size") != std::string::npos && none.sizes.empty());
    const windowcost::Result empty_row = windowcost::run({0}, 5, prepare, window, now);
    CHECK(!empty_row.ok && empty_row.why.find("0 rows") != std::string::npos && empty_row.sizes.empty());
    const windowcost::Result negative = windowcost::run({-4}, 5, prepare, window, now);
    CHECK(!negative.ok && negative.why.find("-4 rows") != std::string::npos && negative.sizes.empty());
    CHECK(rig.prepared == prepared && rig.windows == windows);   // no window was prepared and none was timed
}

int main() {
    Rig rig;
    check_protocol(rig);
    check_median(rig);
    check_failure(rig);
    check_nothing_to_measure(rig);
    std::printf(g_fail == 0 ? "window_cost_test: ok\n" : "window_cost_test: FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
