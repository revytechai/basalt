// tests/offload/window_cost.hpp - the protocol of `model_run --window-cost`: what a window of n rows costs, for each n of a list. For each size the sequence is made ready (the prompt read, `prepare`), two warm-up
// windows run, then `count` timed windows, each one call of `window(n)` (a layer pass over n rows with every row's logits and pick read back); the median, the smallest and the largest wall time of a window and
// the median per row. It knows no device: the preparation, the window and the clock are passed in, so the arithmetic (what is timed, the median, the warm-up that is not) is tested on a fake clock.
#pragma once

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace windowcost {

struct Size {
    int n = 0;
    double median_ms = 0, min_ms = 0, max_ms = 0;
    double per_row_ms() const { return n > 0 ? median_ms / n : 0.0; }
};

struct Result {
    bool ok = false;
    std::string why;
    std::vector<Size> sizes;
};

constexpr int kWarmup = 2;

/// `prepare(n, why)`: reset and read the prompt for windows of n rows; `window(n, why)`: run one window; `now()`: seconds on any clock.
template <class Prepare, class Window, class Now>
Result run(const std::vector<int>& sizes, int count, Prepare prepare, Window window, Now now) {
    Result r;
    // the measurements to make: a list of sizes, a count of windows and rows per window, all of them positive
    if (sizes.empty()) { r.why = "no window size was given: there is nothing to measure"; return r; }
    if (count < 1) { r.why = "a count of " + std::to_string(count) + " windows measures nothing"; return r; }
    for (const int n : sizes) {
        std::string why;
        if (n < 1) { r.why = "a window of " + std::to_string(n) + " rows: a window holds at least one row"; return r; }
        if (!prepare(n, why)) { r.why = "window of " + std::to_string(n) + " rows: " + why; return r; }
        for (int w = 0; w < kWarmup; ++w)
            if (!window(n, why)) { r.why = "warm-up window of " + std::to_string(n) + " rows: " + why; return r; }
        std::vector<double> ms;
        for (int w = 0; w < count; ++w) {
            const double t0 = now();
            const bool ok = window(n, why);
            ms.push_back((now() - t0) * 1e3);
            if (!ok) { r.why = "window of " + std::to_string(n) + " rows: " + why; return r; }
        }
        std::sort(ms.begin(), ms.end());
        Size s;
        s.n = n;
        s.median_ms = ms[ms.size() / 2];
        s.min_ms = ms.front();
        s.max_ms = ms.back();
        r.sizes.push_back(s);
    }
    r.ok = true;
    return r;
}

/// The line to paste: "WINDOW vulkan n=8 median_ms=.. min_ms=.. max_ms=.. per_row_ms=..".
inline std::string line(const Size& s) {
    char b[160];
    std::snprintf(b, sizeof b, "WINDOW vulkan n=%d median_ms=%.2f min_ms=%.2f max_ms=%.2f per_row_ms=%.2f", s.n, s.median_ms, s.min_ms, s.max_ms, s.per_row_ms());
    return b;
}

}  // namespace windowcost
