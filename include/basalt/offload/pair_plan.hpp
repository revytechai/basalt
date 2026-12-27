// include/basalt/offload/pair_plan.hpp - how a layer's routed pairs are ordered and cut into jobs for the experts: the one definition the host path (MoeHandoff) uses and the device-side
// plan (the moe_plan op) must reproduce bit for bit. Nothing here touches a device.
//
// The pairs are the (row, expert) choices of a layer in pair order (pair = row * k + j). They are sorted STABLY by expert (pairs of one expert keep their pair order), and a JOB is a run of
// consecutive sorted pairs of one expert, at most `group_max` of them: an expert with more rows than that starts a new job every `group_max` pairs from the run's start. A job's rows are
// done together (the weights decoded once), and each pair's result keeps the reduction order it has alone, so the order and the cut never change a sum.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::offload {

struct PairJob {
    int first = 0, count = 0;   ///< the first sorted pair of the job and how many it has
};

struct PairPlan {
    std::vector<int> order;          ///< order[s]: the pair (index into the input) that sits at sorted place s
    std::vector<int32_t> sorted;     ///< the expert at each sorted place
    std::vector<PairJob> jobs;
};

/// The plan of C pairs whose expert, in pair order, is `expert[c]`. `neighbours_share` (a test hook): experts 2 j and 2 j + 1 count as one run, so a job may take the next expert's pairs.
inline PairPlan plan_pairs(const int32_t* expert, int C, int group_max, bool neighbours_share = false) {
    PairPlan p;
    p.order.resize((size_t) C);
    for (int c = 0; c < C; ++c) p.order[(size_t) c] = c;
    std::stable_sort(p.order.begin(), p.order.end(), [&](int a, int b) { return expert[a] < expert[b]; });
    p.sorted.resize((size_t) C);
    for (int s = 0; s < C; ++s) p.sorted[(size_t) s] = expert[p.order[(size_t) s]];
    const auto key = [&](int s) { return neighbours_share ? p.sorted[(size_t) s] / 2 : p.sorted[(size_t) s]; };
    for (int s = 0; s < C;) {
        int t = s;
        while (t < C && key(t) == key(s) && t - s < group_max) ++t;
        p.jobs.push_back({s, t - s});
        s = t;
    }
    return p;
}

}  // namespace basalt::offload
