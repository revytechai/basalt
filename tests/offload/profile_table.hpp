// tests/offload/profile_table.hpp - the table `model_run --profile` prints: what one decode step of the Vulkan adapter does, op by op. The device gives a list of samples (an op's name and the
// GPU nanoseconds between the timestamps written around it) and counters (queue submits, fence and semaphore waits, host readbacks, the host's time inside each); this turns them, over
// N profiled steps, into per-step rows (op | count | GPU ms | % of the step), the GPU's busy time against the step's wall time, and the host's part. It knows no device, so it is tested on a
// list written by hand.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace profiletab {

struct Sample {
    std::string label;      ///< the op: its shader's name, or "copy"
    uint64_t gpu_ns = 0;    ///< the GPU time between the timestamps around it
};

/// What the device counted over the profiled steps (all of them together).
struct Counters {
    uint64_t submits = 0, dispatches = 0, copies = 0, fence_waits = 0, sem_waits = 0, readbacks = 0;
    double host_dispatch_ms = 0;   ///< the host's time inside dispatch() (recording, binding, submitting)
    double host_submit_ms = 0;     ///< of which inside vkQueueSubmit
    double host_wait_ms = 0;       ///< waiting for the GPU (fences and semaphores)
    double host_readback_ms = 0;   ///< inside download() (a readback waits for the queue first)
    double gpu_gap_ms = 0;         ///< the GPU idle between one sample's end and the next one's start: it had nothing queued
};

struct Row {
    std::string op;
    double count = 0;      ///< a step's
    double gpu_ms = 0;     ///< a step's
    double pct = 0;        ///< of the step's wall time
};

struct Table {
    std::vector<Row> rows;                 ///< by GPU time, the largest first
    double step_ms = 0, gpu_busy_ms = 0;   ///< a step's wall time and the sum of its samples
    double busy_pct = 0, gap_ms = 0;       ///< busy over wall, and the GPU's idle gaps a step
    std::string text;
};

/// The table of `steps` profiled steps whose samples and counters are given together and whose wall times were `step_wall_ms` each on average.
inline Table make_table(const std::vector<Sample>& samples, const Counters& c, double step_wall_ms, int steps) {
    Table t;
    if (steps < 1) return t;
    const double n = (double) steps;
    std::map<std::string, std::pair<uint64_t, uint64_t>> by_op;   // op -> samples, GPU ns
    for (const Sample& s : samples) {
        auto& e = by_op[s.label];
        ++e.first;
        e.second += s.gpu_ns;
        t.gpu_busy_ms += (double) s.gpu_ns / 1e6;
    }
    t.gpu_busy_ms /= n;
    t.step_ms = step_wall_ms;
    t.busy_pct = step_wall_ms > 0 ? 100.0 * t.gpu_busy_ms / step_wall_ms : 0.0;
    t.gap_ms = c.gpu_gap_ms / n;
    for (const auto& [op, e] : by_op) {
        Row r;
        r.op = op;
        r.count = (double) e.first / n;
        r.gpu_ms = (double) e.second / 1e6 / n;
        r.pct = step_wall_ms > 0 ? 100.0 * r.gpu_ms / step_wall_ms : 0.0;
        t.rows.push_back(r);
    }
    std::stable_sort(t.rows.begin(), t.rows.end(), [](const Row& a, const Row& b) { return a.gpu_ms != b.gpu_ms ? a.gpu_ms > b.gpu_ms : a.count > b.count; });
    char line[256];
    t.text += "op                                       count   GPU ms  % of step\n";
    for (const Row& r : t.rows) {
        std::snprintf(line, sizeof line, "%-40s %6.1f %8.3f %9.1f\n", r.op.c_str(), r.count, r.gpu_ms, r.pct);
        t.text += line;
    }
    std::snprintf(line, sizeof line, "GPU busy %.1f ms of step %.1f ms (%.1f%%); the GPU sat idle between its commands %.1f ms a step\n", t.gpu_busy_ms, t.step_ms, t.busy_pct, t.gap_ms);
    t.text += line;
    std::snprintf(line, sizeof line, "a step: submits %.0f a step (%.0f dispatches, %.0f copies), fence waits %.0f, semaphore waits %.0f, readbacks %.0f\n", (double) c.submits / n, (double) c.dispatches / n,
                  (double) c.copies / n, (double) c.fence_waits / n, (double) c.sem_waits / n, (double) c.readbacks / n);
    t.text += line;
    std::snprintf(line, sizeof line, "host a step: in dispatch() %.1f ms, in vkQueueSubmit %.1f ms (every submit, copies too), waiting for the GPU %.1f ms, in readbacks %.1f ms (the readbacks' wait included)\n",
                  c.host_dispatch_ms / n, c.host_submit_ms / n, c.host_wait_ms / n, c.host_readback_ms / n);
    t.text += line;
    return t;
}

}  // namespace profiletab
