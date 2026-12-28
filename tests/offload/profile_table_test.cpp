// tests/offload/profile_table_test.cpp - the table of `model_run --profile` (tests/offload/profile_table.hpp) on samples written by hand: grouping by op, the per-step averages over
// several steps, the order, the percentages of the step, the GPU's busy time against the step's wall time, and the host's lines. No device.
#include "profile_table.hpp"

#include <cmath>
#include <cstdio>

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
static bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::fmax(1.0, std::fabs(b)); }

// two steps of the same profile: the rows, the totals and the text
static void test_two_steps() {
    using namespace profiletab;
    // two steps; per step: 3 matvecs of 2 ms, 2 copies of 0.5 ms, 1 combine of 1.5 ms (so over the two steps 6, 4 and 2 samples)
    std::vector<Sample> s;
    for (int step = 0; step < 2; ++step) {
        for (int i = 0; i < 3; ++i) s.push_back({"matvec_i8_rows", 2000000});
        for (int i = 0; i < 2; ++i) s.push_back({"copy", 500000});
        s.push_back({"moe_combine", 1500000});
    }
    Counters c;
    c.submits = 2 * 6;
    c.dispatches = 2 * 4;
    c.copies = 2 * 2;
    c.fence_waits = 2;
    c.sem_waits = 4;
    c.readbacks = 2;
    c.host_dispatch_ms = 12.0;
    c.host_submit_ms = 8.0;
    c.host_wait_ms = 6.0;
    c.host_readback_ms = 4.0;
    c.gpu_gap_ms = 10.0;
    const Table t = make_table(s, c, 40.0, 2);   // each step took 40 ms on the wall
    CHECK(t.rows.size() == 3);
    if (t.rows.size() == 3) {
        CHECK(t.rows[0].op == "matvec_i8_rows" && near(t.rows[0].count, 3.0) && near(t.rows[0].gpu_ms, 6.0) && near(t.rows[0].pct, 15.0));   // 6 ms of 40
        CHECK(t.rows[1].op == "moe_combine" && near(t.rows[1].count, 1.0) && near(t.rows[1].gpu_ms, 1.5) && near(t.rows[1].pct, 3.75));
        CHECK(t.rows[2].op == "copy" && near(t.rows[2].count, 2.0) && near(t.rows[2].gpu_ms, 1.0) && near(t.rows[2].pct, 2.5));
    }
    CHECK(near(t.step_ms, 40.0));
    CHECK(near(t.gpu_busy_ms, 8.5));                 // 6 + 1.5 + 1
    CHECK(near(t.busy_pct, 21.25));                  // 8.5 of 40
    CHECK(near(t.gap_ms, 5.0));                      // 10 ms over two steps
    CHECK(t.text.find("matvec_i8_rows") != std::string::npos && t.text.find("GPU busy 8.5 ms of step 40.0 ms") != std::string::npos);
    CHECK(t.text.find("submits 6 a step") != std::string::npos);          // 12 over 2
    CHECK(t.text.find("fence waits 1") != std::string::npos && t.text.find("semaphore waits 2") != std::string::npos && t.text.find("readbacks 1") != std::string::npos);
    CHECK(t.text.find("in dispatch() 6.0 ms, in vkQueueSubmit 4.0 ms (every submit, copies too), waiting for the GPU 3.0 ms, in readbacks 2.0 ms") != std::string::npos);   // 12 over 2
}

// an empty profile and a zero-step request give an empty table, not a division by zero; and one step of one sample
static void test_empty_and_single() {
    using namespace profiletab;
    const Table e = make_table({}, Counters{}, 0.0, 0);
    CHECK(e.rows.empty() && near(e.gpu_busy_ms, 0) && near(e.busy_pct, 0));
    // one step, one sample, the whole step
    const Table one = make_table({{"op", 5000000}}, Counters{}, 5.0, 1);
    CHECK(one.rows.size() == 1 && near(one.rows[0].pct, 100.0) && near(one.busy_pct, 100.0));
}

int main() {
    test_two_steps();
    test_empty_and_single();
    if (g_fail == 0) std::printf("profile_table_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
