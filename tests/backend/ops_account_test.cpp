// tests/backend/ops_account_test.cpp - the counting helper of tests/backend/ops_account.hpp, which tests/backend/cuda_probe_test.cpp
// (a CUDA device) uses to say how many ops the CUDA adapter fills and lacks: the totals come from the table's vocabulary, never from a
// number written in a test.
#include "ops_account.hpp"

#include <algorithm>
#include <cstdio>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static Outcome noop(Device&, Queue&, Span, float) { return {}; }
static Outcome noop2(Device&, Queue&, Span, Span) { return {}; }
static Outcome noop1(Device&, Queue&, Span) { return {}; }

static bool has(const std::vector<std::string>& v, const char* name) { return std::find(v.begin(), v.end(), name) != v.end(); }

// the scratch of the largest row an int can name: no sum of ints on the way
static_assert(sizeof(size_t) == 8);
static bool largest_row() { return row_topk_scratch_floats(1, 2147483647, 1) == 524288u * 2; }

int main() {
    CHECK(largest_row());
    const size_t vocabulary = op_table_names().size();
    CHECK(vocabulary >= 8);
    {   // an empty table fills nothing and lacks every op, in table order
        const OpsAccount a = account_ops(OpTable{});
        CHECK(a.problem.empty());
        CHECK(a.total == (int) vocabulary && a.filled == 0 && a.missing == op_table_names());
    }
    {   // three ops filled: the others are what is missing, whatever the table's size
        OpTable t;
        t.scale = noop;
        t.add = noop2;
        t.silu = noop1;
        const OpsAccount a = account_ops(t);
        CHECK(a.problem.empty());
        CHECK(a.total == (int) vocabulary && a.filled == 3 && a.missing.size() == vocabulary - 3);
        CHECK(!has(a.missing, "scale") && !has(a.missing, "add") && !has(a.missing, "silu"));
        CHECK(has(a.missing, "mul") && has(a.missing, "softmax_rows") && has(a.missing, "gdn_step_norm"));
        CHECK(a.filled + (int) a.missing.size() == a.total);
        // the order is the vocabulary's
        std::vector<std::string> in_order;
        for (const std::string& n : op_table_names())
            if (has(a.missing, n.c_str())) in_order.push_back(n);
        CHECK(in_order == a.missing);
    }
    {   // the account says what the library's own summary says
        OpTable t;
        t.mul = noop2;
        const OpsAccount a = account_ops(t);
        const OpsSummary s = summarize_ops(t);
        CHECK(a.total == s.total && a.filled == s.implemented && a.missing == s.missing);
    }
    return g_fail == 0 ? 0 : 1;
}
