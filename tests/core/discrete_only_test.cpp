// tests/core/discrete_only_test.cpp - the decisions of tests/core/discrete_only.hpp, host only, no GPU:
// discrete_only skips a discrete-card test on a device whose cudaDevAttrIntegrated is nonzero, with one line naming the
// attribute, its value and why, and runs it on a discrete card (0); integrated_budget leaves a discrete card's
// allocation unchanged and bounds an integrated GPU's to a share of total memory with a host margin left free.
#include "discrete_only.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {
int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++g_fail;
    std::printf("discrete_only %-80s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
}
constexpr uint64_t kGiB = 1ull << 30;
}  // namespace

int main() {
    using namespace basalt::test;
    const char* why = "it fills the device's free memory";
    const auto discrete = discrete_only("expert_tier_grow_test", 0, why);
    expect(discrete.run, "a discrete card (cudaDevAttrIntegrated 0) runs the test");
    expect(discrete.reason.empty(), "and gives no reason");

    const auto integrated = discrete_only("expert_tier_grow_test", 1, why);
    expect(!integrated.run, "an integrated GPU (cudaDevAttrIntegrated 1) skips it");
    expect(integrated.reason.find("cudaDevAttrIntegrated = 1") != std::string::npos, "the reason names the attribute and its value");
    expect(integrated.reason.rfind("expert_tier_grow_test: ", 0) == 0, "the reason starts with the test's name");
    expect(integrated.reason.find(why) != std::string::npos, "the reason says why the test cannot run there");
    expect(integrated.reason.find('\n') == std::string::npos, "the reason is one line");

    const auto other = discrete_only("x", 2, why);   // any nonzero value is integrated; the value is reported as read
    expect(!other.run && other.reason.find("cudaDevAttrIntegrated = 2") != std::string::npos, "a nonzero value other than 1 skips, value as read");

    // the budget, at the sizes an integrated GPU reports (121 GiB total, 116 GiB free when idle)
    const uint64_t total = 121 * kGiB, idle = 116 * kGiB, quarter = idle / 4;
    expect(integrated_budget(quarter, idle, total, 0) == quarter, "a discrete card keeps a quarter of free memory (unchanged)");
    expect(integrated_budget(idle, idle, total, 0) == idle, "a discrete card keeps even all of free memory (unchanged)");
    expect(integrated_budget(quarter, idle, total, 1) == total / kIntegratedShareDivisor, "an integrated GPU is held to total / 16");
    expect(integrated_budget(quarter, idle, total, 1) < quarter, "which is below the quarter of free memory asked for");
    expect(integrated_budget(1 * kGiB, idle, total, 1) == 1 * kGiB, "a request below the share is kept as asked");
    const uint64_t tight = kIntegratedHostMarginBytes + 4 * kGiB;   // the share would cut into the host margin
    expect(integrated_budget(quarter, tight, total, 1) == 0, "an integrated GPU with less than the margin left after the share gets 0");
    expect(integrated_budget(1 * kGiB, kIntegratedHostMarginBytes + 1 * kGiB, total, 1) == 1 * kGiB, "exactly the margin left is allowed");
    expect(integrated_budget(1 * kGiB, 0, total, 1) == 0, "no free memory gives 0");

    std::printf("discrete_only: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
