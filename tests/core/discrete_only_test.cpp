// tests/core/discrete_only_test.cpp - discrete_only (tests/core/discrete_only.hpp): a device whose
// cudaDevAttrIntegrated is nonzero skips a discrete-card test with a one-line reason naming the attribute and its value;
// a discrete card (0) runs it with no reason. Host only, no GPU.
#include "discrete_only.hpp"

#include <cstdio>
#include <string>

namespace {
int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++g_fail;
    std::printf("discrete_only %-66s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
}
}  // namespace

int main() {
    using basalt::test::discrete_only;
    const auto discrete = discrete_only("expert_tier_grow_test", 0);
    expect(discrete.run, "a discrete card (cudaDevAttrIntegrated 0) runs the test");
    expect(discrete.reason.empty(), "and gives no reason");

    const auto integrated = discrete_only("expert_tier_grow_test", 1);
    expect(!integrated.run, "an integrated GPU (cudaDevAttrIntegrated 1) skips it");
    expect(integrated.reason.find("cudaDevAttrIntegrated = 1") != std::string::npos, "the reason names the attribute and its value");
    expect(integrated.reason.rfind("expert_tier_grow_test: ", 0) == 0, "the reason starts with the test's name");
    expect(integrated.reason.find('\n') == std::string::npos, "the reason is one line");

    const auto other = discrete_only("x", 2);   // any nonzero value is integrated; the value is reported as read
    expect(!other.run && other.reason.find("cudaDevAttrIntegrated = 2") != std::string::npos, "a nonzero value other than 1 skips, value as read");

    std::printf("discrete_only: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
