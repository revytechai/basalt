// tests/offload/op_start_flags_test.cpp - what a start reads of the flags the command line gave (models/qwen4a3b/op_options.hpp):
//   * the placement's settings the user set: --max-context and --expert-cache, the first by its flag, the second by a number above 0 (auto, which is
//     -1, and 0 leave the count to the sizing, as for the CUDA start);
//   * the drafter the user named: it is checked in every case (a window of one row does not excuse it), and without a name nothing changes.
#include "basalt/model/op_registry.hpp"
#include "basalt/models/qwen4a3b/dflash2_weights.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"

#include <cstdio>
#include <memory>
#include <string>

using namespace basalt;
namespace q4 = basalt::models::qwen4a3b;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define CHECK_MSG(c, ...)                                                    \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); \
            std::fprintf(stderr, __VA_ARGS__);                               \
            std::fprintf(stderr, "\n");                                      \
            ++g_fail;                                                        \
        }                                                                    \
    } while (0)

namespace {

// the pack's drafter: none, a DFlash 2 that runs here, or one of another kind
q4::PackDrafter no_drafter() {
    q4::PackDrafter d;
    return d;
}
q4::PackDrafter dflash2() {
    q4::PackDrafter d;
    d.kind = "DFlash 2";
    d.weights = std::make_shared<q4::Dflash2Weights>();
    return d;
}
q4::PackDrafter dmtp() {
    q4::PackDrafter d;
    d.kind = "DMTP";
    d.refused = "of the drafters only DFlash 2 runs here";
    return d;
}

}  // namespace

namespace {

// the host arena's option is gone (it was never used)
template <class O> constexpr bool kHasHostArena = requires(O o) { o.host_arena_bytes; };
static_assert(!kHasHostArena<q4::VulkanOptions>, "the host arena's option is gone with its uses");

}  // namespace

int main() {
    // the settings the user set: --max-context by its flag, --expert-cache by its number
    model::OpModelRequest req;
    req.given_flags = {"--max-context"};
    CHECK(q4::user_set_of(req).max_context && !q4::user_set_of(req).expert_cache);
    req.given_flags = {"--expert-cache"};
    for (const int automatic : {-1, 0}) {   // --expert-cache auto, and 0
        req.expert_cache = automatic;
        CHECK_MSG(!q4::user_set_of(req).expert_cache, "--expert-cache %d is auto, not a number to keep", automatic);
    }
    req.expert_cache = 128;
    CHECK(q4::user_set_of(req).expert_cache && !q4::user_set_of(req).max_context);
    req.given_flags = {"--max-context", "--expert-cache"};
    CHECK(q4::user_set_of(req).max_context && q4::user_set_of(req).expert_cache);
    req = {};
    CHECK(!q4::user_set_of(req).max_context && !q4::user_set_of(req).expert_cache);

    // a drafter the user named that the pack does not have: refused with the reason, whatever the window
    for (const int rows : {1, 2, 4, 16}) {
        q4::VulkanOptions opt;
        q4::Drafting out;
        std::string err;
        CHECK_MSG(!q4::plan_drafting(no_drafter(), "dflash2", rows, opt, out, err), "%d rows: the drafter was taken", rows);
        CHECK_MSG(err.find("the pack has no drafter") != std::string::npos, "%d rows: %s", rows, err.c_str());
    }
    // a drafter by a name this backend does not run: refused by name
    {
        q4::VulkanOptions opt;
        q4::Drafting out;
        std::string err;
        CHECK(!q4::plan_drafting(dmtp(), "dmtp", 4, opt, out, err));
        CHECK_MSG(err.find("--drafter dmtp") != std::string::npos && err.find("DFlash 2") != std::string::npos, "%s", err.c_str());
    }
    // a drafter the user named that the pack has: it runs, and a window of one row says that nothing drafts
    {
        q4::VulkanOptions opt;
        q4::Drafting out;
        std::string err;
        CHECK_MSG(q4::plan_drafting(dflash2(), "dflash2", 1, opt, out, err), "%s", err.c_str());
        CHECK_MSG(out.line.find("nothing drafts without --spec 2 or more") != std::string::npos, "one row a window: %s", out.line.c_str());
        CHECK_MSG(q4::plan_drafting(dflash2(), "dflash2", 4, opt, out, err), "%s", err.c_str());
        CHECK_MSG(out.line.find("DFlash 2") != std::string::npos, "four rows a window: %s", out.line.c_str());
    }
    // without a name nothing changes: a pack without a drafter is a note, not a refusal
    {
        q4::VulkanOptions opt;
        q4::Drafting out;
        std::string err;
        CHECK_MSG(q4::plan_drafting(no_drafter(), "", 1, opt, out, err), "%s", err.c_str());
        CHECK_MSG(out.line.empty(), "one row a window without a name: %s", out.line.c_str());
        CHECK_MSG(q4::plan_drafting(no_drafter(), "", 4, opt, out, err), "%s", err.c_str());
        CHECK_MSG(out.line.find("the pack has no drafter") != std::string::npos, "four rows a window without a name: %s", out.line.c_str());
    }
    std::printf(g_fail == 0 ? "op_start_flags_test: ok\n" : "op_start_flags_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
