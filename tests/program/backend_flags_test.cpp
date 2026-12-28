// tests/program/backend_flags_test.cpp - what a start on a backend other than CUDA does with the flags it is given (src/program/cli/backend_flags.hpp, from
// data/vulkan-flags.toml): refused by name where the flag would change the result, a notice where it is harmless, nothing where it is honoured, and never a flag
// the table does not know. The table's completeness against data/flags.toml is checked by tools/flags/gen.py --check and tools/test_vulkan_flags.py.
#include "backend_flags.hpp"

#include <cstdio>
#include <string>

using namespace basalt::program::cli;

static int g_fail = 0;
#define CHECK(c)                                                                      \
    do {                                                                              \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static bool has(const std::vector<std::string>& lines, const std::string& flag, const std::string& word = "") {
    for (const std::string& l : lines)
        if (l.rfind(flag + ":", 0) == 0 || l.rfind(flag + " ", 0) == 0) return word.empty() || l.find(word) != std::string::npos;
    return false;
}

// the flags that change the output are refused, never ignored
static void the_refused_flags() {
    for (const char* f : {"--rope-scaling", "--rope-scale", "--rope-freq-base", "--rope-freq-scale", "--yarn-orig-ctx", "--yarn-ext-factor", "--yarn-attn-factor", "--yarn-beta-fast",
                          "--yarn-beta-slow", "--route-tail-skip", "--route-prior", "--adapter", "--worker-allow-network",
                          "--relaxed-drafting", "--vision", "--image", "--gpu-mode", "--dump-residual", "--diag-logits"}) {
        const BackendFlag* b = find_backend_flag(f);
        CHECK(b != nullptr && b->cls == FlagClass::Refused && std::string(b->text).size() > 10);
    }
}

// the flags the backend takes and ignores
static void the_harmless_flags() {
    for (const char* f : {"--draft-vocab", "--conversation-cache-prefault-mib", "--kv-pool", "--resident-experts", "--ple-io", "--trace-ring"}) {
        const BackendFlag* b = find_backend_flag(f);
        CHECK(b != nullptr && b->cls == FlagClass::Harmless && std::string(b->text).size() > 10);
    }
}

// the flags the backend runs with
static void the_honoured_flags() {
    for (const char* f : {"--model", "--max-new", "--max-context", "--seed", "--expert-cache", "--backend", "--device", "--kv", "--gpu", "--grammar", "--prompt-cache", "--conversation-cache-mib", "--spec", "--suffix-draft", "--drafter", "--prefill", "--max-running"}) {
        const BackendFlag* b = find_backend_flag(f);
        CHECK(b != nullptr && b->cls == FlagClass::Honoured);
    }
    CHECK(find_backend_flag("--nonesuch") == nullptr);
    CHECK(backend_flags().size() > 100);
}

// every flag once: no two rows for one flag
static void every_flag_once() {
    for (size_t i = 0; i < backend_flags().size(); ++i)
        for (size_t j = i + 1; j < backend_flags().size(); ++j) CHECK(std::string(backend_flags()[i].flag) != backend_flags()[j].flag);
}

// a start's flags, judged
static void the_flags_of_a_start() {
    const StartFlagVerdict v = check_start_flags({"--model", "--max-new", "--draft-vocab", "--rope-scaling", "--draft-vocab", "--route-prior", "--adapter", "--kv-pool"}, "", "", "vulkan", "");
    CHECK(v.refusals.size() == 3 && has(v.refusals, "--rope-scaling", "vulkan") && has(v.refusals, "--route-prior") && has(v.refusals, "--adapter"));
    CHECK(v.notices.size() == 2 && has(v.notices, "--draft-vocab", "ignored on the vulkan backend") && has(v.notices, "--kv-pool"));   // --draft-vocab twice: one notice
    CHECK(!has(v.refusals, "--model") && !has(v.notices, "--model") && !has(v.notices, "--max-new"));                              // honoured: silent
    CHECK(v.refusals[0].find("auto") == std::string::npos);
}

// under auto the refusal says auto chose the backend, and why: a fallback never changes the result silently
static void the_refusal_under_auto() {
    const StartFlagVerdict v = check_start_flags({"--rope-scaling"}, "", "", "vulkan", "not usable: no device");
    CHECK(v.refusals.size() == 1 && v.refusals[0].find("--backend auto chose it because CUDA is not usable: no device") != std::string::npos);
}

// values: --kv fp16 only, --gpu one device
static void the_values_of_the_flags() {
    CHECK(check_start_flags({"--kv"}, "fp16", "", "vulkan", "").refusals.empty());
    CHECK(check_start_flags({"--kv"}, "", "", "vulkan", "").refusals.empty());
    CHECK(check_start_flags({"--kv"}, "int8", "", "vulkan", "").refusals.empty());
    for (const char* bad : {"nvfp4", "k8v4", "k8v5", "fp8"}) {
        const StartFlagVerdict k = check_start_flags({"--kv"}, bad, "", "vulkan", "");
        CHECK(k.refusals.size() == 1 && k.refusals[0].find(std::string("--kv ") + bad) == 0);
    }
    CHECK(check_start_flags({"--gpu"}, "", "0", "vulkan", "").refusals.empty());
    CHECK(check_start_flags({"--gpu"}, "", "0,1", "vulkan", "").refusals.size() == 1);
    CHECK(check_start_flags({"--gpu"}, "", "1", "vulkan", "").refusals.size() == 1);   // never the first device in its place
    CHECK(check_start_flags({"--gpu"}, "", "ALL", "vulkan", "").refusals.size() == 1);
}

// a flag the table does not know is refused, not ignored
static void an_unknown_flag() {
    const StartFlagVerdict v = check_start_flags({"--brand-new"}, "", "", "vulkan", "");
    CHECK(v.refusals.size() == 1 && has(v.refusals, "--brand-new", "no class"));
}

int main() {
    the_refused_flags();
    the_harmless_flags();
    the_honoured_flags();
    every_flag_once();
    the_flags_of_a_start();
    the_refusal_under_auto();
    the_values_of_the_flags();
    an_unknown_flag();
    std::printf(g_fail == 0 ? "backend_flags_test: ok\n" : "backend_flags_test: FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
