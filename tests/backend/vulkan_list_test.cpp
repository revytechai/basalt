// tests/backend/vulkan_list_test.cpp - the --list-backends text over a real Vulkan device (lavapipe): its line names the
// device, says unified memory, and counts the ops this pass fills.
#include "vulkan_test.hpp"

#include "ops_account.hpp"

#include "basalt/backend/builder.hpp"
#include "basalt/backend/list.hpp"
#include "basalt/backend/registry.hpp"

using namespace vkt;

int main() {
    Env e;
    open_or_skip(e);
    if (e.dev->desc().name.find("llvmpipe") == std::string::npos) {   // this test holds the lavapipe line
        std::printf("SKIP: device 0 is %s, not lavapipe\n", e.dev->desc().name.c_str());
        return kSkipExit;
    }
    register_builtin_backends();
    const ProbeReport report = probe_registered("vulkan", 0, ProbeLevel::Full);
    const std::vector<ProbeReport> reports = {report};
    const BackendChoice choice = choose_backend({}, reports, default_policy());
    HostFacts host;
    host.physical_cores = 1;
    host.isa = "test";
    const std::string text = list_backends_text(reports, choice, default_policy(), host);
    std::printf("%s", text.c_str());
    const std::string line = text.substr(0, text.find('\n'));
    CHECK(has(line, "vulkan: available"));
    CHECK(has(line, "llvmpipe"));
    CHECK(has(line, "unified memory"));
    CHECK(has(line, "host-visible device memory:"));   // lavapipe: the device-local heap is host-visible, so the caps say how much
    CHECK(has(line, "subgroup "));
    const OpsAccount have = account_ops(e.dev->ops());   // what the device fills, counted from the table
    CHECK(have.problem.empty());
    CHECK(has(line, ("ops: " + ops_text(have)).c_str()));
    // a build whose glslc made no integer-dot shader says so in the caps, with the reason; one that made it does not
    CHECK(has(line, "int-dot unavailable (glslc lacks GL_EXT_integer_dot_product") == !int_dot_shader_built());
    // lavapipe is a CPU implementation of the API: auto refuses it, with the reason, unless the device is named
    CHECK_MSG(has(text, "auto would refuse: no backend can run on software devices") && !has(text, "auto would pick"), "the text:\n%s", text.c_str());
    // the device named, on the backend under test: "auto" would take the first backend that has a device 0, which in a build with CUDA is CUDA
    const BackendChoice named = BackendBuilder().want("vulkan").device_selector("0").choose(backends(), probe_registered);
    CHECK_MSG(named.name == "vulkan", "device 0 named: %s", named.error.c_str());
    const std::string named_text = list_backends_text(reports, named, default_policy(), host);
    CHECK_MSG(has(named_text, "auto would pick: vulkan"), "the text:\n%s", named_text.c_str());
    CHECK(list_backends_exit_code(reports) == 0);
    // a model named: what the Vulkan backend can run, from the probe's own report
    CHECK(report.formats.size() >= 3);
    Workload toy;
    toy.model = "toy";
    toy.ops = {"matmul", "rope", "attention", "matvec_q8_0", "sample"};
    toy.formats = {"f16", "q8_0"};
    const std::vector<std::string> runs = workload_lines(reports, toy);
    CHECK(runs.size() == 1 && runs[0] == "vulkan: runs toy");
    Workload gdn = toy;
    gdn.model = "qwen4";
    gdn.ops.push_back("gated_delta_net");
    gdn.formats.push_back("bf16");
    const std::vector<std::string> cannot = workload_lines(reports, gdn);
    std::printf("%s\n%s\n", runs[0].c_str(), cannot.empty() ? "" : cannot[0].c_str());
    CHECK(cannot.size() == 1 && cannot[0] == "vulkan: cannot run qwen4: missing ops: gated_delta_net; missing formats: bf16");
    // what the refusal of a real model says a real pack still needs, from the backend itself
    const std::string needs = e.backend->real_pack_needs();
    std::printf("real pack needs: %s\n", needs.c_str());
    for (const char* word : {"an adapter that drives", "the ops they use", "Qwen4-35B-A3B, the one model with a start"}) CHECK_MSG(has(needs, word), "the list lacks '%s'", word);
    CHECK_MSG(!has(needs, "recording") && !has(needs, "embedding table") && !has(needs, "wide path"), "what exists is no longer listed as missing: %s", needs.c_str());
    const std::string refusal = no_model_text("vulkan", report.ops, needs);
    std::printf("%s\n", refusal.c_str());
    CHECK(has(refusal, ("ops implemented: " + ops_count(have)).c_str()) && has(refusal, "a real pack still needs: an adapter"));
    return finish("vulkan_list_test");
}
