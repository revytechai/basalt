// tests/backend/vulkan_auto_kernels_test.cpp - the device chooses its kernel forms itself (#2968): Device::default_kernels, from a table of proven forms and the device's own reports, and the diagnostic
// switch that turns forms off by the names of KernelChoices' fields. Three parts: the names (kernel_choices_off, no device), the device's own table (today no form is proven, so none is on, and the
// text says why for each), and a table of a test's own that proves some forms: the device turns on exactly those, and select_kernels names them in its line.
#include "vulkan_test.hpp"

#include <string>

using namespace vkt;

namespace {

bool has(const std::string& text, const char* word) { return text.find(word) != std::string::npos; }

void names_part() {
    KernelChoices c;
    c.expert_rows = 8;
    c.shuffle_tree = c.attend_lanes = c.fusion = c.ple_late = true;
    c.flush_layers = 2;
    CHECK(kernel_choices_off(c, "").ok);   // nothing named: nothing changes
    CHECK(c.expert_rows == 8 && c.shuffle_tree && c.flush_layers == 2);
    CHECK(kernel_choices_off(c, "expert_rows,flush_layers").ok);
    CHECK_MSG(c.expert_rows == 0 && c.flush_layers == 0 && c.shuffle_tree && c.attend_lanes && c.fusion && c.ple_late, "two names turn exactly those two off");
    CHECK(kernel_choices_off(c, "all").ok);
    CHECK_MSG(!c.shuffle_tree && !c.attend_lanes && !c.fusion && !c.ple_late && !c.hazard_barriers && !c.dense_tokens, "\"all\" turns every form off");
    KernelChoices d;
    d.route_rank = true;
    const Outcome bad = kernel_choices_off(d, "route_rank,shufle_tree");
    CHECK_MSG(!bad.ok && has(bad.why, "'shufle_tree'") && has(bad.why, "expert_rows") && has(bad.why, "ple_late") && has(bad.why, "all"), "an unknown name is an error that lists the valid names: %s", bad.why.c_str());
    std::printf("names: ok (%s)\n", bad.why.c_str());
}

void device_part(VulkanDevice& dev) {
    std::string why;
    dev.set_proven_forms_for_test(nullptr, 0);   // the device's own table
    const KernelChoices own = dev.default_kernels(&why);
    CHECK_MSG(own.shuffle_tree && own.dense_rows && own.attend_lanes && own.hazard_barriers && own.argmax_split && own.route_rank && own.act_lanes && own.fusion && own.dense_tokens,
              "a form with a bits proof on a GB10 is off by default: %s", why.c_str());
    CHECK_MSG(own.expert_rows == 0 && own.flush_layers == 0 && !own.ple_late && !own.dense_matrix && own.expert_kernel == ExpertKernel::Plain, "a form without a bits proof is on by default: %s", why.c_str());
    for (const char* form : {"expert_rows", "shuffle_tree", "dense_rows", "attend_lanes", "hazard_barriers", "argmax_split", "route_rank", "act_lanes", "flush_layers", "ple_late", "dense_tokens", "fusion"})
        CHECK_MSG(has(why, form), "the text of the defaults does not name %s: %s", form, why.c_str());
    CHECK_MSG(has(why, "GB10 only") && has(why, "not measured on this device"), "the text does not say the speed is measured on a GB10 only: %s", why.c_str());
    std::printf("device table: %s\n", why.c_str());
}

void injected_part(VulkanDevice& dev) {
    static const VulkanDevice::ProvenForm table[] = {{"expert_rows", 4, "test"}, {"shuffle_tree", 1, "test"}, {"attend_lanes", 1, "test"}, {"hazard_barriers", 1, "test"}, {"flush_layers", 2, "test"},
                                                     {"ple_late", 1, "test"},    {"fusion", 0, "not measured"},  {"no_such_form", 1, "a fault of the table"}};
    dev.set_proven_forms_for_test(table, sizeof table / sizeof table[0]);
    std::string why;
    KernelChoices c = dev.default_kernels(&why);
    CHECK_MSG(c.expert_rows == 4 && c.shuffle_tree && c.attend_lanes && c.hazard_barriers && c.flush_layers == 2 && c.ple_late && !c.fusion && !c.dense_tokens && !c.dense_rows, "the proven forms are on and no other: %s", why.c_str());
    CHECK_MSG(has(why, "by default on: expert_rows 4") && has(why, "off (fusion): not measured") && has(why, "no_such_form is not a kernel choice"), "the text of the defaults: %s", why.c_str());
    std::string report;
    CHECK(dev.select_kernels(c, &report).ok);
    CHECK_MSG(has(report, "4 rows a workgroup") && has(report, "submitted every 2 layers") && has(report, "read while the layers run") && has(report, "model_vulkan_test (flush_layers") &&
                  has(report, "model_vulkan_test (ple_late"),
              "the kernels line does not name what runs and the proofs of flush_layers and ple_late: %s", report.c_str());
    CHECK(kernel_choices_off(c, "expert_rows,flush_layers").ok);
    CHECK(dev.select_kernels(c, &report).ok);
    CHECK_MSG(has(report, "NVFP4 experts plain") && has(report, "decode step in one submit"), "after --kernels-off expert_rows,flush_layers the line says plain experts and one submit: %s", report.c_str());
    dev.set_proven_forms_for_test(nullptr, 0);
    CHECK(dev.select_kernels(KernelChoices{}).ok);
    std::printf("injected table: ok\n");
}

}  // namespace

int main() {
    names_part();
    Env e;
    open_or_skip(e);
    device_part(*e.dev);
    injected_part(*e.dev);
    return finish("vulkan_auto_kernels_test");
}
