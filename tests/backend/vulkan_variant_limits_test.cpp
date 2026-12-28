// tests/backend/vulkan_variant_limits_test.cpp - the opt-in kernel variants (KernelChoices: rows 8 a workgroup, the subgroup-shuffle trees, the lane-an-element attention) fit a device only where its
// limits allow, and select_kernels is what makes sure of it. Checked with the limits a test can set:
//   - at the specification's minimum (256 invocations, 16384 bytes of shared memory, no fixed subgroup size): each variant that does not fit is refused BY NAME in select_kernels' report and the
//     plain kernel (or the smaller variant that fits) is the one the plan holds; nothing the plan then holds is above the audit's limits (vulkan_workgroup_limits_test checks every shader of the plan);
//   - at GB10's limits (1024 invocations, 48 KiB, shuffles usable): every variant is taken.
#include "variant_audit.hpp"

using namespace vkt;

namespace {

void check_spec_minimum(VulkanDevice& dev) {
    set_spec_minimum(dev);
    std::string said;
    CHECK(dev.select_kernels(everything_asked(), &said).ok);
    const VulkanDevice::KernelPlan& p = dev.kernel_plan();
    CHECK_MSG(has(said, "expert_rows 8 does not fit"), "rows 8 is not refused by name: %s", said.c_str());
    CHECK_MSG(has(said, "shared-memory tree"), "the shuffle tree is not refused by name: %s", said.c_str());
    CHECK_MSG(has(said, "qsa_attend_splitk_lanes needs workgroups of 512"), "the lanes attention is not refused by name: %s", said.c_str());
    CHECK_MSG(p.expert_rows == 4, "rows 8 fell back to %u rows, not the 4 that fit", p.expert_rows);   // 4 rows a workgroup are 256 invocations: they fit the minimum
    CHECK_MSG(!p.attend_lanes, "the lanes attention is in the plan at the specification's minimum");
    CHECK_MSG(p.dense_tok_i8 != ShaderId::Count && p.dense_tok_fp8 != ShaderId::Count && p.dense_tok_bf16 != ShaderId::Count && p.dense_tok_head != ShaderId::Count,
              "the 16-tokens dense forms (64 invocations, 16 trees of 64 floats) are refused at the specification's minimum: %s", said.c_str());
    for (const std::string& name : plan_over_the_audit(dev)) CHECK_MSG(false, "specification minimum: the plan holds %s, above the audit's limits", name.c_str());
    std::printf("specification minimum: rows 8, the shuffle tree and the lanes attention are refused by name, the plan holds %u-row experts: %s\n", p.expert_rows, said.c_str());
}

void check_gb10(VulkanDevice& dev) {
    set_gb10(dev);
    std::string said;
    CHECK(dev.select_kernels(everything_asked(), &said).ok);
    const VulkanDevice::KernelPlan& p = dev.kernel_plan();
    CHECK_MSG(p.expert_rows == 8 && p.bf16_rows == 4 && p.attend_lanes, "GB10's limits: rows %u, dense rows %u, lanes %d: not all taken (%s)", p.expert_rows, p.bf16_rows, (int) p.attend_lanes, said.c_str());
    CHECK_MSG(has(said, "by subgroup shuffles") && dev.selected_variant_shaders().size() == 9, "GB10's limits: the shuffle trees are not taken (%s)", said.c_str());
    std::printf("GB10 limits: every variant taken: %s\n", said.c_str());
}

/// The audit's list names every module of the plan, those of the matrix forms and of the one-token experts too.
void check_the_list_is_the_plan(VulkanDevice& dev) {
    KernelChoices c;
    c.dense_matrix = c.expert_one_token = true;
    c.expert_kernel = ExpertKernel::Auto;
    std::string said;
    CHECK_MSG(dev.select_kernels(c, &said).ok, "%s", said.c_str());
    const VulkanDevice::KernelPlan& p = dev.kernel_plan();
    const std::vector<ShaderId> list = dev.selected_variant_shaders();
    const auto listed = [&](ShaderId id) { return id == ShaderId::Count || std::find(list.begin(), list.end(), id) != list.end(); };
    CHECK_MSG(listed(p.gate_up) && listed(p.down) && listed(p.gate_up_one) && listed(p.down_one), "an expert module of the plan is not listed: %s", said.c_str());
    CHECK_MSG(listed(p.dense_matrix_i8) && listed(p.dense_matrix_fp8) && listed(p.dense_matrix_bf16), "a matrix module of the plan is not listed: %s", said.c_str());
    std::printf("the audit's list: %zu modules (%s)\n", list.size(), said.c_str());
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    check_spec_minimum(dev);
    check_gb10(dev);
    set_device_limits(dev);   // the device's own again
    check_the_list_is_the_plan(dev);
    CHECK(dev.select_kernels(KernelChoices{}).ok);
    return finish("vulkan_variant_limits_test");
}
