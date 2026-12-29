// tests/backend/vulkan_expert_kernel_test.cpp - KernelChoices::expert_kernel in the plan (vk_kernel_plan.cpp, vk_matrix.cpp): which NVFP4 expert kernel a request selects, and what a refusal says.
//   * asked for by name and not possible: refused with the reason, and the plan before it stays;   * Auto: the plain kernel then, with the reason in the report;
//   * every feature the matrix shader needs is looked at (one missing at a time), and so are the workgroup, the shared memory, the buffers and the experts' format and shape.
// The support is pretended when each device is opened (VulkanBackend::set_matrix_support_for_test), so the test says the same on every device; nothing is dispatched under it. What the kernel computes is vulkan_moe_experts_test.
#include "vulkan_test.hpp"

#include <functional>

using namespace vkt;

namespace {

VkCooperativeMatrixPropertiesKHR shape(uint32_t m, uint32_t n, uint32_t k, VkComponentTypeKHR ab = VK_COMPONENT_TYPE_FLOAT16_KHR, VkComponentTypeKHR cr = VK_COMPONENT_TYPE_FLOAT32_KHR) {
    VkCooperativeMatrixPropertiesKHR p{};
    p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    p.MSize = m; p.NSize = n; p.KSize = k;
    p.AType = p.BType = ab;
    p.CType = p.ResultType = cr;
    p.scope = VK_SCOPE_SUBGROUP_KHR;
    return p;
}

/// A device like the GB10: 32 lanes, fp16 shapes, and shapes the kernel must not take.
MatrixSupport full_support() {
    MatrixSupport s;
    s.extension = s.feature = s.float16 = s.memory_model = s.maintenance4 = true;
    s.subgroup_min = s.subgroup_max = 32;
    s.shapes = {shape(16, 16, 32, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR), shape(1, 8, 8), shape(16, 8, 16, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR),
                shape(16, 16, 16), shape(16, 8, 8), shape(16, 8, 16)};
    return s;
}

KernelChoices asked(ExpertKernel k) {
    KernelChoices c;
    c.expert_kernel = k;
    return c;
}

std::string shape_text(const MatrixShape& s) {
    return std::to_string(s.m) + "x" + std::to_string(s.n) + "x" + std::to_string(s.k) + "/" + std::to_string(s.lanes) + "/" + std::to_string(s.subgroup);
}

/// A device opened with the given support (the real one where there is none): its own Env, so no plan is carried over from another case.
std::unique_ptr<Env> open_with(const MatrixSupport& s) {
    auto e = std::make_unique<Env>();
    e->backend->set_matrix_support_for_test(s);
    open_or_skip(*e);
    return e;
}

/// The request is refused under Fp16 with `words` in the reason and the plan of before still selected; under Auto the plain kernel runs and the report has the words. `limits` sets what the
/// device allows (limit_*) before the request.
void check_impossible(const MatrixSupport& support, const char* name, const char* words, const std::function<void(KernelChoices&)>& change = [](KernelChoices&) {},
                      const std::function<void(VulkanDevice&)>& limits = [](VulkanDevice&) {}) {
    const std::unique_ptr<Env> env = open_with(support);
    VulkanDevice& dev = *env->dev;
    limits(dev);
    KernelChoices before;
    before.route_rank = true;
    CHECK(dev.select_kernels(before).ok);
    const std::string plan = dev.describe_plan();
    KernelChoices c = asked(ExpertKernel::Fp16);
    change(c);
    const Outcome o = dev.select_kernels(c);
    CHECK_MSG(!o.ok && has(o.why, words) && has(o.why, "fp16"), "%s: fp16 by name: %s (want a refusal with \"%s\")", name, o.ok ? "taken" : o.why.c_str(), words);
    CHECK_MSG(dev.describe_plan() == plan && !dev.coded_experts(), "%s: a refused request changed the plan to %s", name, dev.describe_plan().c_str());
    c.expert_kernel = ExpertKernel::Auto;
    std::string said;
    CHECK(dev.select_kernels(c, &said).ok);
    CHECK_MSG(!dev.coded_experts() && dev.kernel_plan().gate_up == ShaderId::Count, "%s: auto did not take the plain kernel", name);
    CHECK_MSG(has(said, words) && has(said, "the plain expert kernel runs") && has(said, "exact=yes"), "%s: auto does not say why the plain kernel runs: %s", name, said.c_str());
    std::printf("%-28s %s\n", name, o.why.c_str());
}

void check_selected() {
    const std::unique_ptr<Env> env = open_with(full_support());
    VulkanDevice& dev = *env->dev;
    for (const ExpertKernel k : {ExpertKernel::Fp16, ExpertKernel::Auto}) {
        std::string said;
        const Outcome o = dev.select_kernels(asked(k), &said);
        CHECK_MSG(o.ok && dev.coded_experts(), "a device with everything: %s", o.why.c_str());
        const VulkanDevice::KernelPlan& p = dev.kernel_plan();
        CHECK_MSG(p.gate_up == ShaderId::MoeExpertsMmaGateUp && p.down == ShaderId::MoeExpertsMmaDown && p.expert_rows == 1, "the plan is %s", dev.describe_plan().c_str());
        CHECK_MSG(shape_text(p.matrix) == "16x16x16/128/32", "the shape is %s", shape_text(p.matrix).c_str());
        CHECK_MSG(has(said, "NVFP4 experts fp16 matrices 16x16x16") && has(said, "exact=no") && has(said, "grouping_invariant=yes") && has(said, "vulkan_moe_experts_test"), "the report: %s", said.c_str());
        CHECK_MSG(has(dev.describe_plan(), "gate_up=moe_experts_mma_gate_up down=moe_experts_mma_down") && has(dev.describe_plan(), " fusion=0 matrix=16x16x16"), "%s", dev.describe_plan().c_str());
    }
    KernelChoices rows = asked(ExpertKernel::Auto);   // auto with a form of the plain kernel asked for besides: the matrix kernel, and the report says that the other is not used
    rows.expert_rows = 4;
    std::string said;
    CHECK(dev.select_kernels(rows, &said).ok && dev.coded_experts() && dev.kernel_plan().expert_rows == 1);
    CHECK_MSG(has(said, "expert_rows is not used"), "%s", said.c_str());
    CHECK(dev.select_kernels(KernelChoices{}, &said).ok && !dev.coded_experts());
    CHECK_MSG(has(said, "exact=yes") && !has(dev.describe_plan(), " matrix="), "%s", said.c_str());
}

/// Which of a list's shapes is taken: only fp16 products with an f32 result, of 8 or 16, in one subgroup, a whole number of elements a lane.
void check_shapes() {
    MatrixSupport s = full_support();
    s.subgroup_min = s.subgroup_max = 8;
    s.shapes = {shape(8, 8, 8)};
    {
        const std::unique_ptr<Env> env = open_with(s);
        CHECK(env->dev->select_kernels(asked(ExpertKernel::Fp16)).ok);
        CHECK_MSG(shape_text(env->dev->kernel_plan().matrix) == "8x8x8/32/8", "8 lanes: %s", shape_text(env->dev->kernel_plan().matrix).c_str());
    }
    s = full_support();
    s.shapes = {shape(16, 8, 16)};
    {
        const std::unique_ptr<Env> env = open_with(s);
        CHECK(env->dev->select_kernels(asked(ExpertKernel::Fp16)).ok && env->dev->kernel_plan().matrix.n == 8 && env->dev->coded_group_max() == 64);
    }
    const auto none = [&](const char* name, const VkCooperativeMatrixPropertiesKHR& only) {
        s.shapes = {only};
        check_impossible(s, name, "no fp16 matrix shape");
    };
    none("a shape of 32", shape(32, 8, 16));
    none("an fp16 result", shape(16, 8, 16, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR));
    VkCooperativeMatrixPropertiesKHR p = shape(16, 8, 16);
    p.scope = VK_SCOPE_WORKGROUP_KHR;
    none("workgroup scope", p);
    p = shape(16, 8, 16);
    p.saturatingAccumulation = VK_TRUE;
    none("a saturating shape", p);
    s.subgroup_min = s.subgroup_max = 128;
    none("64 elements for 128 lanes", shape(8, 8, 16));
}

void check_missing() {
    const auto without = [&](const char* name, const char* words, const std::function<void(MatrixSupport&)>& change) {
        MatrixSupport s = full_support();
        change(s);
        check_impossible(s, name, words);
    };
    without("no extension", "VK_KHR_cooperative_matrix", [](MatrixSupport& s) { s.extension = false; });
    without("no cooperativeMatrix", "no cooperative matrices in compute shaders", [](MatrixSupport& s) { s.feature = false; });
    without("no shaderFloat16", "shaderFloat16", [](MatrixSupport& s) { s.float16 = false; });
    without("no vulkanMemoryModel", "vulkanMemoryModel", [](MatrixSupport& s) { s.memory_model = false; });
    without("no maintenance4", "maintenance4", [](MatrixSupport& s) { s.maintenance4 = false; });
    without("subgroups of 16 to 32", "vary in width (16 to 32)", [](MatrixSupport& s) { s.subgroup_min = 16; });
    without("no shapes", "no fp16 matrix shape", [](MatrixSupport& s) { s.shapes.clear(); });
}

void check_limits() {
    const MatrixSupport s = full_support();
    const auto same_request = [](KernelChoices&) {};
    check_impossible(s, "64 invocations", "workgroups of 128 invocations", same_request, [](VulkanDevice& d) { d.limit_workgroup_invocations(64); });
    check_impossible(s, "16 KiB of shared memory", "18432 bytes of workgroup shared memory, this device allows 16384", same_request, [](VulkanDevice& d) { d.limit_shared_memory(16384); });
    check_impossible(s, "6 storage buffers", "binds 7 storage buffers, this device allows 6", same_request, [](VulkanDevice& d) { d.limit_storage_buffers(6); });
}

void check_requests() {
    const MatrixSupport s = full_support();
    const auto of = [](ExpertFormat f, int n_embd, int n_ff) {
        return [=](KernelChoices& c) { c.expert_format = f; c.expert_n_embd = n_embd; c.expert_n_ff = n_ff; };
    };
    check_impossible(s, "MXFP8 experts", "not NVFP4", of(ExpertFormat::Mxfp8, 2048, 512));
    check_impossible(s, "STQ experts", "not NVFP4", of(ExpertFormat::Stq, 2048, 512));
    check_impossible(s, "n_embd 1088", "multiples of 512", of(ExpertFormat::Nvfp4, 1088, 512));
    check_impossible(s, "n_ff 4096", "up to 2048", of(ExpertFormat::Nvfp4, 2048, 4096));
    const std::unique_ptr<Env> env = open_with(s);
    VulkanDevice& dev = *env->dev;
    KernelChoices c = asked(ExpertKernel::Fp16);
    of(ExpertFormat::Nvfp4, 2048, 512)(c);
    CHECK(dev.select_kernels(c).ok && dev.coded_experts());
    c.expert_rows = 8;
    Outcome o = dev.select_kernels(c);
    CHECK_MSG(!o.ok && has(o.why, "expert_rows") && has(o.why, "fp16"), "fp16 with expert_rows: %s", o.why.c_str());
    o = dev.select_kernels(asked(ExpertKernel::Tile));
    CHECK_MSG(!o.ok && has(o.why, "tile") && has(o.why, "not built"), "tile: %s", o.why.c_str());
    CHECK(dev.coded_experts());   // both refusals left the plan before them
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const MatrixSupport& real = dev.matrix_support();
    std::printf("this device: %s: extension %d, feature %d, float16 %d, memory model %d, maintenance4 %d, subgroups %u to %u, %zu shapes\n", dev.desc().name.c_str(), real.extension, real.feature, real.float16,
                real.memory_model, real.maintenance4, real.subgroup_min, real.subgroup_max, real.shapes.size());
    check_selected();
    check_shapes();
    check_missing();
    check_limits();
    check_requests();
    CHECK(dev.select_kernels(KernelChoices{}).ok);
    {   // the op of a device whose plan is plain refuses by name
        const Outcome o = dev.ops().moe_experts == nullptr ? Outcome{false, "expert_kernel: no op"} : dev.ops().moe_experts(dev, dev.queue(), MoeExpertsArgs{});
        CHECK_MSG(!o.ok && has(o.why, "expert_kernel"), "moe_experts under the plain plan: %s", o.why.c_str());
    }
    return finish("vulkan_expert_kernel_test");
}
