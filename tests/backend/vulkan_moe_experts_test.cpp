// tests/backend/vulkan_moe_experts_test.cpp - the coded NVFP4 experts (moe_code, moe_experts: KernelChoices::expert_kernel) against moe_experts_checks.hpp: a pair's bits are the same in any grouping, the
// codes are the rounding's, every scale and weight code decodes, the error against double is not larger than the plain kernels', a bad index gives NaN and touches nothing else.
// A device without a usable fp16 cooperative-matrix shape is a skip with the reason (exit 77), unless BASALT_TEST_EXPECT_COOPMAT is set (lavapipe reports one with LP_NATIVE_VECTOR_WIDTH=256).
#include "vulkan_test.hpp"

#include "moe_experts_checks.hpp"
#include "moe_experts_device.hpp"

using namespace vkt;

namespace {

namespace mx = moe_experts_check;

/// The rig the coded experts run on: the device, the buffers of a layer and the two paths over it (moe_experts_device.hpp).
using BackendRunner = moe_experts_device::Rig;

/// What the op refuses, by name and before any dispatch: the shader checks indices, not sizes.
void check_refusals(VulkanDevice& dev) {
    const mx::Geometry g{512, 512};
    const mx::Pool pool(g, 2, 7);
    BackendRunner run(dev);
    std::vector<Span> own;
    const mx::Plan plan = mx::plan_of(std::vector<int>(mx::kTopK, 0));
    mx::Layer l;
    l.n_embd = g.n_embd; l.n_ff = g.n_ff; l.rows = 1; l.pairs = mx::kTopK;
    l.banks = &pool.banks; l.table = pool.table; l.blob_bytes = g.bytes(); l.plan = plan.ints;
    const Span ints = upload_ints(dev, l.plan);
    own.push_back(ints);
    Span ids = ints;
    ids.count = mx::kTopK;
    const size_t P = mx::kTopK, padded = P + (size_t) kMoeCodePadRows;
    const MoeExpertsArgs good{.banks = run.banks_of(l, ints, own), .ids = ids, .x = run.scratch(512, Dtype::F32), .h = run.scratch(P * 512, Dtype::F32), .y = run.scratch(P * 512, Dtype::F32),
                              .codes_x = run.scratch(padded * 512, Dtype::F16), .scales_x = run.scratch(P * 16, Dtype::F32), .codes_h = run.scratch(padded * 512, Dtype::F16),
                              .scales_h = run.scratch(P * 16, Dtype::F32), .rows = 1, .pairs = mx::kTopK, .n_embd = 512, .n_ff = 512};
    own.insert(own.end(), {good.x, good.h, good.y, good.codes_x, good.scales_x, good.codes_h, good.scales_h});
    const auto refused = [&](const char* words, MoeExpertsArgs a) {
        const uint64_t before = dev.dispatch_commands();
        const Outcome o = dev.ops().moe_experts(dev, dev.queue(), a);
        CHECK_MSG(!o.ok && has(o.why, words) && dev.dispatch_commands() == before, "want a refusal with \"%s\" and no dispatch, got: %s (%llu dispatches)", words, o.ok ? "ok" : o.why.c_str(),
                  (unsigned long long) (dev.dispatch_commands() - before));
    };
    CHECK(dev.ops().moe_experts(dev, dev.queue(), good).ok);
    MoeExpertsArgs a = good;
    a.n_embd = 1088; refused("multiples of 512", a);
    a = good; a.banks.blob_bytes += 4; refused("blob_bytes", a);
    a = good; a.banks.n_groups = 0; refused("grouped", a);
    a = good; a.banks.addresses = true; refused("by bank", a);
    a = good; a.codes_x.count = P * 512; refused("codes", a);   // no room for the padding
    a = good; a.codes_h.offset = 512; refused("start of their buffers", a);
    a = good; a.scales_h.count -= 1; refused("scales", a);
    a = good; a.y.count -= 1; refused("y holds", a);
    a = good; a.x.count -= 1; refused("x holds", a);
    (void) dev.sync();
    for (Span& s : own) dev.free(s.buf);
}

/// KernelChoices::expert_ordered: pipelines of its own, never the ones of the free order, and the same bits; groups of 1 to 16 pairs.
void check_ordered(VulkanDevice& dev, BackendRunner& run) {
    KernelChoices c;   // the kernels the device has now: the fp16 experts, without the ordered pipelines
    c.expert_kernel = ExpertKernel::Fp16;
    const mx::Pool pool(mx::Geometry{1024, 512}, 24, 41);
    const mx::Rows rows(1024, 24, 99);
    mx::Plan p;
    const mx::Layer l = rows.window(pool, 0, mx::Rows::kRows, false, p);
    mx::Result free, ordered;
    std::string why;
    CHECK_MSG(run.run(mx::Form::Coded, l, free, why), "the free order: %s", why.c_str());
    c.expert_ordered = true;
    CHECK(dev.select_kernels(c).ok);
    CHECK_MSG(has(dev.describe_plan(), " ordered"), "%s", dev.describe_plan().c_str());
    const uint64_t before = dev.pipelines_created();
    CHECK_MSG(run.run(mx::Form::Coded, l, ordered, why), "expert_ordered: %s", why.c_str());
    CHECK_MSG(dev.pipelines_created() == before + 2, "expert_ordered made %llu pipelines, not its own two", (unsigned long long) (dev.pipelines_created() - before));
    CHECK_MSG(!free.y.empty() && free.h.size() == ordered.h.size() && free.y.size() == ordered.y.size() && mx::same_bits(free.h.data(), ordered.h.data(), free.h.size()) &&
                  mx::same_bits(free.y.data(), ordered.y.data(), free.y.size()), "expert_ordered changed the bits");
    c.expert_ordered = false;
    CHECK(dev.select_kernels(c).ok && !has(dev.describe_plan(), " ordered"));
}

/// Which modules ran: the coded op runs the coding pass twice and each matrix shader once a bank, and none of the grouped shaders.
void check_what_ran(VulkanDevice& dev, uint64_t code, uint64_t up, uint64_t down) {
    CHECK_MSG(up > 0 && up == down && code > 0, "ran: moe_code %llu, gate and up %llu, down %llu", (unsigned long long) code, (unsigned long long) up, (unsigned long long) down);
    const std::string ran = dev.kernels_ran();
    CHECK_MSG(has(ran, "ran: moe_experts_mma_gate_up ") && has(ran, "ran: moe_experts_mma_down ") && has(ran, "ran: moe_code "), "%s", ran.c_str());
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    CHECK(moe_experts_device::check_sync_failure(dev) == 0);   // the rig's own failure: the plain path needs no fp16 shape
    const int rc = moe_experts_device::open_fp16_experts(dev);
    if (rc != 0) return rc;
    if (g_fail != 0) return finish("vulkan_moe_experts_test");
    BackendRunner run(dev);
    CHECK(mx::check_all(run) == 0);
    check_ordered(dev, run);
    check_refusals(dev);
    check_what_ran(dev, dev.shader_dispatches(ShaderId::MoeCode), dev.shader_dispatches(ShaderId::MoeExpertsMmaGateUp), dev.shader_dispatches(ShaderId::MoeExpertsMmaDown));
    return finish("vulkan_moe_experts_test");
}
