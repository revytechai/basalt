// tests/backend/vulkan_kernel_plan_test.cpp - the kernel plan (VulkanDevice::select_kernels): every set of options the model and the benches use selects the plan it always selected. The plan is the ONE
// place that decides which shader an op family runs (see vk_kernel_plan.cpp); this test pins it. Each row is a set of options and the plan it must give on lavapipe (the CI
// stand-in, recognised by its name: its subgroups are not 32 lanes wide, so the shuffle tree falls back to the shared-memory one, and its workgroup limits take every variant); on another device the plan is printed and
// only checked for the families that were asked for (a shader that was asked for or the plain one, never another family's).
#include "vulkan_test.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <string>

using namespace vkt;

namespace {

struct Row {
    const char* name;
    KernelChoices c;
    const char* want;   // the plan on lavapipe, as VulkanDevice::describe_plan says it
};

/// The options of one row of the table: only the ones the row turns on are named.
struct Opts {
    int expert_rows = 0;
    bool dense_rows = false, dense_tokens = false, shuffle = false, attend = false, hazard = false, argmax = false, route = false, act = false, fusion = false;
};

KernelChoices make(const Opts& o) {
    KernelChoices c;
    c.expert_rows = o.expert_rows;
    c.dense_rows = o.dense_rows;
    c.dense_tokens = o.dense_tokens;
    c.shuffle_tree = o.shuffle;
    c.attend_lanes = o.attend;
    c.hazard_barriers = o.hazard;
    c.argmax_split = o.argmax;
    c.route_rank = o.route;
    c.act_lanes = o.act;
    c.fusion = o.fusion;
    return c;
}

/// lavapipe by its name (the CI stand-in): its limits and its plan are the golden ones. Another CPU device (another software Vulkan) has its own limits and its own plan.
bool is_lavapipe(const std::string& name) { return name.find("llvmpipe") != std::string::npos || name.find("lavapipe") != std::string::npos; }

/// The families of the plan and the tag each family's shader names carry: a family names its own form or the plain one, never another family's.
struct Family {
    const char* field;
    const char* tag;
};
const Family kFamilies[] = {
    {"gate_up", "gate_up"},   {"down", "down"},   {"bf16", "bench_bf16"},
    {"dense_i8", "dense_tok_i8"},   {"dense_fp8", "dense_tok_fp8"},   {"dense_bf16", "dense_tok_bf16"},   {"head", "dense_tok_head"},
    {"dense_matrix_i8", "dense_matrix_i8"},   {"dense_matrix_fp8", "dense_matrix_fp8"},   {"dense_matrix_bf16", "dense_matrix_bf16"},
    {"int8_matrix", "head_i8_matrix"},
};

/// The plan's fields and their values: the line is name=value words.
std::map<std::string, std::string> plan_fields(const std::string& plan) {
    std::map<std::string, std::string> field;
    size_t at = 0;
    while (at < plan.size()) {
        const size_t end = plan.find(' ', at);
        const std::string word = plan.substr(at, end == std::string::npos ? std::string::npos : end - at);
        const size_t eq = word.find('=');
        if (eq != std::string::npos) field[word.substr(0, eq)] = word.substr(eq + 1);
        if (end == std::string::npos) break;
        at = end + 1;
    }
    return field;
}

/// The plan of a device that is not lavapipe: every family names its own form or the plain one, and every flag is a flag. The plan is not the lavapipe one, but it is one plan.
void check_by_family(const std::string& plan, const std::string& row) {
    const std::map<std::string, std::string> field = plan_fields(plan);
    for (const Family& f : kFamilies) {
        const auto it = field.find(f.field);
        if (it == field.end()) {
            CHECK_MSG(false, "%s: the plan has no %s field: %s", row.c_str(), f.field, plan.c_str());
            continue;
        }
        CHECK_MSG(it->second == "plain" || it->second.find(f.tag) != std::string::npos, "%s: %s names %s, another family's form", row.c_str(), f.field, it->second.c_str());
    }
    for (const char* flag : {"route_rank", "act_lanes", "argmax_split", "attend_lanes", "hazard_barriers", "fusion"}) {
        const auto it = field.find(flag);
        CHECK_MSG(it != field.end() && (it->second == "0" || it->second == "1"), "%s: the plan's %s is %s, not a flag", row.c_str(), flag,
                  it == field.end() ? "missing" : it->second.c_str());
    }
}

/// The expert kernel's row: a pretended device with the one shape 8x8x8 on 8 lanes (the plan alone is looked at), together with every other form that can go with it.
static void case_expert_kernel_fp16() {
    MatrixSupport pretended;
    pretended.extension = pretended.feature = pretended.float16 = pretended.memory_model = pretended.maintenance4 = true;
    pretended.subgroup_min = pretended.subgroup_max = 8;
    VkCooperativeMatrixPropertiesKHR p{};
    p.MSize = p.NSize = p.KSize = 8;
    p.AType = p.BType = VK_COMPONENT_TYPE_FLOAT16_KHR;
    p.CType = p.ResultType = VK_COMPONENT_TYPE_FLOAT32_KHR;
    p.scope = VK_SCOPE_SUBGROUP_KHR;
    pretended.shapes = {p};
    Env pe;
    pe.backend->set_matrix_support_for_test(pretended);
    open_or_skip(pe);
    VulkanDevice& pdev = *pe.dev;
    KernelChoices c = make({.dense_rows = true, .dense_tokens = true, .hazard = true, .argmax = true, .route = true, .act = true, .fusion = true});
    c.expert_kernel = ExpertKernel::Fp16;
    const Outcome o = pdev.select_kernels(c);
    const std::string plan = pdev.describe_plan();
    if (is_lavapipe(pdev.desc().name)) {
        const std::string want = "gate_up=moe_experts_mma_gate_up down=moe_experts_mma_down expert_rows=1 bf16=bench_bf16_rows4 bf16_rows=4 dense_i8=dense_tok_i8 dense_fp8=dense_tok_fp8 dense_bf16=dense_tok_bf16 head=dense_tok_head dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=1 act_lanes=1 argmax_split=1 attend_lanes=0 hazard_barriers=1 fusion=1 matrix=8x8x8";
        CHECK_MSG(o.ok && plan == want, "expert kernel fp16: %s\n    %s\nit must be\n    %s", o.why.c_str(), plan.c_str(), want.c_str());
    } else {
        // the fp16 expert kernel and its shape are the plan's (the shape comes from the pretended support), and every family names its own form or the plain one
        CHECK_MSG(o.ok, "expert kernel fp16: %s", o.why.c_str());
        CHECK_MSG(plan.find("gate_up=moe_experts_mma_gate_up") != std::string::npos && plan.find("down=moe_experts_mma_down") != std::string::npos,
                  "the fp16 expert kernel is not the plan's: %s", plan.c_str());
        CHECK_MSG(plan.find("matrix=8x8x8") != std::string::npos, "the plan does not name the shape: %s", plan.c_str());
        check_by_family(plan, "expert kernel fp16");
    }
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const std::string name = dev.desc().name;
    const bool lavapipe = is_lavapipe(name);
    std::printf("device: %s%s\n", name.c_str(), lavapipe ? " (the golden plans are compared)" : " (not lavapipe: the plans are printed and checked by family only)");
    const std::vector<Row> rows = {
        {"none", make({}), "gate_up=plain down=plain expert_rows=1 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"e4", make({.expert_rows = 4}), "gate_up=bench_gate_up_rows4 down=bench_down_rows4 expert_rows=4 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"e8", make({.expert_rows = 8}), "gate_up=bench_gate_up_rows8 down=bench_down_rows8 expert_rows=8 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"e8 shuffle", make({.expert_rows = 8, .shuffle = true}), "gate_up=bench_gate_up_rows8 down=bench_down_rows8 expert_rows=8 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"d4", make({.dense_rows = true}), "gate_up=plain down=plain expert_rows=1 bf16=bench_bf16_rows4 bf16_rows=4 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"d4 shuffle", make({.dense_rows = true, .shuffle = true}), "gate_up=plain down=plain expert_rows=1 bf16=bench_bf16_rows4 bf16_rows=4 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"dense tokens", make({.dense_tokens = true}), "gate_up=plain down=plain expert_rows=1 bf16=plain bf16_rows=1 dense_i8=dense_tok_i8 dense_fp8=dense_tok_fp8 dense_bf16=dense_tok_bf16 head=dense_tok_head dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"dense tokens + d4", make({.dense_rows = true, .dense_tokens = true}), "gate_up=plain down=plain expert_rows=1 bf16=bench_bf16_rows4 bf16_rows=4 dense_i8=dense_tok_i8 dense_fp8=dense_tok_fp8 dense_bf16=dense_tok_bf16 head=dense_tok_head dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"attend lanes", make({.attend = true}), "gate_up=plain down=plain expert_rows=1 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=1 hazard_barriers=0 fusion=0"},
        {"hazard barriers", make({.hazard = true}), "gate_up=plain down=plain expert_rows=1 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=1 fusion=0"},
        {"argmax split", make({.argmax = true}), "gate_up=plain down=plain expert_rows=1 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=1 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"route rank", make({.route = true}), "gate_up=plain down=plain expert_rows=1 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=1 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"act lanes", make({.act = true}), "gate_up=plain down=plain expert_rows=1 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=1 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=0"},
        {"all shuffle", make({.expert_rows = 8, .dense_rows = true, .shuffle = true, .attend = true, .hazard = true, .argmax = true, .route = true, .act = true}), "gate_up=bench_gate_up_rows8 down=bench_down_rows8 expert_rows=8 bf16=bench_bf16_rows4 bf16_rows=4 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=1 act_lanes=1 argmax_split=1 attend_lanes=1 hazard_barriers=1 fusion=0"},
        {"lean", make({.expert_rows = 8, .shuffle = true, .attend = true}), "gate_up=bench_gate_up_rows8 down=bench_down_rows8 expert_rows=8 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=1 hazard_barriers=0 fusion=0"},
        {"all + dense tokens", make({.expert_rows = 8, .dense_rows = true, .dense_tokens = true, .shuffle = true, .attend = true, .hazard = true, .argmax = true, .route = true, .act = true}), "gate_up=bench_gate_up_rows8 down=bench_down_rows8 expert_rows=8 bf16=bench_bf16_rows4 bf16_rows=4 dense_i8=dense_tok_i8 dense_fp8=dense_tok_fp8 dense_bf16=dense_tok_bf16 head=dense_tok_head dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=1 act_lanes=1 argmax_split=1 attend_lanes=1 hazard_barriers=1 fusion=0"},
        {"fusion", make({.fusion = true}), "gate_up=plain down=plain expert_rows=1 bf16=plain bf16_rows=1 dense_i8=plain dense_fp8=plain dense_bf16=plain head=plain dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=0 act_lanes=0 argmax_split=0 attend_lanes=0 hazard_barriers=0 fusion=1"},
        {"all + dense tokens + fusion", make({.expert_rows = 8, .dense_rows = true, .dense_tokens = true, .shuffle = true, .attend = true, .hazard = true, .argmax = true, .route = true, .act = true, .fusion = true}), "gate_up=bench_gate_up_rows8 down=bench_down_rows8 expert_rows=8 bf16=bench_bf16_rows4 bf16_rows=4 dense_i8=dense_tok_i8 dense_fp8=dense_tok_fp8 dense_bf16=dense_tok_bf16 head=dense_tok_head dense_matrix_i8=plain dense_matrix_fp8=plain dense_matrix_bf16=plain int8_matrix=plain route_rank=1 act_lanes=1 argmax_split=1 attend_lanes=1 hazard_barriers=1 fusion=1"},
    };
    for (const Row& r : rows) {
        std::string said;
        const Outcome o = dev.select_kernels(r.c, &said);
        CHECK_MSG(o.ok, "%s: %s", r.name, o.why.c_str());
        const std::string plan = dev.describe_plan();
        std::printf("PLAN %-20s %s\n", r.name, plan.c_str());
        if (lavapipe) {
            const std::string want = r.want;
            CHECK_MSG(plan == want, "%s: the plan is\n    %s\nit was and must be\n    %s", r.name, plan.c_str(), want.c_str());
        } else {
            check_by_family(plan, r.name);
        }
    }
    // The expert kernel's row: a pretended device with the one shape 8x8x8 on 8 lanes (the plan alone is looked at), together with every other form that can go with it.
    case_expert_kernel_fp16();
    // WHAT RAN: the plan says which shader an op family runs, the counters of the device say which one did. The argmax over a long row is the family with the plainest answer: the plain form is one
    // dispatch of `argmax`, the two-stage form (argmax_split) is one of `argmax_part` and one of `argmax_merge` and none of `argmax`. A plan that picked the other shader makes these counts differ.
    {
        auto one_argmax = [&dev]() {
            const std::vector<float> v = random_floats(300000, -10.0f, 10.0f, 91);
            bool ok = true;
            Span sx = upload_floats(dev, v, &ok), out = upload_ints(dev, {-1}, &ok);
            const Outcome o = dev.ops().argmax(dev, dev.queue(), sx, out, (int) v.size());
            CHECK_MSG(o.ok, "argmax: %s", o.why.c_str());
            if (o.ok) CHECK(download_ints(dev, out)[0] == (int) (std::max_element(v.begin(), v.end()) - v.begin()));
            dev.free(sx.buf);
            dev.free(out.buf);
        };
        auto counts = [&dev]() { return std::array<uint64_t, 3>{dev.shader_dispatches(ShaderId::Argmax), dev.shader_dispatches(ShaderId::ArgmaxPart), dev.shader_dispatches(ShaderId::ArgmaxMerge)}; };
        CHECK(dev.select_kernels(KernelChoices{}).ok);
        const auto a0 = counts();
        one_argmax();
        const auto a1 = counts();
        CHECK_MSG(a1[0] == a0[0] + 1 && a1[1] == a0[1] && a1[2] == a0[2], "the plain plan ran argmax %llu, argmax_part %llu, argmax_merge %llu more times (want 1, 0, 0)",
                  (unsigned long long) (a1[0] - a0[0]), (unsigned long long) (a1[1] - a0[1]), (unsigned long long) (a1[2] - a0[2]));
        KernelChoices split;
        split.argmax_split = true;
        CHECK(dev.select_kernels(split).ok);
        one_argmax();
        const auto a2 = counts();
        CHECK_MSG(a2[0] == a1[0] && a2[1] == a1[1] + 1 && a2[2] == a1[2] + 1, "the argmax_split plan ran argmax %llu, argmax_part %llu, argmax_merge %llu more times (want 0, 1, 1)",
                  (unsigned long long) (a2[0] - a1[0]), (unsigned long long) (a2[1] - a1[1]), (unsigned long long) (a2[2] - a1[2]));
        const std::string ran = dev.kernels_ran();
        std::printf("%s", ran.c_str());
        CHECK_MSG(ran.find("ran: argmax_part 1\n") != std::string::npos && ran.find("ran: argmax_merge 1\n") != std::string::npos && ran.find("ran: argmax 1\n") != std::string::npos,
                  "the report of what ran does not name argmax 1, argmax_part 1 and argmax_merge 1");
        CHECK(dev.select_kernels(KernelChoices{}).ok);
    }
    return finish("vulkan_kernel_plan_test");
}
