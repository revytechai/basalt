// src/backend/vulkan/vk_kernel_plan.cpp - THE kernel plan: the one place that decides which shader an op family runs.
//
// select_kernels reads the options (backend::KernelChoices), asks each planner function for its family, and fills the KernelPlan; the ops read the plan and never an option, and a model never
// names a ShaderId. A new alternative form is: a field of KernelChoices (its contract in the comment, "exact" or not), a planner function below, a row of the table of forms, and a clause of the
// report. The shape guard of a form (tokens > 1, the vec4 alignment of an offset, the format) is a property of the CALL and stays in the op, written in the field's comment.
// Forms of one family that replace each other are ordered HERE (the plan names one shader per family), and two that cannot combine are refused by name.
#include "vk_device.hpp"

#include "vk_matrix.hpp"

#include "vk_shaders.hpp"
#include "vk_spirv.hpp"

#include <algorithm>
#include <string>

namespace basalt::backend::vulkan_detail {

std::string qsa_attend_lanes_refusal(const VulkanDevice& dev);   // vk_ops_qsa_attend.cpp: "" where the lanes kernel's workgroup fits, else the limit it exceeds
std::string coded_experts_shape_refusal(ExpertFormat fmt, int n_embd, int n_ff);   // vk_ops_moe_coded.cpp: "" where the coded experts take blobs of this format and shape
std::string one_token_shape_refusal(int n_embd, int n_ff);   // vk_ops_moe_coded.cpp: "" where the one-token experts take a shape (their own rule, not the fp16 kernel's)

namespace {

/// What each form promises, and the test that proves it. `exact`: the same bits as the plain form for every input of the proof; `grouping_invariant`: the same bits for a row whatever rows it is
/// grouped with. A promise without a test named here is not made: a form is added to this table with the ctest name that proves its row, or it does not print "yes".
struct FormPromise {
    const char* field;
    bool exact;
    bool grouping_invariant;
    const char* proof;   // the ctest entries that compare the form with the plain one, bit for bit
};
constexpr FormPromise kForms[] = {
    {"expert_rows", true, true, "vulkan_kernel_choices_test, model_vulkan_test (kernel choices), vulkan_microbench_smoke"},
    {"dense_rows", true, true, "vulkan_kernel_choices_test, model_vulkan_test (kernel choices)"},
    {"dense_tokens", true, true, "vulkan_dense_tokens_* (every token's result is the plain form's bit for bit), model_vulkan_dense_tokens_test"},
    {"shuffle_tree", true, true, "vulkan_kernel_choices_test (the shuffle form against the shared-memory tree)"},
    {"attend_lanes", true, true, "vulkan_attend_lanes_test"},
    {"hazard_barriers", true, true, "vulkan_overlap_test, model_vulkan_test (device-routed runs with hazard barriers)"},
    {"argmax_split", true, true, "vulkan_small_ops_test (the two-stage form)"},
    {"route_rank", true, true, "vulkan_route_quant_test"},
    {"act_lanes", true, true, "vulkan_route_quant_test"},
    {"fusion", true, true, "hc_ple_vulkan_test hc_read and shared_write (the fused op against the unfused ones, bit for bit), model_vulkan_test (the fused model against fusion off: every logit of every step)"},
    {"flush_layers", true, true, "model_vulkan_test (flush_layers 1 and 2 against one submit a step: the logits and tokens bit for bit, and the host's time before the GPU starts)"},
    {"ple_late", true, true, "model_vulkan_test (ple_late alone, with flush_layers and with hazard barriers against the plain run: the logits and tokens bit for bit, the held-gate run)"},
    {"expert_kernel fp16", false, true, "vulkan_moe_experts_test (a pair's bits in any grouping, and the same with expert_ordered; other bits than the plain kernel's, the error against double no larger)"},
    {"dense_matrix", false, true, "vulkan_dense_matrix_test (a token's bits in any grouping of the window's tokens and in any order of them; other bits than the plain form's, the error against double no larger)"},
    {"expert_one_token", false, true, "vulkan_moe_one_token_test (a pair's bits in any grouping, the error against double no larger than the other kernels', the planted faults seen)"},
    {"int8_matrix", true, true, "vulkan_int8_matrix_test (the head's results against the plain kernel's, bit for bit, and against an int32 oracle; the planted faults seen)"},
};

/// Which forms run by default, one row each: `value` 0 is off (the basis says why), else the value that turns it on (4 or 8 rows, a layer count, 1). A form is turned on HERE and nowhere else, and the
/// row names the proof: a run on a GB10 with the real model, where the form gives every score of every position byte for byte as the plain one does, over prompts read in one chunk and over single
/// tokens. The speed of every form is measured on a GB10 only.
constexpr char kNotProven[] = "no bits proof on a GB10 yet";
constexpr char kProvenBits[] = "byte for byte the plain form's scores on a GB10: Qwen4-35B-A3B, a prompt of 512 in one chunk and 64 tokens after it, two texts, plain and fp16 experts; "
                               "and four texts of 127 single tokens";
constexpr VulkanDevice::ProvenForm kProvenForms[] = {
    {"expert_rows", 0, kNotProven},
    {"shuffle_tree", 1, kProvenBits},
    {"dense_rows", 4, kProvenBits},
    {"attend_lanes", 1, kProvenBits},
    {"hazard_barriers", 1, kProvenBits},
    {"argmax_split", 1, kProvenBits},
    {"route_rank", 1, kProvenBits},
    {"act_lanes", 1, kProvenBits},
    {"flush_layers", 0, kNotProven},
    {"ple_late", 0, kNotProven},
    {"dense_tokens", 1, kProvenBits},
    {"fusion", 1, kProvenBits},
};
constexpr char kSpeedNote[] = "speed of these forms is measured on a GB10 only: on any other device they are chosen by the features it reports, speed not measured on this device";

std::string matrix_text(const MatrixShape& s) { return std::to_string(s.m) + "x" + std::to_string(s.n) + "x" + std::to_string(s.k); }

/// The NVFP4 expert shaders of a rows-a-workgroup form, with the shuffle tree or without.
void set_expert_shaders(VulkanDevice::KernelPlan& plan, int rows, bool shuffle) {
    if (rows == 4) {
        plan.gate_up = shuffle ? ShaderId::BenchGateUpRows4Shuf : ShaderId::BenchGateUpRows4;
        plan.down = shuffle ? ShaderId::BenchDownRows4Shuf : ShaderId::BenchDownRows4;
    } else if (rows == 8) {
        plan.gate_up = shuffle ? ShaderId::BenchGateUpRows8Shuf : ShaderId::BenchGateUpRows8;
        plan.down = shuffle ? ShaderId::BenchDownRows8Shuf : ShaderId::BenchDownRows8;
    }
    plan.expert_rows = rows > 0 ? (uint32_t) rows : 1u;
}

/// Whether the plan names a dense product (KernelChoices::dense_matrix): the form is one a format, so any of the three counts.
bool dense_matrix_on(const VulkanDevice::KernelPlan& plan) { return plan.dense_matrix_i8 != ShaderId::Count || plan.dense_matrix_fp8 != ShaderId::Count || plan.dense_matrix_bf16 != ShaderId::Count; }

/// The dense products' modules: the shape's, one a format (the int8, the FP8 and the BF16 build).
void set_dense_matrix_modules(VulkanDevice::KernelPlan& plan, bool big) {
    plan.dense_matrix_i8 = big ? ShaderId::DenseMatrixI8x16 : ShaderId::DenseMatrixI8x8;
    plan.dense_matrix_fp8 = big ? ShaderId::DenseMatrixFp8x16 : ShaderId::DenseMatrixFp8x8;
    plan.dense_matrix_bf16 = big ? ShaderId::DenseMatrixBf16x16 : ShaderId::DenseMatrixBf16x8;
}

/// The dense products the device's storage buffer limit refuses: the int8 and the FP8 builds bind five buffers, the BF16 build four (its row's scale is made in the workgroup). Each one
/// that does not fit is dropped from the plan, and the report says which: the plain products of that format run instead.
void drop_unbindable_dense_products(const VulkanDevice& dev, VulkanDevice::KernelPlan& plan, std::string& said) {
    if (!dev.dense_matrix_fits(plan.dense_matrix_i8)) {
        plan.dense_matrix_i8 = ShaderId::Count;
        said += "the int8 dense products bind more storage buffers than this device allows; the plain int8 products run; ";
    }
    if (!dev.dense_matrix_fits(plan.dense_matrix_fp8)) {
        plan.dense_matrix_fp8 = ShaderId::Count;
        said += "the FP8 dense products bind more storage buffers than this device allows; the plain FP8 products run; ";
    }
    if (!dev.dense_matrix_fits(plan.dense_matrix_bf16)) {
        plan.dense_matrix_bf16 = ShaderId::Count;
        said += "the BF16 dense products bind more storage buffers than this device allows; the plain BF16 products run; ";
    }
}

/// The promises of the forms the plan turned on, as the line prints them: exact= and grouping_invariant= are "yes" only when every form on has a proof in the table, and the proofs are named.
std::string promises_text(const VulkanDevice::KernelPlan& plan, int rows, bool shuffle, bool dense_window_forms, bool hazard) {
    const bool on[] = {rows > 0, plan.bf16_rows > 1, dense_window_forms, shuffle && (rows > 0 || plan.bf16_rows > 1), plan.attend_lanes, hazard, plan.argmax_split, plan.route_rank, plan.act_lanes, plan.fusion, plan.flush_layers > 0, plan.ple_late, plan.matrix.m != 0,
                       dense_matrix_on(plan), plan.gate_up_one != ShaderId::Count, plan.int8_matrix != ShaderId::Count};
    static_assert(sizeof(on) / sizeof(on[0]) == sizeof(kForms) / sizeof(kForms[0]), "one flag a row of the table of forms");
    bool exact = true, grouping = true;
    std::string proofs;
    for (size_t i = 0; i < sizeof(on) / sizeof(on[0]); ++i) {
        if (!on[i]) continue;
        exact = exact && kForms[i].exact;
        grouping = grouping && kForms[i].grouping_invariant;
        proofs += std::string(proofs.empty() ? "" : "; ") + kForms[i].field + ": " + kForms[i].proof;
    }
    return std::string(" exact=") + (exact ? "yes" : "no") + " grouping_invariant=" + (grouping ? "yes" : "no") + (proofs.empty() ? "" : " (proved by " + proofs + ")");
}

/// The line select_kernels reports: what runs, what it promises, and what the device refused (`said`).
std::string kernels_report(const VulkanDevice::KernelPlan& plan, int rows, bool shuffle, bool hazard, const std::string& said) {
    const bool dense_window_forms = plan.dense_tok_i8 != ShaderId::Count;
    const bool dense_products_on = dense_matrix_on(plan);
    const std::string experts = plan.matrix.m != 0 ? "fp16 matrices " + matrix_text(plan.matrix) : rows > 0 ? std::to_string(rows) + " rows a workgroup" : "plain";
    const std::string one_token = plan.gate_up_one != ShaderId::Count ? ", one token for a call with one row" : "";
    return "kernels: NVFP4 experts " + experts + one_token + ", BF16 matvec " + (plan.bf16_rows > 1 ? "4 rows a workgroup" : "plain") +
           ", dense matvecs and head " + (dense_window_forms ? "dense tokens 16 a workgroup for " + std::to_string(plan.dense_min_rows) + " rows and more, plain for fewer" : std::string("plain")) +
           ", dense products " + (dense_products_on ? "on fp16 cooperative matrices for " + std::to_string(plan.dense_matrix_min_rows) + " rows and more, plain for fewer" : std::string("plain")) +
           ", int8 head " + (plan.int8_matrix != ShaderId::Count ? "on int8 cooperative matrices for " + std::to_string(plan.int8_matrix_min_rows) + " tokens and more where a row is a multiple of " + std::to_string(plan.int8_matrix_shape.k) + " codes, else plain" : std::string("plain")) +
           ", reduction tree " + (shuffle && (rows > 0 || plan.bf16_rows > 1) ? "by subgroup shuffles" : "in shared memory") + ", attention " +
           (plan.attend_lanes ? "a lane a (cell, query head)" : "plain") + ", fused ops " + (plan.fusion ? "on" : "off") + ", decode step " +
           (plan.flush_layers > 0 ? "submitted every " + std::to_string(plan.flush_layers) + " layers" : std::string("in one submit")) + ", n-gram rows " + (plan.ple_late ? "read while the layers run" : "read first") + promises_text(plan, rows, shuffle, dense_window_forms, hazard) + (said.empty() ? "" : " (" + said + ")");
}

}  // namespace

/// A variant of R rows a workgroup runs 64 * R invocations and a shared row of the activation plus the trees: it must fit what the device allows.
bool VulkanDevice::expert_rows_fit(uint32_t rows) const {
    const WorkgroupLimits w = workgroup_limits();
    return w.invocations >= 64u * rows && w.size_x >= 64u * rows && w.shared_bytes >= 8192u + 4u * 64u * rows + 1024u;
}

/// The largest of 8, 4 (or none) rows a workgroup that the device takes, at most `asked`; what it refused is said.
int VulkanDevice::fit_expert_rows(int asked, std::string& said) const {
    int rows = asked;
    while (rows > 0 && !expert_rows_fit((uint32_t) rows)) {
        said += "expert_rows " + std::to_string(rows) + " does not fit this device's workgroup limits; ";
        rows = rows == 8 ? 4 : 0;
    }
    return rows;
}

/// The 16-tokens dense variants run 64 invocations and 16 trees of 64 floats (or ints) of shared memory, one of the two kinds a shader.
bool VulkanDevice::dense_tokens_fit() const {
    const WorkgroupLimits w = workgroup_limits();
    return w.invocations >= 64u && w.size_x >= 64u && w.shared_bytes >= 4u * 64u * KernelPlan::kDenseTokens + 1024u;
}

/// One line that says every field of the plan: the shaders by the name of their module, "plain" where the plain one runs.
std::string VulkanDevice::describe_plan() const {
    const KernelPlan& p = kernel_plan_;
    auto name = [](ShaderId id) { return id == ShaderId::Count ? std::string("plain") : std::string(shader_blob(id, false).name); };
    return "gate_up=" + name(p.gate_up) + " down=" + name(p.down) + " expert_rows=" + std::to_string(p.expert_rows) + " bf16=" + name(p.bf16) + " bf16_rows=" + std::to_string(p.bf16_rows) +
           " dense_i8=" + name(p.dense_tok_i8) + " dense_fp8=" + name(p.dense_tok_fp8) + " dense_bf16=" + name(p.dense_tok_bf16) + " head=" + name(p.dense_tok_head) +
           " dense_matrix_i8=" + name(p.dense_matrix_i8) + " dense_matrix_fp8=" + name(p.dense_matrix_fp8) + " dense_matrix_bf16=" + name(p.dense_matrix_bf16) +
           " int8_matrix=" + name(p.int8_matrix) +
           " route_rank=" + (p.route_rank ? "1" : "0") + " act_lanes=" + (p.act_lanes ? "1" : "0") + " argmax_split=" + (p.argmax_split ? "1" : "0") + " attend_lanes=" + (p.attend_lanes ? "1" : "0") +
           " hazard_barriers=" + (hazard_barriers_ ? "1" : "0") + " fusion=" + (p.fusion ? "1" : "0") + (coded_experts() ? " matrix=" + matrix_text(p.matrix) + (p.matrix.ordered != 0 ? " ordered" : "") : "");
}

std::vector<ShaderId> VulkanDevice::selected_variant_shaders() const {
    const KernelPlan& p = kernel_plan_;
    std::vector<ShaderId> out;
    for (const ShaderId id : {p.gate_up, p.down, p.gate_up_one, p.down_one, p.bf16, p.dense_tok_i8, p.dense_tok_fp8, p.dense_tok_bf16, p.dense_tok_head, p.dense_matrix_i8, p.dense_matrix_fp8,
                              p.dense_matrix_bf16, p.int8_matrix})
        if (id != ShaderId::Count) out.push_back(id);
    if (coded_experts()) out.push_back(ShaderId::MoeCode);
    if (dense_matrix_on(p)) out.push_back(ShaderId::DenseCode);
    if (p.attend_lanes) out.insert(out.end(), {ShaderId::QsaAttendLanesF16, ShaderId::QsaAttendLanesQ8});
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------------------- the planners, one a family

/// The NVFP4 experts: 4 or 8 weight rows a workgroup where the device fits them (the largest that fits is taken, what was refused is said), with the shuffle tree where it is usable.
/// expert_kernel comes first: the fp16 kernel takes the place of both. By name it runs or the request is refused; Auto takes the plain ones where it cannot, and says why.
Outcome VulkanDevice::plan_experts(KernelPlan& plan, const KernelChoices& c, bool shuffle, int& rows, std::string& said) const {
    if (c.expert_kernel == ExpertKernel::Tile) return {false, "select_kernels: the tile expert kernel is not built yet"};
    if (c.expert_kernel == ExpertKernel::Fp16 && c.expert_rows != 0) return {false, "select_kernels: expert_rows is a form of the plain expert kernel, it cannot be combined with the fp16 one"};
    if (c.expert_kernel != ExpertKernel::Plain) {
        const std::string why = plan_matrix_experts(plan, c);
        if (why.empty()) {
            if (c.expert_rows != 0) said += "expert_rows is not used: the fp16 expert kernel runs; ";
            return {};
        }
        if (c.expert_kernel == ExpertKernel::Fp16) return {false, "select_kernels: the fp16 expert kernel cannot run: " + why};
        said += "the fp16 expert kernel cannot run (" + why + "): the plain expert kernel runs; ";
    }
    if (c.expert_ordered) said += "expert_ordered is not used: it is a form of the fp16 expert kernel; ";
    rows = fit_expert_rows(c.expert_rows, said);
    set_expert_shaders(plan, rows, shuffle);
    return {};
}

/// Everything the fp16 kernel needs is asked here, so that a plan that names it can run: the experts' format and shape (when the caller said them), the device's features and matrix shapes, and
/// the limits, which its module does not show (the workgroup is a specialization constant).
std::string VulkanDevice::plan_matrix_experts(KernelPlan& plan, const KernelChoices& c) const {
    const bool shape_said = c.expert_n_embd != 0 || c.expert_n_ff != 0;
    // the shape the coded path takes: the fp16 kernel's own rule, or the one-token kernel's when that form is asked for (it takes shapes the fp16 kernel does not, and the present kernel
    // refuses them for a call with more than one row: moe_experts says so by name then)
    std::string why;
    if (c.expert_format != ExpertFormat::Nvfp4) why = "the experts are not NVFP4";
    else if (shape_said) why = c.expert_one_token ? one_token_shape_refusal(c.expert_n_embd, c.expert_n_ff) : coded_experts_shape_refusal(c.expert_format, c.expert_n_embd, c.expert_n_ff);
    if (!why.empty()) return why;
    MatrixShape shape;
    why = choose_matrix_shape(pd_.matrix, shape);
    if (!why.empty()) return why;
    const WorkgroupLimits w = workgroup_limits();
    if (w.invocations < shape.lanes || w.size_x < shape.lanes)
        return "it needs workgroups of " + std::to_string(shape.lanes) + " invocations, the device allows " + std::to_string(std::min(w.invocations, w.size_x));
    for (const std::string& refused : binding_refusals_)   // more buffers, shared memory or push constants than the device allows: the op was dropped, with the reason
        if (refused.rfind("moe_experts ", 0) == 0) return refused;
    shape.ordered = c.expert_ordered;
    plan.matrix = shape;
    plan.gate_up = ShaderId::MoeExpertsMmaGateUp;
    plan.down = ShaderId::MoeExpertsMmaDown;
    return {};
}

/// The one-token experts (KernelChoices::expert_one_token): the coded experts' kernel for a call with ONE activation row (a decode step), where every group of the plan holds one pair. They
/// need the coded path (the codes of moe_code.comp), and their sizes are their own: n_in a multiple of 64 up to 2048 whose blocks divide the lanes of a workgroup.
void VulkanDevice::plan_expert_one_token(KernelPlan& plan, const KernelChoices& c, std::string& said) const {
    if (!c.expert_one_token) return;
    if (plan.matrix.m == 0) {
        said += "the one-token expert kernel is not used: the experts do not run through moe_experts (KernelChoices::expert_kernel); ";
        return;
    }
    const bool shape_said = c.expert_n_embd != 0 || c.expert_n_ff != 0;
    const std::string why = shape_said ? one_token_shape_refusal(c.expert_n_embd, c.expert_n_ff) : std::string();
    if (!why.empty()) {
        said += "the one-token expert kernel does not take this shape (" + why + "): the fp16 expert kernel runs; ";
        return;
    }
    const WorkgroupLimits w = workgroup_limits();
    if (w.invocations < 128u || w.size_x < 128u) {
        said += "the one-token expert kernel needs workgroups of 128 invocations, the device allows " + std::to_string(std::min(w.invocations, w.size_x)) + ": the fp16 expert kernel runs; ";
        return;
    }
    plan.gate_up_one = ShaderId::MoeExpertsOneGateUp;
    plan.down_one = ShaderId::MoeExpertsOneDown;
}

/// The dense matvecs: the BF16 matvec four rows a workgroup, the 16-token forms of the i8, fp8, bf16 matvecs and the int8 head. The two can both be asked for: the bf16 matvec of a window of
/// more than one token takes the 16-token form, one token takes the four rows form (the shape guard is in op_matvec_bf16).
void VulkanDevice::plan_dense(KernelPlan& plan, const KernelChoices& c, bool shuffle, std::string& said) const {
    if (c.dense_rows && expert_rows_fit(4)) {
        plan.bf16 = shuffle ? ShaderId::BenchBf16Rows4Shuf : ShaderId::BenchBf16Rows4;
        plan.bf16_rows = 4;
    } else if (c.dense_rows) {
        said += "dense_rows does not fit this device's workgroup limits; ";
    }
    if (c.dense_tokens && dense_tokens_fit()) {
        plan.dense_tok_i8 = ShaderId::DenseTokI8;
        plan.dense_tok_fp8 = ShaderId::DenseTokFp8;
        plan.dense_tok_bf16 = ShaderId::DenseTokBf16;
        plan.dense_tok_head = ShaderId::DenseTokHead;
    } else if (c.dense_tokens) {
        said += "dense_tokens does not fit this device's workgroup limits; ";
    }
}

/// The dense products on fp16 cooperative matrices (KernelChoices::dense_matrix): the device's matrix shape and the two kernels of the plan. The shape is the experts' (the one with
/// the most products), and the dense products take it as it is: 8 or 16 of each. There is a module a shape (the shape is a build-time constant), so only the square shapes run. A device
/// without a usable shape runs the plain products, and the report says why.
void VulkanDevice::plan_dense_matrix(KernelPlan& plan, const KernelChoices& c, std::string& said) const {
    if (!c.dense_matrix) return;
    MatrixShape shape;
    std::string why = choose_matrix_shape(pd_.matrix, shape);
    if (why.empty() && !(shape.m == kMatrixShape16 && shape.n == kMatrixShape16 && shape.k == kMatrixShape16) && !(shape.m == kMatrixShape8 && shape.n == kMatrixShape8 && shape.k == kMatrixShape8))
        why = "the device's fp16 matrix shape is " + matrix_text(shape) + ", not 16 x 16 x 16 or 8 x 8 x 8";
    if (why.empty()) {
        const WorkgroupLimits w = workgroup_limits();
        if (w.invocations < shape.lanes || w.size_x < shape.lanes)
            why = "it needs workgroups of " + std::to_string(shape.lanes) + " invocations, the device allows " + std::to_string(std::min(w.invocations, w.size_x));
    }
    if (!why.empty()) {
        said += "dense_matrix cannot run (" + why + "): the plain dense products run; ";
        return;
    }
    const bool big = shape.m == kMatrixShape16;
    set_dense_matrix_modules(plan, big);
    plan.dense_matrix_shape = shape;   // the module a shape has it: the workgroup's width and the tiles are its own
    drop_unbindable_dense_products(*this, plan, said);
}

/// The int8 head's modules (head_i8_matrix.comp), a shape each: the kernel, and the two faulty ones the test runs in its place.
struct Int8Module {
    uint32_t m, n, k;
    ShaderId kernel, faulty_signs, faulty_order;
};
constexpr Int8Module kInt8Modules[] = {
    {8, 8, 8, ShaderId::HeadI8Matrix8x8x8, ShaderId::HeadI8MatrixUnsigned8x8x8, ShaderId::HeadI8MatrixOrder8x8x8},
    {16, 16, 32, ShaderId::HeadI8Matrix16x16x32, ShaderId::HeadI8MatrixUnsigned16x16x32, ShaderId::HeadI8MatrixOrder16x16x32},
    {16, 8, 32, ShaderId::HeadI8Matrix16x8x32, ShaderId::HeadI8MatrixUnsigned16x8x32, ShaderId::HeadI8MatrixOrder16x8x32},
};
const Int8Module* int8_modules_of(const MatrixShape& s) {
    for (const Int8Module& x : kInt8Modules)
        if (x.m == s.m && x.n == s.n && x.k == s.k) return &x;
    return nullptr;
}

/// Whether `id` is a module of the int8 head in the plan's shape: only such a one may be dispatched, for the host's grid is that shape's.
bool VulkanDevice::int8_module_of_plan(ShaderId id) const {
    const Int8Module* x = kernel_plan_.int8_matrix != ShaderId::Count ? int8_modules_of(kernel_plan_.int8_matrix_shape) : nullptr;
    return x != nullptr && (id == x->kernel || id == x->faulty_signs || id == x->faulty_order);
}

/// What stands against a shape of the int8 head on this device: no module in this build, or a limit its module passes. "" when it can run.
std::string VulkanDevice::int8_shape_refusal(const MatrixShape& shape) const {
    const Int8Module* x = int8_modules_of(shape);
    if (x == nullptr) return "this build has no module for it";
    const WorkgroupLimits w = workgroup_limits();
    if (w.invocations < shape.lanes || w.size_x < shape.lanes)
        return "it needs workgroups of " + std::to_string(shape.lanes) + " invocations, the device allows " + std::to_string(std::min(w.invocations, w.size_x));
    const ShaderBlob& blob = shader_blob(x->kernel, false);
    if (blob.bindings > storage_buffer_limit()) return "its module binds " + std::to_string(blob.bindings) + " storage buffers, this device allows " + std::to_string(storage_buffer_limit()) + " to one shader";
    const SpirvUse use = spirv_use(blob.words, blob.word_count);
    if (use.shared_bytes > shared_memory_limit())
        return "its module declares " + std::to_string(use.shared_bytes) + " bytes of workgroup shared memory, this device allows " + std::to_string(shared_memory_limit()) + " to one workgroup (maxComputeSharedMemorySize)";
    return {};
}

/// The head's whole-number product on int8 cooperative matrices (KernelChoices::int8_matrix): the largest int8 matrix shape of the device that can run, and its module. Without one the plain head runs, and
/// the report says why.
void VulkanDevice::plan_int8_matrix(KernelPlan& plan, const KernelChoices& c, std::string& said) const {
    if (!c.int8_matrix) return;
    MatrixShape shape;
    const std::string why = choose_int8_matrix_shape(pd_.matrix, [this](const MatrixShape& s) { return int8_shape_refusal(s); }, shape);
    if (!why.empty()) {
        said += "int8_matrix cannot run (" + why + "): the plain head runs; ";
        return;
    }
    plan.int8_matrix = int8_modules_of(shape)->kernel;
    plan.int8_matrix_shape = shape;   // the module a shape has it: the workgroup's width and the tiles are its own
}

/// Decode attention with a lane a (cell, query head), where the device takes its workgroup; the plain attention runs otherwise and the limit is said.
void VulkanDevice::plan_attention(KernelPlan& plan, const KernelChoices& c, std::string& said) const {    if (!c.attend_lanes) return;
    const std::string why = qsa_attend_lanes_refusal(*this);
    plan.attend_lanes = why.empty();
    if (!why.empty()) said += why + ": the plain attention runs; ";
}

/// What ran: every shader that was dispatched with its count, in the order of the shader ids, and the total. The counts are of the module that ran after any substitution.
std::string VulkanDevice::kernels_ran() const {
    std::string out;
    uint64_t total = 0;
    for (size_t i = 0; i < (size_t) ShaderId::Count; ++i) {
        if (shader_count_[i] == 0) continue;
        out += "ran: " + std::string(shader_blob((ShaderId) i, false).name) + " " + std::to_string(shader_count_[i]) + "\n";
        total += shader_count_[i];
    }
    return out + "ran: total " + std::to_string(total) + "\n";
}

Outcome VulkanDevice::select_kernels(const KernelChoices& c, std::string* report) {
    Outcome u = usable("select_kernels");
    if (!u.ok) return u;
    if (c.expert_rows != 0 && c.expert_rows != 4 && c.expert_rows != 8) return {false, "select_kernels: expert_rows must be 0, 4 or 8, it is " + std::to_string(c.expert_rows)};
    KernelPlan plan;
    std::string said;
    const bool shuffle = c.shuffle_tree && workgroup_limits().shuffle32;
    if (c.shuffle_tree && !shuffle)
        said += "the shuffle tree is not used on this device (its subgroups are " + std::to_string(desc_.caps.subgroup_size) +
                " lanes wide, or vary in width, or lack relative shuffles): the shared-memory tree runs, the same bits; ";
    int rows = 0;
    if (Outcome o = plan_experts(plan, c, shuffle, rows, said); !o.ok) return o;
    plan_expert_one_token(plan, c, said);
    plan_dense(plan, c, shuffle, said);
    plan_dense_matrix(plan, c, said);
    plan_int8_matrix(plan, c, said);
    plan_attention(plan, c, said);
    plan.argmax_split = c.argmax_split;
    plan.route_rank = c.route_rank;
    plan.act_lanes = c.act_lanes;
    plan.fusion = c.fusion;
    plan.dense_min_rows = (uint32_t) std::max(2, c.dense_tokens_min_rows);
    plan.dense_matrix_min_rows = (uint32_t) std::max(1, c.dense_matrix_min_rows);
    plan.int8_matrix_min_rows = (uint32_t) std::max(1, c.int8_matrix_min_rows);
    plan.flush_layers = std::max(0, c.flush_layers);
    plan.ple_late = c.ple_late;
    kernel_plan_ = plan;
    hazard_barriers_ = c.hazard_barriers;
    if (report != nullptr) *report = kernels_report(plan, rows, shuffle, c.hazard_barriers, said);
    return {};
}

/// The forms the table names as proven, turned on; for each form that is not on, why not. The device's limits are applied by select_kernels, which names what a device refuses.
KernelChoices VulkanDevice::defaults_from(const ProvenForm* rows, size_t n, std::string* why) const {
    KernelChoices c;
    std::string on, faults;
    std::vector<std::pair<std::string, std::string>> off;   // (basis, the forms off for it): forms with the same reason are said together
    for (size_t i = 0; i < n; ++i) {
        if (rows[i].value == 0) {
            auto it = std::find_if(off.begin(), off.end(), [&](const auto& p) { return p.first == rows[i].basis; });
            if (it == off.end()) it = off.insert(off.end(), {rows[i].basis, ""});
            it->second += std::string(it->second.empty() ? "" : ", ") + rows[i].field;
        } else if (!set_kernel_field(c, rows[i].field, rows[i].value)) {
            faults += std::string("; ") + rows[i].field + " is not a kernel choice (a fault of the table)";
        } else {
            on += std::string(on.empty() ? "" : ", ") + rows[i].field + " " + std::to_string(rows[i].value);
        }
    }
    if (why != nullptr) {
        *why = "by default on: " + (on.empty() ? std::string("none") : on);
        for (const auto& p : off) *why += "; off (" + p.second + "): " + p.first;
        *why += faults + "; " + kSpeedNote;
    }
    return c;
}

KernelChoices VulkanDevice::default_kernels(std::string* why) const {
    if (test_proven_n_ != 0) return defaults_from(test_proven_, test_proven_n_, why);
    return defaults_from(kProvenForms, sizeof kProvenForms / sizeof kProvenForms[0], why);
}

}  // namespace basalt::backend::vulkan_detail
