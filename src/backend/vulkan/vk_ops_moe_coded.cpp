// src/backend/vulkan/vk_ops_moe_coded.cpp - the coded NVFP4 experts (KernelChoices::expert_kernel): the coding pass (moe_code.comp) and, on its codes, gate and up, then down, on the matrix kernel the
// plan names (moe_experts_mma.comp). The plain experts are in vk_ops_moe.cpp.
#include "vk_ops_moe_blob.hpp"

namespace basalt::backend::vulkan_detail {

using namespace ops_detail;

std::string coded_experts_shape_refusal(ExpertFormat fmt, int n_embd, int n_ff) {
    constexpr int kStep = 512, kMost = 2048;   // moe_experts_mma.comp: whole steps of the weights and whole tiles of rows; the longest row the tests cover
    if (fmt != ExpertFormat::Nvfp4) return "the experts are not NVFP4";
    for (const int n : {n_embd, n_ff})
        if (n <= 0 || n % kStep != 0 || n > kMost)
            return "n_embd " + std::to_string(n_embd) + " and n_ff " + std::to_string(n_ff) + " are not both multiples of " + std::to_string(kStep) + " up to " + std::to_string(kMost);
    return {};
}

std::string one_token_shape_refusal(int n_embd, int n_ff) {
    constexpr int kBlock = 64, kMost = 2048, kLanes = 128;   // moe_experts_one.comp: a row's blocks of 64 values, and the lanes of a workgroup they divide
    for (const int n : {n_embd, n_ff}) {
        if (n <= 0 || n % kBlock != 0 || n > kMost)
            return "n_embd " + std::to_string(n_embd) + " and n_ff " + std::to_string(n_ff) + " are not both multiples of " + std::to_string(kBlock) + " up to " + std::to_string(kMost);
        if (kLanes % (n / kBlock) != 0)
            return "the blocks of 64 values of n_embd " + std::to_string(n_embd) + " and n_ff " + std::to_string(n_ff) + " do not divide the " + std::to_string(kLanes) + " lanes of a workgroup";
    }
    return {};
}

namespace {

constexpr uint32_t kCodedBindings = 7;   // blobs, ids, codes, out, table, groups, scales
constexpr uint32_t kBlocksPerGroup = 8;  // moe_code.comp: a workgroup of 256 takes 8 blocks of 32
constexpr uint32_t kOneGateUpRows = 32;  // moe_experts_one.comp: the gate rows (and the up rows) a workgroup takes
constexpr uint32_t kOneDownRows = 64;    // moe_experts_one.comp: the down rows a workgroup takes

/// The one-token experts (KernelChoices::expert_one_token) run for a call with ONE activation row (a decode step): the activation of a pair is its own row of the codes, so a group of
/// several pairs would read the weights once a pair.
bool one_token_runs(const VulkanDevice& dev, const MoeExpertsArgs& a) {
    return dev.kernel_plan().gate_up_one != ShaderId::Count && a.rows == 1;
}

struct CodePush { uint32_t blocks, x_offset, n, rule, by_plan, src, act_rows; };

Outcome op_moe_code(Device& d, Queue& q, const MoeCodeArgs& a) {
    VulkanDevice& dev = vk(d);
    const bool by_plan = a.order.count != 0;
    if (a.n <= 0 || a.n % (int) kQ8BlockElems != 0) return {false, "moe_code: n must be a positive multiple of 32"};
    if (a.rows < 1 || a.out_rows < 1 || (!by_plan && a.out_rows > a.rows)) return {false, "moe_code: rows and out_rows must be positive, and without an order there are no more out_rows than rows"};
    if (a.codes.offset != 0 || a.scales.offset != 0) return {false, "moe_code: codes and scales must start at the start of their buffers"};
    const uint64_t n = (uint64_t) a.n, out = (uint64_t) a.out_rows, blocks = out * n / kQ8BlockElems;
    Binding b[4];
    Outcome o = check_span(dev, "moe_code", "x", a.x, (uint64_t) a.rows * n, b[0]);
    if (o.ok) o = check_span(dev, "moe_code", "codes", a.codes, (out + (uint64_t) kMoeCodePadRows) * n, b[1], kF16);
    if (o.ok) o = check_span(dev, "moe_code", "scales", a.scales, blocks, b[2]);
    if (o.ok && by_plan) o = check_span(dev, "moe_code", "order", a.order, out * 2, b[3], kI32);
    if (!o.ok) return o;
    if (!by_plan) b[3] = b[0];   // a binding the shader does not read then
    const CodePush pc{(uint32_t) blocks, (uint32_t) a.x.offset, (uint32_t) a.n, dev.q8_rule(), by_plan ? 1u : 0u, (uint32_t) a.order.offset, (uint32_t) a.rows};
    uint32_t gx = 0, gy = 0;
    row_groups(ceil_div(blocks, kBlocksPerGroup), gx, gy);
    return dev.dispatch(vq(q), ShaderId::MoeCode, b, 4, &pc, sizeof pc, gx, gy);
}

/// What gate and up (side 0) or down (side 1) read and write besides the blobs and the tables.
struct Side {
    uint32_t n_in = 0, n_rows = 0;
    Span out;
    Binding codes, scales, bout;
};

/// A call of moe_experts whose arguments were checked, all of them before the first dispatch.
struct Coded {
    BlobGeometry g;
    std::vector<Binding> banks;
    Binding ids, table, groups;
    Side side[2];
};

Outcome check_side(VulkanDevice& dev, const MoeExpertsArgs& a, bool down, Side& s) {
    const Span &codes = down ? a.codes_h : a.codes_x, &scales = down ? a.scales_h : a.scales_x;
    s.n_in = (uint32_t) (down ? a.n_ff : a.n_embd);
    s.n_rows = (uint32_t) (down ? a.n_embd : a.n_ff);
    s.out = down ? a.y : a.h;
    if (codes.offset != 0 || scales.offset != 0) return {false, "moe_experts: the codes and scales must start at the start of their buffers"};
    Outcome o = check_span(dev, "moe_experts", down ? "codes_h" : "codes_x", codes, (uint64_t) (a.pairs + kMoeCodePadRows) * s.n_in, s.codes, kF16);
    if (o.ok) o = check_span(dev, "moe_experts", down ? "scales_h" : "scales_x", scales, (uint64_t) a.pairs * s.n_in / kQ8BlockElems, s.scales);
    if (o.ok) o = check_span(dev, "moe_experts", down ? "y" : "h", s.out, (uint64_t) a.pairs * s.n_rows, s.bout);
    return o;
}

/// The sizes of a call: the pairs, the groups and the banks.
Outcome check_counts(const MoeExpertsArgs& a, int group_most) {
    const ExpertBanks& eb = a.banks;
    if (a.limit < 0.0f) return {false, "moe_experts: limit must not be negative"};
    if (a.rows < 1 || a.pairs < 1 || (uint64_t) a.pairs > kMaxGroupsPerAxis) return {false, "moe_experts: rows and pairs must be positive, and pairs at most " + std::to_string(kMaxGroupsPerAxis)};
    if (eb.addresses || eb.banks.empty() || eb.n_experts <= 0) return {false, "moe_experts: the experts are read by bank: at least one bank and one expert, no addresses"};
    if (eb.n_groups < 1 || eb.n_groups > a.pairs || eb.group_max < 1 || eb.group_max > group_most)
        return {false, "moe_experts: the pairs must be grouped, in 1 to " + std::to_string(a.pairs) + " groups of at most " + std::to_string(group_most)};
    if (eb.n_rooms < 0 || eb.n_rooms > eb.n_groups) return {false, "moe_experts: n_rooms must be 0 (every group) to n_groups"};
    return {};
}

Outcome check_coded(VulkanDevice& dev, const MoeExpertsArgs& a, Coded& c) {
    const ExpertBanks& eb = a.banks;
    if (!dev.coded_experts()) return {false, "moe_experts: the device's kernel plan has no coded expert kernel (KernelChoices::expert_kernel)"};
    if (one_token_runs(dev, a)) {
        const std::string why = one_token_shape_refusal(a.n_embd, a.n_ff);
        if (!why.empty()) return {false, "moe_experts: the one-token expert kernel does not take this shape: " + why + "; the fp16 expert kernel (moe_experts_mma.comp) runs for it"};
    } else if (const std::string why = coded_experts_shape_refusal(ExpertFormat::Nvfp4, a.n_embd, a.n_ff); !why.empty())
        return {false, "moe_experts: " + why + (dev.kernel_plan().gate_up_one != ShaderId::Count ? "; the one-token expert kernel (moe_experts_one.comp) takes a call with one activation row only, and the fp16 expert kernel (moe_experts_mma.comp) takes this shape" : "")};
    Outcome o = blob_geometry("moe_experts", ExpertFormat::Nvfp4, a.n_embd, a.n_ff, c.g);
    if (!o.ok) return o;
    if (eb.blob_bytes != c.g.bytes) return {false, "moe_experts: blob_bytes is " + std::to_string(eb.blob_bytes) + ", a blob of this shape is " + std::to_string(c.g.bytes)};
    if (!(o = check_counts(a, dev.coded_group_max())).ok) return o;
    o = check_span(dev, "moe_experts", "groups", eb.groups, (uint64_t) eb.n_groups * 2 + (uint64_t) a.pairs * 2, c.groups, kI32);
    if (o.ok) o = check_span(dev, "moe_experts", "table", eb.table, (uint64_t) eb.n_experts * 2, c.table, kI32);
    if (o.ok) o = check_span(dev, "moe_experts", "ids", a.ids, (uint64_t) a.pairs, c.ids, kI32);
    for (const bool down : {false, true})
        if (o.ok) o = check_side(dev, a, down, c.side[down]);
    return o.ok ? bind_banks(dev, "moe_experts", eb, c.banks) : o;
}

/// Gate and up from the coded rows to h, or down from the coded hidden rows to y: one dispatch a bank.
Outcome coded_rows(VulkanDevice& dev, VulkanQueue& q, const MoeExpertsArgs& a, const Coded& c, bool down) {
    const ExpertBanks& eb = a.banks;
    const Side& s = c.side[down];
    GroupedPush gp{};
    gp.banked.rows = {0, (uint32_t) eb.blob_bytes, (uint32_t) eb.n_experts, (uint32_t) a.ids.offset, 0, (uint32_t) s.out.offset, s.n_in, s.n_rows, 1u, (uint32_t) (down ? c.g.d_row : c.g.gu_row),
                      (uint32_t) (down ? c.g.down_off : c.g.up_off), (uint32_t) c.g.tail_off, a.limit};
    gp.groups_offset = (uint32_t) eb.groups.offset;
    gp.n_groups = (uint32_t) eb.n_groups;
    gp.act_rows = (uint32_t) a.pairs;
    gp.out_rows = (uint32_t) (s.out.count / s.n_rows);
    const VulkanDevice::KernelPlan& plan = dev.kernel_plan();
    const bool one = one_token_runs(dev, a);
    const uint32_t rows = one ? (down ? kOneDownRows : kOneGateUpRows)   // moe_experts_one.comp: the rows a workgroup takes
                               : plan.matrix.m * (down ? kMatrixRowTiles : kMatrixRowTiles / 2);   // of one workgroup: gate and up share its tiles
    const ShaderId shader = one ? (down ? plan.down_one : plan.gate_up_one) : (down ? plan.down : plan.gate_up);
    for (size_t bank = 0; bank < c.banks.size(); ++bank) {
        push_bank(gp.banked, eb, bank);
        const Binding b[kCodedBindings] = {c.banks[bank], c.ids, s.codes, s.bout, c.table, c.groups, s.scales};
        if (bank != 0) dev.note_split_dispatch();
        if (Outcome o = dev.dispatch(q, shader, b, kCodedBindings, &gp, sizeof gp, s.n_rows / rows, (uint32_t) (eb.n_rooms != 0 ? eb.n_rooms : eb.n_groups)); !o.ok) return o;
    }
    return {};
}

Outcome op_moe_experts(Device& d, Queue& q, const MoeExpertsArgs& a) {
    VulkanDevice& dev = vk(d);
    Coded c;
    Outcome o = check_coded(dev, a, c);
    if (!o.ok) return o;
    Span order = a.banks.groups;   // the (row, place) of each pair lie behind the groups
    order.offset += (uint64_t) a.banks.n_groups * 2;
    order.count -= (uint64_t) a.banks.n_groups * 2;
    const MoeCodeArgs in{.x = a.x, .order = order, .codes = a.codes_x, .scales = a.scales_x, .rows = a.rows, .out_rows = a.pairs, .n = a.n_embd};
    const MoeCodeArgs hidden{.x = a.h, .order = {}, .codes = a.codes_h, .scales = a.scales_h, .rows = a.pairs, .out_rows = a.pairs, .n = a.n_ff};
    if (!(o = op_moe_code(d, q, in)).ok) return o;
    if (!(o = coded_rows(dev, vq(q), a, c, false)).ok) return o;
    if (!(o = op_moe_code(d, q, hidden)).ok) return o;
    return coded_rows(dev, vq(q), a, c, true);
}

}  // namespace

void fill_moe_coded_ops(OpTable& t) {
    t.moe_code = op_moe_code;
    t.moe_experts = op_moe_experts;
}

}  // namespace basalt::backend::vulkan_detail
