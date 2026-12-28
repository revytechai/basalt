// src/backend/vulkan/vk_ops_moe.cpp - the routed half of a mixture-of-experts layer: the router, the gate/up and down rows of the
// routed pairs from packed 4-bit (NVFP4) or 8-bit (MXFP8) expert blobs, and the combine. Each checks its arguments, then makes its
// dispatches; the arithmetic is in shaders/moe_*.comp and shaders/fp4_decode.glsl.
#include "vk_ops_moe_blob.hpp"

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr int kMaxRouteExperts = 512;
constexpr int kMaxRouteK = 16;
constexpr int kMaxCombineK = 15;      // native_moe_combine's contract

struct RoutePush { uint32_t n_expert, k, rows, logits_offset, ids_offset, weights_offset, renorm; float floor_; };
constexpr int kPlanMaxPairs = 128;      // moe_plan.comp: one workgroup of 128 invocations, a pair each
constexpr int kPlanBigMaxPairs = 2048;  // moe_plan_big.comp: a counting sort, for the pairs of a prompt chunk of up to 256 rows
constexpr int kPlanBlockPairs = 256;    // moe_plan_blocks.comp's kBlock: the pairs a workgroup sorts
struct PlanPush { uint32_t pairs, k, group_max, ids_offset, types_offset, plan_offset, has_types, n_expert, faults_offset, has_faults; };
struct PlanBlocksPush { PlanPush plan; uint32_t step; };
enum PlanStep : uint32_t { kPlanCount, kPlanPlace, kPlanScatter, kPlanSteps };   // moe_plan_blocks.comp's kStep constants
constexpr uint32_t kGroupedBindings = 6;   // blobs, ids, act, out, table, groups
struct CombinePush { uint32_t n, k, rows, parts_offset, w_offset, shared_offset, out_offset, has_shared; };

Outcome op_moe_route(Device& d, Queue& q, const MoeRouteArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 0) return {false, "moe_route: rows must not be negative"};
    if (a.k < 1 || a.k > kMaxRouteK) return {false, "moe_route: k must be 1 to " + std::to_string(kMaxRouteK)};
    if (a.n_expert < a.k || a.n_expert > kMaxRouteExperts) return {false, "moe_route: n_expert must be k to " + std::to_string(kMaxRouteExperts)};
    if (!(a.renorm_floor > 0.0f)) return {false, "moe_route: renorm_floor must be positive"};
    Binding b[3];
    Outcome o = check_span(dev, "moe_route", "logits", a.logits, (uint64_t) a.rows * a.n_expert, b[0]);
    if (o.ok) o = check_span(dev, "moe_route", "ids", a.ids, (uint64_t) a.rows * a.k, b[1], kI32);
    if (o.ok) o = check_span(dev, "moe_route", "weights", a.weights, (uint64_t) a.rows * a.k, b[2]);
    if (!o.ok) return o;
    if (a.rows == 0) return {};
    const RoutePush pc{(uint32_t) a.n_expert, (uint32_t) a.k, (uint32_t) a.rows, (uint32_t) a.logits.offset, (uint32_t) a.ids.offset,
                       (uint32_t) a.weights.offset, a.renorm ? 1u : 0u, a.renorm_floor};
    uint32_t gx = 0, gy = 0;
    row_groups((uint64_t) a.rows, gx, gy);
    return dev.dispatch(vq(q), dev.kernel_plan().route_rank ? ShaderId::MoeRouteRank : ShaderId::MoeRoute, b, 3, &pc, sizeof pc, gx, gy);
}

/// The row ops' arguments, whichever blobs they read: the op's name, the format, the pairs and the rows to read and write. `down` says
/// which of the two ops it is: the down op reads h [pairs][n_ff] and writes y [pairs][n_embd]; the gate/up op reads x [rows][n_embd] and
/// writes h [pairs][n_ff].
struct RowOpArgs {
    const char* op;               ///< the op's name, in the refusal
    bool down;
    ExpertFormat fmt;
    Span ids;                     ///< I32 [pairs]
    Span act;                     ///< down: h [pairs][n_ff]; gate/up: x [rows][n_embd]
    Span out;                     ///< down: y [pairs][n_embd]; gate/up: h [pairs][n_ff]
    int pairs, k, n_embd, n_ff;
    float limit;
};

constexpr int kDownOpK = 1;           // the down op reads one activation row a pair
constexpr float kDownOpLimit = 0.0f;  // the down op has no swiglu limit

/// The gate/up row op's arguments: the rows it reads and writes, the pairs, the format and the limit.
template <typename A>
RowOpArgs gate_up_row_args(const char* op, const A& a) {
    return RowOpArgs{.op = op, .down = false, .fmt = a.fmt, .ids = a.ids, .act = a.x, .out = a.h,
                     .pairs = a.pairs, .k = a.k, .n_embd = a.n_embd, .n_ff = a.n_ff, .limit = a.swiglu_limit};
}

/// The down row op's arguments: the rows it reads and writes, the pairs and the format.
template <typename A>
RowOpArgs down_row_args(const char* op, const A& a) {
    return RowOpArgs{.op = op, .down = true, .fmt = a.fmt, .ids = a.ids, .act = a.h, .out = a.y,
                     .pairs = a.pairs, .k = kDownOpK, .n_embd = a.n_embd, .n_ff = a.n_ff, .limit = kDownOpLimit};
}

/// The gate/up row op's refusal: the swiglu limit must not be negative.
Outcome check_swiglu_limit(const char* op, float limit) {
    if (limit < 0.0f) return {false, std::string(op) + ": swiglu_limit must not be negative"};
    return {};
}

/// The rows a row op reads and writes: the width of the row it reads, the rows it writes, and the rows its activation holds.
struct RowShape {
    uint64_t n_in = 0, n_rows = 0, act_rows = 0;
};

/// The rows of the row op: the width of the row it reads, the rows it writes and the rows its activation holds.
RowShape row_shape(const RowOpArgs& a) {
    RowShape s;
    s.n_in = a.down ? (uint64_t) a.n_ff : (uint64_t) a.n_embd;
    s.n_rows = a.down ? (uint64_t) a.n_embd : (uint64_t) a.n_ff;
    s.act_rows = a.down ? (uint64_t) a.pairs : ((uint64_t) a.pairs + (uint64_t) a.k - 1) / (uint64_t) a.k;
    return s;
}

/// The checks the two row ops share: the shape of the blob, the sizes and the pairs.
Outcome check_row_args(const RowOpArgs& a, uint64_t blob_bytes, BlobGeometry& g) {
    if (a.pairs < 0) return {false, std::string(a.op) + ": pairs must not be negative"};
    Outcome o = blob_geometry(a.op, a.fmt, a.n_embd, a.n_ff, g);
    if (!o.ok) return o;
    if (blob_bytes != g.bytes)
        return {false, std::string(a.op) + ": blob_bytes is " + std::to_string(blob_bytes) + ", a blob of this shape and format is " + std::to_string(g.bytes)};
    if (!a.down && a.k < 1) return {false, std::string(a.op) + ": k must be positive"};
    if ((uint32_t) a.n_embd > kMaxGroupsPerAxis || (uint32_t) a.n_ff > kMaxGroupsPerAxis || (uint64_t) a.pairs > kMaxGroupsPerAxis)
        return {false, std::string(a.op) + ": n_embd, n_ff and pairs must each be at most " + std::to_string(kMaxGroupsPerAxis)};
    return {};
}

/// The shader the row op runs: the down one or the gate/up one, of the format.
ShaderId row_shader(bool down, ExpertFormat fmt) {
    const bool nv = fmt == ExpertFormat::Nvfp4;
    return down ? (nv ? ShaderId::MoeDownNvfp4 : ShaderId::MoeDownMxfp8) : (nv ? ShaderId::MoeGateUpNvfp4 : ShaderId::MoeGateUpMxfp8);
}

/// The push constants of a row op: where the blobs are, the offsets of the rows, the shape and the geometry. The packed and the banked
/// form share them: the first three words say where the blobs are, and the banked form fills them with the bank it dispatches.
RowsPush rows_push(const RowOpArgs& a, const RowShape& s, const BlobGeometry& g, uint32_t blob_base, uint32_t blob_bytes, uint32_t n_blobs) {
    return RowsPush{blob_base, blob_bytes, n_blobs, (uint32_t) a.ids.offset, (uint32_t) a.act.offset, (uint32_t) a.out.offset,
                    (uint32_t) s.n_in, (uint32_t) s.n_rows, a.down ? 1u : (uint32_t) a.k, (uint32_t) (a.down ? g.d_row : g.gu_row),
                    (uint32_t) (a.down ? g.down_off : g.up_off), (uint32_t) g.tail_off, a.limit};
}

/// The packed row op: the experts in one span of whole blobs.
Outcome expert_rows(Device& d, Queue& q, const RowOpArgs& a, Span blobs, uint64_t blob_bytes) {
    VulkanDevice& dev = vk(d);
    BlobGeometry g;
    Outcome o = check_row_args(a, blob_bytes, g);
    if (!o.ok) return o;
    const RowShape s = row_shape(a);
    Binding b[4];
    o = check_bytes(dev, a.op, "blobs", blobs, blobs.count / blob_bytes * blob_bytes, b[0]);
    if (o.ok && blobs.count < blob_bytes) o = {false, std::string(a.op) + ": blobs holds " + std::to_string(blobs.count) + " bytes, less than one blob"};
    if (o.ok) o = check_span(dev, a.op, "ids", a.ids, (uint64_t) a.pairs, b[1], kI32);
    if (o.ok) o = check_span(dev, a.op, a.down ? "h" : "x", a.act, s.act_rows * s.n_in, b[2]);
    if (o.ok) o = check_span(dev, a.op, a.down ? "y" : "h", a.out, (uint64_t) a.pairs * s.n_rows, b[3]);
    if (!o.ok) return o;
    if (a.pairs == 0) return {};
    const RowsPush pc = rows_push(a, s, g, (uint32_t) blobs.offset, (uint32_t) blob_bytes, (uint32_t) (blobs.count / blob_bytes));
    return dev.dispatch(vq(q), row_shader(a.down, a.fmt), b, 4, &pc, sizeof pc, (uint32_t) s.n_rows, (uint32_t) a.pairs);
}

Outcome op_moe_gate_up_fp4(Device& d, Queue& q, const MoeGateUpFp4Args& a) {
    Outcome o = check_swiglu_limit("moe_gate_up_fp4", a.swiglu_limit);
    if (!o.ok) return o;
    const RowOpArgs rows = gate_up_row_args("moe_gate_up_fp4", a);
    return expert_rows(d, q, rows, a.blobs, a.blob_bytes);
}

Outcome op_moe_down_fp4(Device& d, Queue& q, const MoeDownFp4Args& a) {
    const RowOpArgs rows = down_row_args("moe_down_fp4", a);
    return expert_rows(d, q, rows, a.blobs, a.blob_bytes);
}

/// The plan of more pairs than one workgroup holds: a counting sort in blocks, three dispatches over the device's scratch (n_expert + 1 integers a block, so it is as large as the chunk in use needs).
Outcome plan_blocks(VulkanDevice& dev, Queue& q, const PlanPush& plan, const Binding (&b)[4]) {
    const uint32_t blocks = (plan.pairs + kPlanBlockPairs - 1) / kPlanBlockPairs;
    const uint64_t bytes = (uint64_t) blocks * (plan.n_expert + 1) * sizeof(int32_t);
    Buffer scratch;
    Outcome o = dev.scratch_buffer(bytes, scratch);
    Binding all[5] = {b[0], b[1], b[2], {}, b[3]};
    if (o.ok) o = check_span(dev, "moe_plan", "scratch", Span{scratch, 0, bytes / sizeof(int32_t), Dtype::I32}, bytes / sizeof(int32_t), all[3], kI32);
    for (uint32_t step = kPlanCount; step < kPlanSteps && o.ok; ++step) {
        const PlanBlocksPush pc{plan, step};
        o = dev.dispatch(vq(q), ShaderId::MoePlanBlocks, all, 5, &pc, sizeof pc, step == kPlanPlace ? 1 : blocks, 1);
    }
    return o;
}

/// The plan's spans and the bindings they make: the ids, the types (the ids again when there are none), the plan and the faults.
Outcome check_plan_args(VulkanDevice& dev, const MoePlanArgs& a, Binding b[4], bool& has_types, bool& has_faults) {
    has_types = a.types.count != 0;
    has_faults = a.faults.count != 0;
    Outcome o = check_span(dev, "moe_plan", "ids", a.ids, (uint64_t) a.pairs, b[0], kI32);
    if (o.ok) o = has_types ? check_span(dev, "moe_plan", "types", a.types, (uint64_t) a.n_expert, b[1], kI32) : check_span(dev, "moe_plan", "ids", a.ids, (uint64_t) a.pairs, b[1], kI32);   // unread without types
    if (o.ok) o = check_span(dev, "moe_plan", "plan", a.plan, (uint64_t) moe_plan_ints(a.pairs), b[2], kI32);
    if (o.ok && has_faults) o = check_span(dev, "moe_plan", "faults", a.faults, (uint64_t) kMoePlanFaults, b[3], kI32);
    if (!has_faults) b[3] = b[2];   // a binding the shaders do not touch then
    return o;
}

/// The routing plan of a layer on the device: one workgroup up to kPlanBigMaxPairs, blocks above. See MoePlanArgs.
Outcome op_moe_plan(Device& d, Queue& q, const MoePlanArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.pairs < 1 || a.pairs > kMoePlanMaxPairs) return {false, "moe_plan: pairs must be 1 to " + std::to_string(kMoePlanMaxPairs)};
    if (a.k < 1 || a.pairs % a.k != 0) return {false, "moe_plan: k must be positive and divide the pairs (pair = row * k + j)"};
    if (a.group_max < 1 || a.group_max > std::max(kGroupRowsMax, dev.coded_group_max())) return {false, "moe_plan: group_max must be 1 to " + std::to_string(std::max(kGroupRowsMax, dev.coded_group_max()))};
    if (a.n_expert < 1 || (a.pairs > kPlanBigMaxPairs && a.n_expert > kMaxRouteExperts)) return {false, "moe_plan: n_expert must be positive, and at most " + std::to_string(kMaxRouteExperts) + " for more than " + std::to_string(kPlanBigMaxPairs) + " pairs"};
    bool has_types = false, has_faults = false;
    Binding b[4];
    Outcome o = check_plan_args(dev, a, b, has_types, has_faults);
    if (!o.ok) return o;
    const PlanPush pc{(uint32_t) a.pairs, (uint32_t) a.k, (uint32_t) a.group_max, (uint32_t) a.ids.offset, (uint32_t) a.types.offset, (uint32_t) a.plan.offset, has_types ? 1u : 0u, (uint32_t) a.n_expert,
                      (uint32_t) a.faults.offset, has_faults ? 1u : 0u};
    if (a.pairs > kPlanBigMaxPairs) return plan_blocks(dev, q, pc, b);
    return dev.dispatch(vq(q), a.pairs <= kPlanMaxPairs ? ShaderId::MoePlan : ShaderId::MoePlanBig, b, 4, &pc, sizeof pc, 1, 1);   // one workgroup either way
}

Outcome op_moe_combine(Device& d, Queue& q, const MoeCombineArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 0 || a.n_embd <= 0) return {false, "moe_combine: rows must not be negative and n_embd must be positive"};
    if (a.k < 1 || a.k > kMaxCombineK) return {false, "moe_combine: k must be 1 to " + std::to_string(kMaxCombineK)};
    if ((uint64_t) a.rows > kMaxGroupsPerAxis) return {false, "moe_combine: rows must be at most " + std::to_string(kMaxGroupsPerAxis)};
    const bool has_shared = a.shared.count != 0;
    Binding b[4];
    Outcome o = check_span(dev, "moe_combine", "parts", a.parts, (uint64_t) a.rows * a.k * a.n_embd, b[0]);
    if (o.ok) o = check_span(dev, "moe_combine", "weights", a.weights, (uint64_t) a.rows * a.k, b[1]);
    if (o.ok && has_shared) o = check_span(dev, "moe_combine", "shared", a.shared, (uint64_t) a.rows * a.n_embd, b[2]);
    if (o.ok) o = check_span(dev, "moe_combine", "out", a.out, (uint64_t) a.rows * a.n_embd, b[3]);
    if (!o.ok) return o;
    if (!has_shared) b[2] = b[3];   // a binding the shader never reads
    if (a.rows == 0) return {};
    const CombinePush pc{(uint32_t) a.n_embd, (uint32_t) a.k, (uint32_t) a.rows, (uint32_t) a.parts.offset, (uint32_t) a.weights.offset,
                         (uint32_t) a.shared.offset, (uint32_t) a.out.offset, has_shared ? 1u : 0u};
    return dev.dispatch(vq(q), ShaderId::MoeCombine, b, 4, &pc, sizeof pc, ceil_div((uint64_t) a.n_embd, kWorkgroupSize), (uint32_t) a.rows);
}

/// What the banked row op has after its checks: the bindings, the rows' shape and the blob's geometry.
struct BankedRows {
    Binding ids, act, out, table, groups;
    std::vector<Binding> bank_bindings;
    BlobGeometry g;
    RowShape shape;
};

/// The checks the banked row ops share: the shape of the blob, the banks, the sizes and the pairs.
Outcome check_banked_args(VulkanDevice& dev, const RowOpArgs& a, const ExpertBanks& eb, BlobGeometry& g) {
    if (a.pairs < 0) return {false, std::string(a.op) + ": pairs must not be negative"};
    Outcome o = blob_geometry(a.op, a.fmt, a.n_embd, a.n_ff, g);
    if (!o.ok) return o;
    if (eb.blob_bytes != g.bytes)
        return {false, std::string(a.op) + ": blob_bytes is " + std::to_string(eb.blob_bytes) + ", a blob of this shape and format is " + std::to_string(g.bytes)};
    if (!a.down && a.k < 1) return {false, std::string(a.op) + ": k must be positive"};
    if (eb.n_experts <= 0) return {false, std::string(a.op) + ": the banks hold no experts (n_experts must be positive)"};
    if (eb.addresses && !dev.can_address_buffers())
        return {false, std::string(a.op) + ": the table holds device addresses and this device gives none (no bufferDeviceAddress)"};
    if (!eb.addresses && eb.banks.empty()) return {false, std::string(a.op) + ": no banks"};
    if ((uint32_t) a.n_embd > kMaxGroupsPerAxis || (uint32_t) a.n_ff > kMaxGroupsPerAxis || (uint64_t) a.pairs > kMaxGroupsPerAxis)
        return {false, std::string(a.op) + ": n_embd, n_ff and pairs must each be at most " + std::to_string(kMaxGroupsPerAxis)};
    return {};
}

/// The checks of the grouped form: the pairs of one expert each, read by bank.
Outcome check_grouped_args(VulkanDevice& dev, const RowOpArgs& a, const ExpertBanks& eb, Binding& bgroups) {
    if (eb.addresses) return {false, std::string(a.op) + ": grouped pairs are read by bank, not by address"};
    if (eb.group_max < 1 || eb.group_max > kGroupRowsMax) return {false, std::string(a.op) + ": group_max must be 1 to " + std::to_string(kGroupRowsMax)};
    if (!a.down && a.k != 1) return {false, std::string(a.op) + ": grouped pairs read an activation row each (k must be 1)"};
    if (dev.storage_buffer_limit() != 0 && dev.storage_buffer_limit() < kGroupedBindings)
        return {false, std::string(a.op) + ": the grouped form binds " + std::to_string(kGroupedBindings) + " storage buffers, this device allows " + std::to_string(dev.storage_buffer_limit())};
    if ((uint64_t) eb.n_groups > (uint64_t) a.pairs) return {false, std::string(a.op) + ": more groups than pairs"};
    if (eb.n_rooms < 0 || eb.n_rooms > eb.n_groups) return {false, std::string(a.op) + ": n_rooms must be 0 (every group) to n_groups"};
    return check_span(dev, a.op, "groups", eb.groups, (uint64_t) eb.n_groups * 2 + (uint64_t) a.pairs * 2, bgroups, kI32);   // the groups, then (src row, dst row) of each pair
}

constexpr uint32_t kBankedBlobBase = 0;   // the banked form's base word: push_bank fills it with the bank's offset

/// The grouped dispatch: one dispatch a bank, the weights decoded once for the group's pairs.
Outcome dispatch_grouped(VulkanDevice& dev, VulkanQueue& q, const RowOpArgs& a, const ExpertBanks& eb, const BankedRows& rows, BankedPush pc) {
    const bool nv = a.fmt == ExpertFormat::Nvfp4;
    ShaderId gshader = a.down ? (nv ? ShaderId::MoeDownGroupedNvfp4 : ShaderId::MoeDownGroupedMxfp8)
                              : (nv ? ShaderId::MoeGateUpGroupedNvfp4 : ShaderId::MoeGateUpGroupedMxfp8);
    // KernelChoices: the NVFP4 form with several rows a workgroup (the same bits for groups of any size); the grid's x is the rows over the rows a workgroup. MXFP8 keeps its plain shader.
    const VulkanDevice::KernelPlan& kp = dev.kernel_plan();
    uint32_t rows_per_wg = 1;
    if (nv && kp.expert_rows > 1 && (a.down ? kp.down : kp.gate_up) != ShaderId::Count) {
        gshader = a.down ? kp.down : kp.gate_up;
        rows_per_wg = kp.expert_rows;
    }
    GroupedPush gp{};
    gp.banked = pc;
    gp.groups_offset = (uint32_t) eb.groups.offset;
    gp.n_groups = (uint32_t) eb.n_groups;
    gp.act_rows = (uint32_t) rows.shape.act_rows;
    gp.out_rows = (uint32_t) (a.out.count / rows.shape.n_rows);
    for (size_t bank = 0; bank < eb.banks.size(); ++bank) {
        push_bank(gp.banked, eb, bank);
        const Binding b[kGroupedBindings] = {rows.bank_bindings[bank], rows.ids, rows.act, rows.out, rows.table, rows.groups};
        if (bank != 0) dev.note_split_dispatch();
        Outcome o = dev.dispatch(q, gshader, b, kGroupedBindings, &gp, sizeof gp, (uint32_t) ((rows.shape.n_rows + rows_per_wg - 1) / rows_per_wg),
                                 (uint32_t) (eb.n_rooms != 0 ? eb.n_rooms : eb.n_groups));
        if (!o.ok) return o;
    }
    return {};
}

/// The dispatch by address: one dispatch for all the banks, the table holding the blobs' device addresses.
Outcome dispatch_addressed(VulkanDevice& dev, VulkanQueue& q, const RowOpArgs& a, const BankedRows& rows, BankedPush pc) {
    const bool nv = a.fmt == ExpertFormat::Nvfp4;
    const ShaderId shader = a.down ? (nv ? ShaderId::MoeDownAddressNvfp4 : ShaderId::MoeDownAddressMxfp8)
                                   : (nv ? ShaderId::MoeGateUpAddressNvfp4 : ShaderId::MoeGateUpAddressMxfp8);
    const Binding b[5] = {rows.table, rows.ids, rows.act, rows.out, rows.table};
    return dev.dispatch(q, shader, b, 5, &pc, sizeof pc, (uint32_t) rows.shape.n_rows, (uint32_t) a.pairs);
}

/// The dispatch by bank: one dispatch a bank.
Outcome dispatch_by_bank(VulkanDevice& dev, VulkanQueue& q, const RowOpArgs& a, const ExpertBanks& eb, const BankedRows& rows, BankedPush pc) {
    const bool nv = a.fmt == ExpertFormat::Nvfp4;
    const ShaderId shader = a.down ? (nv ? ShaderId::MoeDownBankedNvfp4 : ShaderId::MoeDownBankedMxfp8)
                                   : (nv ? ShaderId::MoeGateUpBankedNvfp4 : ShaderId::MoeGateUpBankedMxfp8);
    for (size_t bank = 0; bank < eb.banks.size(); ++bank) {
        push_bank(pc, eb, bank);
        const Binding b[5] = {rows.bank_bindings[bank], rows.ids, rows.act, rows.out, rows.table};
        if (bank != 0) dev.note_split_dispatch();
        Outcome o = dev.dispatch(q, shader, b, 5, &pc, sizeof pc, (uint32_t) rows.shape.n_rows, (uint32_t) a.pairs);
        if (!o.ok) return o;
    }
    return {};
}

/// The experts in several banks: the shape checks of expert_rows, then the table, the banks and the dispatches (one a bank, or one for all by address).
Outcome banked_rows(Device& d, Queue& q, const RowOpArgs& a, const ExpertBanks& eb) {
    VulkanDevice& dev = vk(d);
    BankedRows rows;
    Outcome o = check_banked_args(dev, a, eb, rows.g);
    if (!o.ok) return o;
    rows.shape = row_shape(a);
    // grouped gate/up: the pairs read activation rows by the table's indices, so the span is as many rows as it holds (at least one), whatever the pair count
    if (eb.n_groups > 0 && !a.down) rows.shape.act_rows = std::max<uint64_t>(1, a.act.count / rows.shape.n_in);
    if (eb.n_groups > 0) {
        o = check_grouped_args(dev, a, eb, rows.groups);
        if (!o.ok) return o;
    }
    o = check_span(dev, a.op, "table", eb.table, (uint64_t) eb.n_experts * 2, rows.table, kI32);
    if (o.ok) o = check_span(dev, a.op, "ids", a.ids, (uint64_t) a.pairs, rows.ids, kI32);
    if (o.ok) o = check_span(dev, a.op, a.down ? "h" : "x", a.act, rows.shape.act_rows * rows.shape.n_in, rows.act);
    if (o.ok) o = check_span(dev, a.op, a.down ? "y" : "h", a.out, (uint64_t) a.pairs * rows.shape.n_rows, rows.out);
    if (!o.ok) return o;
    if (!eb.addresses && !(o = bind_banks(dev, a.op, eb, rows.bank_bindings)).ok) return o;
    if (a.pairs == 0) return {};
    BankedPush pc{};
    pc.rows = rows_push(a, rows.shape, rows.g, kBankedBlobBase, (uint32_t) eb.blob_bytes, (uint32_t) eb.n_experts);
    if (eb.n_groups > 0) return dispatch_grouped(dev, vq(q), a, eb, rows, pc);
    if (eb.addresses) return dispatch_addressed(dev, vq(q), a, rows, pc);
    return dispatch_by_bank(dev, vq(q), a, eb, rows, pc);
}

Outcome op_moe_gate_up_banked(Device& d, Queue& q, const MoeGateUpBankedArgs& a) {
    Outcome o = check_swiglu_limit("moe_gate_up_banked", a.swiglu_limit);
    if (!o.ok) return o;
    const RowOpArgs rows = gate_up_row_args("moe_gate_up_banked", a);
    return banked_rows(d, q, rows, a.banks);
}

Outcome op_moe_down_banked(Device& d, Queue& q, const MoeDownBankedArgs& a) {
    const RowOpArgs rows = down_row_args("moe_down_banked", a);
    return banked_rows(d, q, rows, a.banks);
}

}  // namespace

void fill_moe_ops(OpTable& t) {
    t.moe_route = op_moe_route;
    t.moe_gate_up_fp4 = op_moe_gate_up_fp4;
    t.moe_down_fp4 = op_moe_down_fp4;
    t.moe_combine = op_moe_combine;
    t.moe_plan = op_moe_plan;
    t.moe_gate_up_banked = op_moe_gate_up_banked;
    t.moe_down_banked = op_moe_down_banked;
}

}  // namespace basalt::backend::vulkan_detail
