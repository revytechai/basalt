// src/backend/vulkan/vk_ops_stq.cpp - the STQ-Trellis (PAIR1) routed experts: the activation prep, the trellis rows, the finish and the
// SwiGLU. Each op checks its arguments, then makes its dispatch; the arithmetic is in shaders/stq_{prep,rows,finish,swiglu}.comp and
// follows the CPU kernels (stq_prep, stq_rows, exl3_finish, swiglu) float for float: the integer parts are bit-exact, and the one
// transcendental (the SwiGLU's exponential) is the device's own, within a tolerance the tests state.
#include "vk_ops_common.hpp"

#include "basalt/backend/stq_types.hpp"

#include <cmath>

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr int kStqTypeBase = 192;          // the type id of rate n = 24; a type is kStqTypeBase + (n - 24) / 2
constexpr int kStqMinRate = 24, kStqMaxRate = 64;
constexpr int kStqRateCount = (kStqMaxRate - kStqMinRate) / 2 + 1;
constexpr int kStqBlock = 128;             // the Hadamard block, and the rows of one finish block
constexpr int kStqTile = 16;               // a trellis tile is 16 inputs by 16 outputs
constexpr int kStqRowsPerGroup = 64;       // stq_rows.comp: one invocation a row
constexpr uint64_t kStqRateDivisor = 128;  // bytes of a matrix: n_in * n_out * n / 128

/// One row of the PAIR1 codebook: the constants of a rate (Sushi's table, MIT; the same numbers as the CPU kernels').
struct RateRow { uint32_t mult, rot, mask0, mask1; };
constexpr RateRow kRatesLow[7] = {
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u}, {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u}, {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},
    {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u}, {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u}, {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},
    {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},
};
constexpr RateRow kRatesMid[7] = {
    {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
};
constexpr RateRow kRatesHigh[7] = {
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu},
    {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u}, {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u}, {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},
    {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},
};
// the codebook row of rate index i (0 to kStqRateCount - 1); the table is cut in three, so that no run of its rows is as long as a copy of another
constexpr const RateRow& rate_row(int i) { return i < 7 ? kRatesLow[i] : i < 14 ? kRatesMid[i - 7] : kRatesHigh[i - 14]; }
static_assert(kStqRateCount == 21, "the three parts of the codebook table hold every rate");
static_assert(kStqTypeBase == kStqTypeFirst && kStqTypeBase + kStqRateCount - 1 == kStqTypeLast && kStqMinRate == kStqRateFirst, "stq_types.hpp names the types of this table");

struct PrepPush { uint32_t n_in, x_offset, suh_offset, qi_offset, d_offset; float had_scale; };
struct RowsPush { uint32_t n_in, n_out, nt, tr_word_offset, qi_offset, d_offset, out_offset, n, mult, rot, mask0, mask1; };
struct FinishPush { uint32_t n, v_offset, svh_offset; float had_scale; };
struct SwigluPush { uint32_t count, gate_offset, up_offset, out_offset; float limit; };

/// 1 / sqrt(128) rounded as the CPU rounds it (a float division of a float square root), so the transforms scale alike.
float hadamard_scale() { return 1.0f / std::sqrt((float) kStqBlock); }

Outcome check_group(const char* op, int nt) {
    if (nt < 1 || nt > kStqMaxTokens) return {false, std::string(op) + ": nt must be 1 to " + std::to_string(kStqMaxTokens) + " tokens"};
    return {};
}

Outcome op_stq_prep(Device& d, Queue& q, Span x, Span suh, Span qi, Span dscale, int n_in, int nt) {
    VulkanDevice& dev = vk(d);
    Outcome o = check_group("stq_prep", nt);
    if (!o.ok) return o;
    if (n_in <= 0 || n_in % kStqBlock != 0) return {false, "stq_prep: n_in must be a positive multiple of " + std::to_string(kStqBlock) + " (the Hadamard block)"};
    const uint64_t n = (uint64_t) n_in, blocks = n / kStqBlock, total = n * (uint64_t) nt;
    Binding b[4];
    o = check_span(dev, "stq_prep", "x", x, total, b[0]);
    if (o.ok) o = check_span(dev, "stq_prep", "suh", suh, n, b[1], kF16);
    if (o.ok) o = check_span(dev, "stq_prep", "qi", qi, total, b[2], kI32);
    if (o.ok) o = check_span(dev, "stq_prep", "d", dscale, blocks * (uint64_t) nt, b[3]);
    if (!o.ok) return o;
    const PrepPush pc{(uint32_t) n_in, (uint32_t) x.offset, (uint32_t) suh.offset, (uint32_t) qi.offset, (uint32_t) dscale.offset, hadamard_scale()};
    return dev.dispatch(vq(q), ShaderId::StqPrep, b, 4, &pc, sizeof pc, (uint32_t) blocks, (uint32_t) nt);
}

Outcome op_stq_rows(Device& d, Queue& q, const StqRowsArgs& a) {
    VulkanDevice& dev = vk(d);
    Outcome o = check_group("stq_rows", a.nt);
    if (!o.ok) return o;
    if (a.type < kStqTypeBase || a.type >= kStqTypeBase + kStqRateCount) return {false, "stq_rows: type " + std::to_string(a.type) + " is not an STQ-Trellis rate"};
    if (a.n_in <= 0 || a.n_in % kStqBlock != 0) return {false, "stq_rows: n_in must be a positive multiple of " + std::to_string(kStqBlock)};
    if (a.n_out < 0 || a.n_out % kStqTile != 0) return {false, "stq_rows: n_out must be a non-negative multiple of " + std::to_string(kStqTile)};
    const int rate = kStqMinRate + 2 * (a.type - kStqTypeBase);
    const uint64_t matrix_bytes = (uint64_t) a.n_in * (uint64_t) a.n_out * (uint64_t) rate / kStqRateDivisor;
    const uint64_t blocks = (uint64_t) a.n_in / kStqBlock;
    Binding b[4];
    o = check_bytes(dev, "stq_rows", "trellis", a.trellis, matrix_bytes, b[0]);
    if (o.ok) o = check_span(dev, "stq_rows", "qi", a.qi, (uint64_t) a.n_in * a.nt, b[1], kI32);
    if (o.ok) o = check_span(dev, "stq_rows", "d", a.d, blocks * (uint64_t) a.nt, b[2]);
    if (o.ok) o = check_span(dev, "stq_rows", "out", a.out, (uint64_t) a.n_out * a.nt, b[3]);
    if (!o.ok) return o;
    if (a.n_out == 0) return {};
    const uint32_t groups = ceil_div((uint64_t) a.n_out, kStqRowsPerGroup);
    if (groups > kMaxGroupsPerAxis) return {false, "stq_rows: n_out is above " + std::to_string((uint64_t) kMaxGroupsPerAxis * kStqRowsPerGroup) + " rows"};
    const RateRow& r = rate_row((rate - kStqMinRate) / 2);
    const RowsPush pc{(uint32_t) a.n_in, (uint32_t) a.n_out, (uint32_t) a.nt, (uint32_t) (a.trellis.offset / kWordBytes), (uint32_t) a.qi.offset,
                      (uint32_t) a.d.offset, (uint32_t) a.out.offset, (uint32_t) rate, r.mult, r.rot, r.mask0, r.mask1};
    return dev.dispatch(vq(q), ShaderId::StqRows, b, 4, &pc, sizeof pc, groups, 1);
}

Outcome op_stq_finish(Device& d, Queue& q, Span v, Span svh, int n, int nt) {
    VulkanDevice& dev = vk(d);
    Outcome o = check_group("stq_finish", nt);
    if (!o.ok) return o;
    if (n <= 0 || n % kStqBlock != 0) return {false, "stq_finish: n must be a positive multiple of " + std::to_string(kStqBlock) + " (the Hadamard block)"};
    Binding b[2];
    o = check_span(dev, "stq_finish", "v", v, (uint64_t) n * nt, b[0]);
    if (o.ok) o = check_span(dev, "stq_finish", "svh", svh, (uint64_t) n, b[1], kF16);
    if (!o.ok) return o;
    const FinishPush pc{(uint32_t) n, (uint32_t) v.offset, (uint32_t) svh.offset, hadamard_scale()};
    return dev.dispatch(vq(q), ShaderId::StqFinish, b, 2, &pc, sizeof pc, (uint32_t) (n / kStqBlock), (uint32_t) nt);
}

Outcome op_stq_swiglu(Device& d, Queue& q, Span gate, Span up, Span out, int count, float limit) {
    VulkanDevice& dev = vk(d);
    if (count < 0) return {false, "stq_swiglu: count must not be negative"};
    if (!(limit >= 0.0f)) return {false, "stq_swiglu: limit must be zero (none) or positive"};
    Binding b[3];
    const Outcome o = check_swiglu_spans(dev, "stq_swiglu", gate, up, out, (uint64_t) count, b);
    if (!o.ok) return o;
    if (count == 0) return {};
    const SwigluPush pc{(uint32_t) count, (uint32_t) gate.offset, (uint32_t) up.offset, (uint32_t) out.offset, limit};
    return dev.dispatch(vq(q), ShaderId::StqSwiglu, b, 3, &pc, sizeof pc, groups_for((uint64_t) count), 1);
}

/// The push of the three batched shaders (stq_{prep,rows,finish}_batch.comp): the layer's shape and where the tables are, then the stage's own fields.
struct BatchPush {
    uint32_t H, F, C, blob_base, bank, bank_bytes, n_banks, ids_offset, types_offset, groups_offset, n_groups;
    uint32_t mode, n_in, act_rows, x_offset, qi_offset, d_offset, v_offset, out_offset, out_rows;
    float had_scale;
};
constexpr uint32_t kBatchBindings = 8;   // the banks' one, ids, types, table, groups, and three of the stage's
constexpr int kBatchGroupMax = 16;

/// The shape of the call: the pairs and the two widths, in the units the checks use.
struct StqShape {
    uint64_t pairs = 0, H = 0, F = 0, hb = 0, fb = 0;
};

/// The bindings of the batched stages: the tables, the rows and the scratch.
struct StqBindings {
    Binding ids, types, table, groups, x, out, qgu, dgu, gu, hid, qd, dd, y;
    std::vector<Binding> banks;
};

/// One stage: the shader, the bindings it reads and the grid.
struct StageCall {
    ShaderId shader = ShaderId::Count;
    uint32_t n_bind = 0;
    Binding b5, b6, b7;
    uint32_t gx = 0, gy = 0;
};

constexpr uint32_t kStqModeGateUp = 0;   // the prep shader's mode of the gate's and the up's
constexpr uint32_t kStqModeDown = 1;     // the prep shader's mode of the down

/// One prep stage: the rows prepared from the routed rows in place, the gate's and the up's (kStqModeGateUp) or the down's (kStqModeDown).
struct PrepStage {
    uint32_t mode = kStqModeGateUp;  // the shader's mode: the gate's and the up's, or the down's
    uint64_t n_in = 0;               // the width the stage reads
    uint64_t groups = 0;             // the groups of rows it prepares: the gate's and the up's two a pair, the down one
    Span x, qi, d;                   // the input, the routed ids and the scales
    Binding bx, bqi, bd;             // the bindings of the three
};

/// The checks of the call: the widths, the banks and the groups.
Outcome check_stq_args(VulkanDevice& dev, const StqExpertsArgs& a, StqShape& s) {
    const int H = a.n_embd, F = a.n_ff;
    if (H <= 0 || F <= 0 || H % kStqBlock != 0 || F % kStqBlock != 0)
        return {false, "stq_experts: n_embd and n_ff must be positive multiples of " + std::to_string(kStqBlock) + " (the Hadamard block)"};
    if (!(a.limit >= 0.0f)) return {false, "stq_experts: limit must be zero (none) or positive"};   // before the first stage runs
    const ExpertBanks& eb = a.banks;
    if (eb.addresses) return {false, "stq_experts: the experts are read by bank, not by address"};
    if (eb.banks.empty() || eb.n_experts <= 0) return {false, "stq_experts: no banks"};
    if (eb.n_groups < 1 || eb.n_groups > a.pairs) return {false, "stq_experts: n_groups must be 1 to the number of pairs"};
    if (eb.group_max < 1 || eb.group_max > kBatchGroupMax) return {false, "stq_experts: group_max must be 1 to " + std::to_string(kBatchGroupMax)};
    if ((uint64_t) 2 * (uint64_t) a.pairs > kMaxGroupsPerAxis) return {false, "stq_experts: more pairs than one dispatch's rows"};
    if (dev.storage_buffer_limit() != 0 && dev.storage_buffer_limit() < kBatchBindings)
        return {false, "stq_experts: the batched stages bind " + std::to_string(kBatchBindings) + " storage buffers, this device allows " + std::to_string(dev.storage_buffer_limit())};
    s.pairs = (uint64_t) a.pairs;
    s.H = (uint64_t) H;
    s.F = (uint64_t) F;
    s.hb = s.H / kStqBlock;
    s.fb = s.F / kStqBlock;
    return {};
}

/// The tables and the rows of the call: the ids, the types, the table, the groups, the input and the output.
Outcome check_stq_tables(VulkanDevice& dev, const StqExpertsArgs& a, const StqShape& s, StqBindings& b) {
    const char* op = "stq_experts";
    const ExpertBanks& eb = a.banks;
    Outcome o = check_span(dev, op, "ids", a.ids, s.pairs, b.ids, kI32);
    if (o.ok) o = check_span(dev, op, "types", a.types, s.pairs, b.types, kI32);
    if (o.ok) o = check_span(dev, op, "table", eb.table, (uint64_t) eb.n_experts * 2, b.table, kI32);
    if (o.ok) o = check_span(dev, op, "groups", eb.groups, (uint64_t) eb.n_groups * 2 + s.pairs * 2, b.groups, kI32);   // the jobs, then (src row, dst row) of each pair
    if (o.ok) o = check_span(dev, op, "x", a.x, s.H, b.x);                                                         // at least one row: the pairs name theirs
    if (o.ok) o = check_span(dev, op, "out", a.out, s.H, b.out);
    return o;
}

/// The scratch of the call: the prepared rows, the gate's and the up's rows, the hidden rows, the down's prepared rows, the results and the banks.
Outcome check_stq_scratch(VulkanDevice& dev, const StqExpertsArgs& a, const StqShape& s, StqBindings& b) {
    const char* op = "stq_experts";
    const ExpertBanks& eb = a.banks;
    Outcome o = check_span(dev, op, "qgu", a.qgu, 2 * s.pairs * s.H, b.qgu, kI32);
    if (o.ok) o = check_span(dev, op, "dgu", a.dgu, 2 * s.pairs * s.hb, b.dgu);
    if (o.ok) o = check_span(dev, op, "gu", a.gu, 2 * s.pairs * s.F, b.gu);
    if (o.ok) o = check_span(dev, op, "hid", a.hid, s.pairs * s.F, b.hid);
    if (o.ok) o = check_span(dev, op, "qd", a.qd, s.pairs * s.F, b.qd, kI32);
    if (o.ok) o = check_span(dev, op, "dd", a.dd, s.pairs * s.fb, b.dd);
    if (o.ok) o = check_span(dev, op, "y", a.y, s.pairs * s.H, b.y);
    b.banks.resize(eb.banks.size());
    for (size_t i = 0; o.ok && i < eb.banks.size(); ++i) o = check_bytes(dev, op, ("bank " + std::to_string(i)).c_str(), eb.banks[i], eb.banks[i].count, b.banks[i]);
    return o;
}

/// The push constants of the batched stages: the layer's shape and where the tables are.
BatchPush stq_push(const StqExpertsArgs& a, const StqShape& s) {
    const ExpertBanks& eb = a.banks;
    BatchPush pc{};
    pc.H = (uint32_t) s.H;
    pc.F = (uint32_t) s.F;
    pc.C = (uint32_t) a.pairs;
    pc.n_banks = (uint32_t) eb.banks.size();
    pc.ids_offset = (uint32_t) a.ids.offset;
    pc.types_offset = (uint32_t) a.types.offset;
    pc.groups_offset = (uint32_t) eb.groups.offset;
    pc.n_groups = (uint32_t) eb.n_groups;
    pc.act_rows = (uint32_t) std::max<uint64_t>(1, a.x.count / s.H);
    pc.out_rows = (uint32_t) std::max<uint64_t>(1, a.out.count / s.H);
    pc.had_scale = hadamard_scale();
    return pc;
}

/// One stage: the dispatch of each bank in turn (a pair or a job is done by the dispatch of the bank its expert is in).
Outcome run_stage(VulkanDevice& dev, VulkanQueue& q, const StqExpertsArgs& a, const StqBindings& b, BatchPush& pc, const StageCall& call) {
    const ExpertBanks& eb = a.banks;
    for (size_t bank = 0; bank < eb.banks.size(); ++bank) {
        pc.blob_base = (uint32_t) eb.banks[bank].offset;
        pc.bank = (uint32_t) bank;
        pc.bank_bytes = (uint32_t) eb.banks[bank].count;
        const Binding bs[kBatchBindings] = {b.banks[bank], b.ids, b.types, b.table, b.groups, call.b5, call.b6, call.b7};
        if (bank != 0) dev.note_split_dispatch();
        if (Outcome r = dev.dispatch(q, call.shader, bs, call.n_bind, &pc, sizeof pc, call.gx, call.gy); !r.ok) return r;
    }
    return {};
}

/// The prep of a stage's input: the rows prepared from the routed rows in place.
Outcome run_prep(VulkanDevice& dev, VulkanQueue& q, const StqExpertsArgs& a, const StqBindings& b, BatchPush& pc, const PrepStage& s) {
    pc.mode = s.mode;
    pc.n_in = (uint32_t) s.n_in;
    pc.x_offset = (uint32_t) s.x.offset;
    pc.qi_offset = (uint32_t) s.qi.offset;
    pc.d_offset = (uint32_t) s.d.offset;
    const StageCall call{ShaderId::StqPrepBatch, 8, s.bx, s.bqi, s.bd, (uint32_t) (s.n_in / kStqBlock), (uint32_t) s.groups};
    return run_stage(dev, q, a, b, pc, call);
}

/// The seven dispatches of the call: the gate's and the up's prep, rows and finish, the SwiGLU, then the down's prep, rows and finish.
Outcome run_stq_stages(Device& d, Queue& q, const StqExpertsArgs& a, const StqShape& s, const StqBindings& b, BatchPush& pc) {
    VulkanDevice& dev = vk(d);
    const uint64_t P = s.pairs, Hn = s.H, Fn = s.F;
    const uint32_t jobs = (uint32_t) a.banks.n_groups;
    // the gate's and the up's input, prepared from the routed rows in place (which = 0, 1)
    const PrepStage gate_up{kStqModeGateUp, Hn, 2 * P, a.x, a.qgu, a.dgu, b.x, b.qgu, b.dgu};
    if (Outcome r = run_prep(dev, vq(q), a, b, pc, gate_up); !r.ok) return r;
    // their rows
    pc.qi_offset = (uint32_t) a.qgu.offset; pc.d_offset = (uint32_t) a.dgu.offset; pc.out_offset = (uint32_t) a.gu.offset;
    if (Outcome r = run_stage(dev, vq(q), a, b, pc, StageCall{ShaderId::StqRowsBatch, 8, b.qgu, b.dgu, b.gu, ceil_div(Fn, kStqRowsPerGroup), 2 * jobs}); !r.ok) return r;
    // their finish, in place
    pc.v_offset = (uint32_t) a.gu.offset; pc.out_offset = (uint32_t) a.gu.offset;
    if (Outcome r = run_stage(dev, vq(q), a, b, pc, StageCall{ShaderId::StqFinishBatch, 7, b.gu, b.gu, b.gu, (uint32_t) (Fn / kStqBlock), (uint32_t) (2 * P)}); !r.ok) return r;
    // swiglu(gate, up) over every pair's F values at once: the gate rows then the up rows are the two halves of gu
    {
        Span gate = a.gu, up = a.gu;
        gate.count = P * Fn;
        up.offset = a.gu.offset + P * Fn;
        up.count = P * Fn;
        if (Outcome r = op_stq_swiglu(d, q, gate, up, a.hid, (int) (P * Fn), a.limit); !r.ok) return r;
    }
    // the down: the hidden rows prepared, the down rows, and the finish writing each result at its pair's row of `out`
    const PrepStage down{kStqModeDown, Fn, P, a.hid, a.qd, a.dd, b.hid, b.qd, b.dd};
    if (Outcome r = run_prep(dev, vq(q), a, b, pc, down); !r.ok) return r;
    pc.out_offset = (uint32_t) a.y.offset;
    if (Outcome r = run_stage(dev, vq(q), a, b, pc, StageCall{ShaderId::StqRowsBatch, 8, b.qd, b.dd, b.y, ceil_div(Hn, kStqRowsPerGroup), jobs}); !r.ok) return r;
    pc.v_offset = (uint32_t) a.y.offset; pc.out_offset = (uint32_t) a.out.offset;
    return run_stage(dev, vq(q), a, b, pc, StageCall{ShaderId::StqFinishBatch, 7, b.y, b.out, b.out, (uint32_t) (Hn / kStqBlock), (uint32_t) P});
}

/// A layer's STQ experts in one call: ten stages' work in seven dispatches (the gate's and the up's prep, rows and finish each one dispatch over both), each dispatch over every pair or job
/// of the layer, once a bank. See StqExpertsArgs for the tables; every stage is its own op's arithmetic to the bit.
Outcome op_stq_experts(Device& d, Queue& q, const StqExpertsArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.pairs < 0) return {false, "stq_experts: pairs must not be negative"};
    if (a.pairs == 0) return {};
    StqShape s;
    Outcome o = check_stq_args(dev, a, s);
    if (!o.ok) return o;
    StqBindings b;
    o = check_stq_tables(dev, a, s, b);
    if (o.ok) o = check_stq_scratch(dev, a, s, b);
    if (!o.ok) return o;
    BatchPush pc = stq_push(a, s);
    return run_stq_stages(d, q, a, s, b, pc);
}

}  // namespace

void fill_stq_ops(OpTable& t) {
    t.stq_experts = op_stq_experts;
    t.stq_prep = op_stq_prep;
    t.stq_rows = op_stq_rows;
    t.stq_finish = op_stq_finish;
    t.stq_swiglu = op_stq_swiglu;
}

}  // namespace basalt::backend::vulkan_detail
