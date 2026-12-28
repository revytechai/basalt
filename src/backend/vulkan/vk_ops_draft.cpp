// src/backend/vulkan/vk_ops_draft.cpp - the two ops a block drafter (DFlash 2) needs: dyn_conv2, the two-tap grouped dynamic convolution along a block's rows, and row_topk, the
// best `top` entries of each row of logits. Each op checks its arguments, then makes its dispatches; the arithmetic is in shaders/{dyn_conv2,row_topk}.comp.
#include "vk_ops_common.hpp"

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr int kTopMax = 16;

struct ConvPush { uint32_t rows, n, group, ld_dyn, x_offset, dyn_offset, base_offset, out_offset, add; };

Outcome op_dyn_conv2(Device& d, Queue& q, const DynConv2Args& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 0) return {false, "dyn_conv2: rows must not be negative"};
    if (a.rows == 0) return {};
    if (a.n <= 0 || a.group <= 0 || a.n % a.group != 0) return {false, "dyn_conv2: group (" + std::to_string(a.group) + ") must divide the width (" + std::to_string(a.n) + ")"};
    const int groups = a.n / a.group;
    if (a.ld_dyn < 2 * groups) return {false, "dyn_conv2: a dyn row is " + std::to_string(a.ld_dyn) + " floats, needs at least two per group (" + std::to_string(2 * groups) + ")"};
    const uint64_t total = (uint64_t) a.rows * a.n;
    Binding b[4];
    Outcome o = check_span(dev, "dyn_conv2", "x", a.x, total, b[0]);
    if (o.ok) o = check_span(dev, "dyn_conv2", "dyn", a.dyn, (uint64_t) (a.rows - 1) * a.ld_dyn + 2 * groups, b[1]);
    if (o.ok) o = check_span(dev, "dyn_conv2", "base", a.base, (uint64_t) 2 * a.n, b[2]);
    if (o.ok) o = check_span(dev, "dyn_conv2", "out", a.out, total, b[3]);
    if (!o.ok) return o;
    const ConvPush pc{(uint32_t) a.rows, (uint32_t) a.n, (uint32_t) a.group, (uint32_t) a.ld_dyn, (uint32_t) a.x.offset, (uint32_t) a.dyn.offset, (uint32_t) a.base.offset,
                      (uint32_t) a.out.offset, a.add ? 1u : 0u};
    return dev.dispatch(vq(q), ShaderId::DynConv2, b, 4, &pc, sizeof pc, groups_for(total), 1);
}

struct TopkPush { uint32_t stage, rows, n, top, chunks, logits_offset, scratch_offset, ids_offset, scores_offset; };

constexpr int kChunk = 4096;   // shaders/row_topk.comp

Outcome op_row_topk(Device& d, Queue& q, const RowTopkArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.top < 1 || a.top > kTopMax) return {false, "row_topk: top must be 1 to " + std::to_string(kTopMax) + ", it is " + std::to_string(a.top)};
    if (a.rows < 0 || a.n < 0) return {false, "row_topk: rows and n must not be negative"};
    if (a.rows == 0) return {};
    if (a.n == 0) return {false, "row_topk: n must be positive"};
    const uint64_t cells = (uint64_t) a.rows * a.n, listed = (uint64_t) a.rows * a.top;
    Binding b[4];
    Outcome o = check_span(dev, "row_topk", "logits", a.logits, cells, b[0]);
    if (o.ok) o = check_span(dev, "row_topk", "scratch", a.scratch, row_topk_scratch_floats(a.rows, a.n, a.top), b[1]);
    if (o.ok) o = check_span(dev, "row_topk", "ids", a.ids, listed, b[2], kI32);
    if (o.ok) o = check_span(dev, "row_topk", "scores", a.scores, listed, b[3]);
    if (!o.ok) return o;
    const uint32_t chunks = (uint32_t) ((a.n + kChunk - 1) / kChunk);
    TopkPush pc{0, (uint32_t) a.rows, (uint32_t) a.n, (uint32_t) a.top, chunks, (uint32_t) a.logits.offset, (uint32_t) a.scratch.offset, (uint32_t) a.ids.offset, (uint32_t) a.scores.offset};
    if (Outcome r = dev.dispatch(vq(q), ShaderId::RowTopk, b, 4, &pc, sizeof pc, chunks, (uint32_t) a.rows); !r.ok) return r;
    pc.stage = 1;
    dev.note_split_dispatch();
    return dev.dispatch(vq(q), ShaderId::RowTopk, b, 4, &pc, sizeof pc, 1, (uint32_t) a.rows);
}

}  // namespace

void fill_draft_ops(OpTable& t) {
    t.dyn_conv2 = op_dyn_conv2;
    t.row_topk = op_row_topk;
}

}  // namespace basalt::backend::vulkan_detail
