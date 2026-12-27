// src/backend/vulkan/vk_ops_qsa_attend.cpp - decode attention over a selection of cells of a paged cache (the split-K partials and their merge) and the
// output gate of a sparse-attention layer. The arithmetic is in shaders/qsa_attend_splitk.comp, qsa_merge.comp and qsa_gate_apply.comp; these check
// the arguments and make the dispatches. The partial multimodal rotary the layer applies to the query and key is the table-driven rope op.
#include "vk_ops_common.hpp"

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr int kMaxSharing = 16;   // query heads that share a kv head (the shader's register and shared-memory budget)
constexpr int kMaxHeadDim = 256;

struct SplitkPush {
    uint32_t n_head, n_head_kv, head_dim, page_size, cap, chunk, n_chunks, q_off, ks_off, vs_off, pt_off, sel_off, part_off;
    uint32_t k_off[kMaxKvBanks], v_off[kMaxKvBanks], pages_per_bank, total_pages;
    float scale;
};
struct MergePush { uint32_t n_head, head_dim, cap, chunk, n_chunks, sel_off, part_off, out_off; };
struct GatePush { uint32_t n_head, head_dim, attn_off, q_off, out_off; };

Outcome check_shape(const char* op, const QsaAttendArgs& a) {
    const std::string who = op;
    if (a.n_q < 1 || a.n_head < 1 || a.n_head_kv < 1 || a.cap < 1 || a.page_size < 1) return {false, who + ": n_q, n_head, n_head_kv, cap and page_size must be positive"};
    if (a.n_head % a.n_head_kv != 0 || a.n_head / a.n_head_kv > kMaxSharing)
        return {false, who + ": n_head " + std::to_string(a.n_head) + " must be a multiple of n_head_kv " + std::to_string(a.n_head_kv) + ", at most " + std::to_string(kMaxSharing) +
                           " query heads to a kv head"};
    if (a.head_dim < 64 || a.head_dim > kMaxHeadDim || a.head_dim % 64 != 0) return {false, who + ": head_dim " + std::to_string(a.head_dim) + " must be 64, 128, 192 or 256"};
    if (a.chunk != 64 && a.chunk != 128) return {false, who + ": chunk " + std::to_string(a.chunk) + " must be 64 or 128 cells"};
    if ((uint64_t) a.n_q * (uint64_t) a.n_head_kv > kMaxGroupsPerAxis || (uint64_t) a.n_q > kMaxGroupsPerAxis) return {false, who + ": too many query rows for one dispatch"};
    return {};
}

/// The pools of the cache as spans (one each, or the banks) and what the shader needs of them.
struct SplitkPools {
    std::vector<Span> ks, vs;
    uint32_t pages_per_bank = UINT32_MAX;
    uint64_t total_values = 0;
};

Outcome splitk_pools(const QsaAttendArgs& a, uint64_t page_vals, SplitkPools& out) {
    if (a.banks != nullptr) {
        const Outcome o = check_banks("qsa_attend_splitk", *a.banks, page_vals);
        if (!o.ok) return o;
        out.ks = a.banks->k;
        out.vs = a.banks->v;
        out.pages_per_bank = (uint32_t) a.banks->pages_per_bank;
        for (const Span& s : out.ks) out.total_values += s.count;
        return {};
    }
    out.ks = {a.k};
    out.vs = {a.v};
    out.total_values = a.k.count;
    if (a.k.count == 0 || a.k.count % page_vals != 0 || a.v.count != a.k.count)
        return {false, "qsa_attend_splitk: the pools must hold whole pages of " + std::to_string(page_vals) + " values (k " + std::to_string(a.k.count) + ", v " + std::to_string(a.v.count) + ")"};
    return {};
}

/// Bindings 1..8 (the k and v pools, bank by bank) and 9, 10 (the int8 scales): the shader always has four k and four v bindings, the unused ones are bank 0 again.
Outcome splitk_bind_pools(VulkanDevice& dev, const QsaAttendArgs& a, const SplitkPools& pl, Binding* b) {
    Outcome o;
    for (size_t i = 0; i < pl.ks.size() && o.ok; ++i) {
        const std::string tag = a.banks != nullptr ? " (bank " + std::to_string(i) + ")" : "";
        if (a.int8) {
            if (pl.ks[i].dtype != Dtype::U8 || pl.vs[i].dtype != Dtype::U8) o = {false, "qsa_attend_splitk: an int8 cache's k and v are u8 spans of codes"};
            if (o.ok) o = check_bytes(dev, "qsa_attend_splitk", ("k" + tag).c_str(), pl.ks[i], pl.ks[i].count, b[1 + i]);
            if (o.ok) o = check_bytes(dev, "qsa_attend_splitk", ("v" + tag).c_str(), pl.vs[i], pl.vs[i].count, b[5 + i]);
        } else {
            o = check_span(dev, "qsa_attend_splitk", ("k" + tag).c_str(), pl.ks[i], pl.ks[i].count, b[1 + i], kF16);
            if (o.ok) o = check_span(dev, "qsa_attend_splitk", ("v" + tag).c_str(), pl.vs[i], pl.vs[i].count, b[5 + i], kF16);
        }
    }
    if (!o.ok) return o;
    for (size_t i = pl.ks.size(); i < (size_t) kMaxKvBanks; ++i) { b[1 + i] = b[1]; b[5 + i] = b[5]; }   // never read: no page is in a bank that is not there
    if (!a.int8) {
        b[9] = b[1];   // the scale bindings are never read by the f16 form
        b[10] = b[5];
        return {};
    }
    o = check_span(dev, "qsa_attend_splitk", "k_scale", a.k_scale, pl.total_values / 64, b[9], kF16);
    if (o.ok) o = check_span(dev, "qsa_attend_splitk", "v_scale", a.v_scale, pl.total_values / 64, b[10], kF16);
    return o;
}

SplitkPush splitk_push(const QsaAttendArgs& a, const SplitkPools& pl, uint64_t page_vals) {
    SplitkPush pc{};
    pc.n_head = (uint32_t) a.n_head; pc.n_head_kv = (uint32_t) a.n_head_kv; pc.head_dim = (uint32_t) a.head_dim; pc.page_size = (uint32_t) a.page_size;
    pc.cap = (uint32_t) a.cap; pc.chunk = (uint32_t) a.chunk; pc.n_chunks = (uint32_t) qsa_attend_chunks(a.cap, a.chunk); pc.q_off = (uint32_t) a.q.offset;
    pc.ks_off = (uint32_t) a.k_scale.offset; pc.vs_off = (uint32_t) a.v_scale.offset; pc.pt_off = (uint32_t) a.page_table.offset; pc.sel_off = (uint32_t) a.sel.offset;
    pc.part_off = (uint32_t) a.partials.offset;
    for (size_t i = 0; i < (size_t) kMaxKvBanks; ++i) {
        pc.k_off[i] = (uint32_t) pl.ks[std::min(i, pl.ks.size() - 1)].offset;
        pc.v_off[i] = (uint32_t) pl.vs[std::min(i, pl.vs.size() - 1)].offset;
    }
    pc.pages_per_bank = pl.pages_per_bank;
    pc.total_pages = (uint32_t) std::min<uint64_t>(pl.total_values / page_vals, UINT32_MAX);
    pc.scale = a.scale;
    return pc;
}

/// The arguments checked and the partials' one dispatch, by the shader of the pools' form: `f16` or `q8` (the same bindings and push constants).
Outcome attend_splitk(Device& d, Queue& q, const QsaAttendArgs& a, ShaderId f16, ShaderId q8) {
    VulkanDevice& dev = vk(d);
    Outcome o = check_shape("qsa_attend_splitk", a);
    if (!o.ok) return o;
    const uint64_t hd = (uint64_t) a.head_dim, page_vals = (uint64_t) a.n_head_kv * (uint64_t) a.page_size * hd;
    SplitkPools pl;
    o = splitk_pools(a, page_vals, pl);
    if (!o.ok) return o;
    Binding b[14];
    o = check_span(dev, "qsa_attend_splitk", "q", a.q, (uint64_t) a.n_q * a.n_head * hd, b[0]);
    if (o.ok) o = splitk_bind_pools(dev, a, pl, b);
    if (o.ok) o = check_span(dev, "qsa_attend_splitk", "page_table", a.page_table, 1, b[11], kI32);
    if (o.ok) o = check_span(dev, "qsa_attend_splitk", "sel", a.sel, (uint64_t) a.n_q * (1 + (uint64_t) a.cap), b[12], kI32);
    const uint64_t need = qsa_attend_scratch_floats(a.n_q, a.cap, a.chunk, a.n_head, a.head_dim);
    if (o.ok) o = check_span(dev, "qsa_attend_splitk", "partials", a.partials, need, b[13]);
    if (!o.ok) return o;
    const SplitkPush pc = splitk_push(a, pl, page_vals);
    return dev.dispatch(vq(q), a.int8 ? q8 : f16, b, 14, &pc, sizeof pc, (uint32_t) pc.n_chunks, (uint32_t) a.n_q * (uint32_t) a.n_head_kv);
}

Outcome op_qsa_attend_splitk(Device& d, Queue& q, const QsaAttendArgs& a) {
    if (vk(d).kernel_plan().attend_lanes) return qsa_attend_splitk_lanes(d, q, a);   // KernelChoices::attend_lanes (selected only where the device takes the workgroup)
    return attend_splitk(d, q, a, ShaderId::QsaAttendF16, ShaderId::QsaAttendQ8);
}

Outcome op_qsa_merge(Device& d, Queue& q, const QsaAttendArgs& a) {
    VulkanDevice& dev = vk(d);
    Outcome o = check_shape("qsa_merge", a);
    if (!o.ok) return o;
    Binding b[3];
    o = check_span(dev, "qsa_merge", "sel", a.sel, (uint64_t) a.n_q * (1 + (uint64_t) a.cap), b[0], kI32);
    if (o.ok) o = check_span(dev, "qsa_merge", "partials", a.partials, qsa_attend_scratch_floats(a.n_q, a.cap, a.chunk, a.n_head, a.head_dim), b[1]);
    if (o.ok) o = check_span(dev, "qsa_merge", "out", a.out, (uint64_t) a.n_q * a.n_head * a.head_dim, b[2]);
    if (!o.ok) return o;
    const MergePush pc{(uint32_t) a.n_head, (uint32_t) a.head_dim, (uint32_t) a.cap, (uint32_t) a.chunk, (uint32_t) qsa_attend_chunks(a.cap, a.chunk),
                       (uint32_t) a.sel.offset, (uint32_t) a.partials.offset, (uint32_t) a.out.offset};
    return dev.dispatch(vq(q), ShaderId::QsaMerge, b, 3, &pc, sizeof pc, (uint32_t) a.n_head, (uint32_t) a.n_q);
}

Outcome op_qsa_gate_apply(Device& d, Queue& q, Span attn, Span q_full, Span out, int n_head, int head_dim) {
    VulkanDevice& dev = vk(d);
    if (n_head < 0 || head_dim <= 0) return {false, "qsa_gate_apply: n_head must not be negative and head_dim must be positive"};
    const uint64_t n = (uint64_t) n_head * head_dim;
    Binding b[3];
    Outcome o = check_span(dev, "qsa_gate_apply", "attn", attn, n, b[0]);
    if (o.ok) o = check_span(dev, "qsa_gate_apply", "q_full", q_full, 2 * n, b[1]);
    if (o.ok) o = check_span(dev, "qsa_gate_apply", "out", out, n, b[2]);
    if (!o.ok) return o;
    if (n == 0) return {};
    const GatePush pc{(uint32_t) n_head, (uint32_t) head_dim, (uint32_t) attn.offset, (uint32_t) q_full.offset, (uint32_t) out.offset};
    return dev.dispatch(vq(q), ShaderId::QsaGateApply, b, 3, &pc, sizeof pc, groups_for(n), 1);
}

}  // namespace

std::string qsa_attend_lanes_refusal(const VulkanDevice& dev) {
    constexpr uint32_t kLanes = 512, kShared = 31744;   // qsa_attend_lanes.comp's workgroup and its shared arrays
    const VulkanDevice::WorkgroupLimits l = dev.workgroup_limits();
    if (l.invocations >= kLanes && l.size_x >= kLanes && l.shared_bytes >= kShared) return "";
    return "qsa_attend_splitk_lanes needs workgroups of " + std::to_string(kLanes) + " invocations and " + std::to_string(kShared) + " bytes of shared memory; the device allows " +
           std::to_string(std::min(l.invocations, l.size_x)) + " and " + std::to_string(l.shared_bytes);
}

Outcome qsa_attend_splitk_lanes(Device& d, Queue& q, const QsaAttendArgs& a) {
    const std::string why = qsa_attend_lanes_refusal(vk(d));
    if (!why.empty()) return {false, why};
    return attend_splitk(d, q, a, ShaderId::QsaAttendLanesF16, ShaderId::QsaAttendLanesQ8);
}

void fill_qsa_attend_ops(OpTable& t) {
    t.qsa_attend_splitk = op_qsa_attend_splitk;
    t.qsa_merge = op_qsa_merge;
    t.qsa_gate_apply = op_qsa_gate_apply;
}

}  // namespace basalt::backend::vulkan_detail
