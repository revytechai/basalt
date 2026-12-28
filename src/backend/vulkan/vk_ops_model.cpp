// src/backend/vulkan/vk_ops_model.cpp - the ops a decoder step needs beyond the first eight: rotary embedding, the f16 KV cache
// write, causal grouped-query attention, the Q8_0 matvec (plain and integer-dot), the embedding gather, the residual add fused
// with a norm, swiglu and argmax. Each checks its arguments, then makes its dispatches.
#include "vk_ops_common.hpp"

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr int kMaxAttentionRows = 16;
constexpr int kSamplerNarrowMax = 64;   // the longest top_k list the sampler keeps
constexpr uint64_t kScratchAlign = 256;   // the largest minStorageBufferOffsetAlignment a device may report

struct RopePush { uint32_t rows, n_heads, head_dim, n_rot, x_offset, table_offset, pos_offset, neox, table_rows; };
struct KvWritePush { uint32_t rows, row_elems, in_offset, cache_offset_words, pos_offset, cache_rows; };
struct AttentionPush { uint32_t rows, n_head, n_kv, head_dim, q_offset, k_offset, v_offset, pos_offset, o_offset, cache_rows; float scale; };
struct MatvecQ8Push { uint32_t k, rows, w_byte_offset, x_offset, y_offset; };
struct QuantizePush { uint32_t blocks, x_offset; };
struct EmbedPush { uint32_t n_ids, dim, table_rows, table_offset, ids_offset, out_offset, row_begin, row_end, first_window; };
struct AddNormPush { uint32_t n, rows, x_offset, y_offset, w_offset, s_offset, o_offset; float eps; };
struct SwigluPush { uint32_t count, gate_offset, up_offset, out_offset; };
struct ArgmaxPush { uint32_t n, x_offset, out_offset; };
struct ArgmaxPartPush { uint32_t n, x_offset, parts; };
struct ArgmaxMergePush { uint32_t parts, out_offset; };
struct SamplePush {
    uint32_t n_vocab, rows, window, history_offset, logits_offset, out_offset, work_stride, top_k, min_keep, wide;
    float repeat_penalty, freq_penalty, present_penalty, top_p, min_p, temperature;
    uint32_t seed_lo, seed_hi, counter_lo, counter_hi;
    float top_a, tfs_z, typical_p, xtc_prob, xtc_thresh, dyna_low, dyna_high, dyna_exp, smooth_factor, smooth_curve;
};

Outcome op_rope(Device& d, Queue& q, const RopeArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 0 || a.n_heads <= 0 || a.head_dim <= 0 || a.n_rot <= 0 || (a.n_rot & 1) != 0 || a.n_rot > a.head_dim)
        return {false, "rope: n_rot must be even and within head_dim, and the counts positive"};
    Binding b[3];
    Outcome o = check_span(dev, "rope", "x", a.x, (uint64_t) a.rows * a.n_heads * a.head_dim, b[0]);
    if (o.ok) o = check_span(dev, "rope", "table", a.table, a.table.count / a.n_rot * a.n_rot, b[1]);
    if (o.ok) o = check_span(dev, "rope", "positions", a.positions, (uint64_t) a.rows, b[2], kI32);
    if (!o.ok) return o;
    if (a.rows == 0) return {};
    const RopePush pc{(uint32_t) a.rows, (uint32_t) a.n_heads, (uint32_t) a.head_dim, (uint32_t) a.n_rot, (uint32_t) a.x.offset, (uint32_t) a.table.offset,
                      (uint32_t) a.positions.offset, a.neox ? 1u : 0u, (uint32_t) (a.table.count / a.n_rot)};
    return dev.dispatch(vq(q), ShaderId::Rope, b, 3, &pc, sizeof pc, groups_for((uint64_t) a.rows * a.n_heads * (a.n_rot / 2)), 1);
}

Outcome op_kv_write(Device& d, Queue& q, Span in, Span cache, Span positions, int rows, int row_elems) {
    VulkanDevice& dev = vk(d);
    if (rows < 0 || row_elems <= 0 || (row_elems & 1) != 0) return {false, "kv_write: row_elems must be even and positive (the cache is written in pairs)"};
    if (cache.offset & 1) return {false, "kv_write: the cache span must start at an even element"};
    Binding b[3];
    Outcome o = check_span(dev, "kv_write", "in", in, (uint64_t) rows * row_elems, b[0]);
    if (o.ok) o = check_span(dev, "kv_write", "cache", cache, cache.count, b[1], kF16);
    if (o.ok) o = check_span(dev, "kv_write", "positions", positions, (uint64_t) rows, b[2], kI32);
    if (!o.ok) return o;
    if (rows == 0) return {};
    const KvWritePush pc{(uint32_t) rows, (uint32_t) row_elems, (uint32_t) in.offset, (uint32_t) (cache.offset / 2), (uint32_t) positions.offset,
                         (uint32_t) (cache.count / row_elems)};
    return dev.dispatch(vq(q), ShaderId::KvWrite, b, 3, &pc, sizeof pc, groups_for((uint64_t) rows * (row_elems / 2)), 1);
}

Outcome op_attention(Device& d, Queue& q, const AttentionArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 0 || a.rows > kMaxAttentionRows) return {false, "attention: 1 to 16 query rows per call"};
    if (a.head_dim != 64 && a.head_dim != 128 && a.head_dim != 256) return {false, "attention: head_dim must be 64, 128 or 256"};
    if (a.n_kv <= 0 || a.n_head <= 0 || a.n_head % a.n_kv != 0) return {false, "attention: n_head must be a positive multiple of n_kv"};
    const uint64_t q_elems = (uint64_t) a.rows * a.n_head * a.head_dim, kv_row = (uint64_t) a.n_kv * a.head_dim;
    Binding b[5];
    Outcome o = check_span(dev, "attention", "q", a.q, q_elems, b[0]);
    if (o.ok) o = check_span(dev, "attention", "k cache", a.k_cache, a.k_cache.count, b[1], kF16);
    if (o.ok) o = check_span(dev, "attention", "v cache", a.v_cache, a.v_cache.count, b[2], kF16);
    if (o.ok) o = check_span(dev, "attention", "positions", a.positions, (uint64_t) a.rows, b[3], kI32);
    if (o.ok) o = check_span(dev, "attention", "out", a.out, q_elems, b[4]);
    if (!o.ok) return o;
    if (a.rows == 0) return {};
    if (a.k_cache.count / kv_row != a.v_cache.count / kv_row) return {false, "attention: the K and V caches hold different numbers of positions"};
    const AttentionPush pc{(uint32_t) a.rows, (uint32_t) a.n_head, (uint32_t) a.n_kv, (uint32_t) a.head_dim, (uint32_t) a.q.offset, (uint32_t) a.k_cache.offset,
                           (uint32_t) a.v_cache.offset, (uint32_t) a.positions.offset, (uint32_t) a.out.offset, (uint32_t) (a.k_cache.count / kv_row), a.scale};
    uint32_t gx = 0, gy = 0;
    row_groups((uint64_t) a.rows * a.n_head, gx, gy);
    return dev.dispatch(vq(q), ShaderId::Attention, b, 5, &pc, sizeof pc, gx, gy);
}

Outcome op_matvec_q8_0(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K) {
    VulkanDevice& dev = vk(d);
    if (rows < 0 || K <= 0 || K % 32 != 0) return {false, "matvec_q8_0: K must be a positive multiple of 32 (the Q8_0 block)"};
    if (w.dtype != Dtype::Q8_0) return {false, std::string("matvec_q8_0: w is ") + dtype_name(w.dtype) + ", not q8_0"};
    Rows wr;
    Binding b[4], xb, yb;
    Outcome o = plan_rows(dev, "matvec_q8_0", "w", w, (uint64_t) rows, (uint64_t) K, wr, kQ8);
    if (o.ok) o = check_span(dev, "matvec_q8_0", "x", x, (uint64_t) K, xb);
    if (o.ok) o = check_span(dev, "matvec_q8_0", "y", y, (uint64_t) rows, yb);
    if (!o.ok) return o;
    if (rows == 0) return {};
    const bool dot = dev.has_int8_dot();
    const uint64_t blocks = (uint64_t) K / 32;
    Binding scales, qs;
    if (dot) {   // the activations to Q8_0 blocks first, in the device's scratch buffer: the scales, then the packed quants
        const uint64_t scale_bytes = align_up(blocks * sizeof(float), kScratchAlign), qs_bytes = blocks * 32;
        Buffer scratch;
        if (!(o = dev.scratch_buffer(scale_bytes + qs_bytes, scratch)).ok) return {false, "matvec_q8_0: " + o.why};
        Binding whole;
        if (!(o = dev.binding_of(scratch, whole)).ok) return o;
        scales = {whole.id, whole.buffer, whole.offset, blocks * sizeof(float)};
        qs = {whole.id, whole.buffer, whole.offset + scale_bytes, qs_bytes};
        const Binding qb[3] = {xb, scales, qs};
        const QuantizePush qp{(uint32_t) blocks, (uint32_t) x.offset};
        if (!(o = dev.dispatch(vq(q), ShaderId::QuantizeAct, qb, 3, &qp, sizeof qp, groups_for(blocks), 1)).ok) return o;
    }
    for (uint64_t r0 = 0; r0 < (uint64_t) rows; r0 += wr.rows_per_window) {
        const uint64_t n = std::min<uint64_t>(wr.rows_per_window, (uint64_t) rows - r0);
        Window win;
        if (!(o = window_of(dev, wr, r0, n, win)).ok) return {false, "matvec_q8_0: " + o.why};
        uint32_t gx = 0, gy = 0;
        row_groups(n, gx, gy);
        if (r0 != 0) dev.note_split_dispatch();
        if (dot) {
            b[0] = win.b; b[1] = scales; b[2] = qs; b[3] = yb;
            const MatvecQ8Push pc{(uint32_t) K, (uint32_t) n, (uint32_t) win.delta, 0u, (uint32_t) (y.offset + r0)};
            if (!(o = dev.dispatch(vq(q), ShaderId::MatvecQ8Dot, b, 4, &pc, sizeof pc, gx, gy)).ok) return o;
        } else {
            b[0] = win.b; b[1] = xb; b[2] = yb;
            const MatvecQ8Push pc{(uint32_t) K, (uint32_t) n, (uint32_t) win.delta, (uint32_t) x.offset, (uint32_t) (y.offset + r0)};
            if (!(o = dev.dispatch(vq(q), ShaderId::MatvecQ8, b, 3, &pc, sizeof pc, gx, gy)).ok) return o;
        }
    }
    return {};
}

Outcome op_embed_gather(Device& d, Queue& q, Span table, Span ids, Span out, int n_ids, int dim) {
    VulkanDevice& dev = vk(d);
    if (n_ids < 0 || dim <= 0) return {false, "embed_gather: n_ids must not be negative and dim must be positive"};
    if (table.dtype == Dtype::Q8_0 && dim % 32 != 0) return {false, "embed_gather: a Q8_0 table needs dim a multiple of 32"};
    if (table.dtype != Dtype::F16 && table.dtype != Dtype::Q8_0) return {false, std::string("embed_gather: the table is ") + dtype_name(table.dtype) + ", not f16 or q8_0"};
    Rows tr;
    Binding b[3];
    const uint64_t table_rows = table.count / (uint64_t) dim;
    Outcome o = plan_rows(dev, "embed_gather", "table", table, table_rows, (uint64_t) dim, tr, kF16 | kQ8);
    if (o.ok) o = check_span(dev, "embed_gather", "ids", ids, (uint64_t) n_ids, b[1], kI32);
    if (o.ok) o = check_span(dev, "embed_gather", "out", out, (uint64_t) n_ids * dim, b[2]);
    if (!o.ok) return o;
    if (table_rows == 0) return {false, "embed_gather: the table holds no row"};
    if (n_ids == 0) return {};
    // one dispatch per window of whole rows of the table (one when it fits a binding)
    for (uint64_t r0 = 0; r0 < table_rows; r0 += tr.rows_per_window) {
        const uint64_t n = std::min<uint64_t>(tr.rows_per_window, table_rows - r0);
        Window win;
        if (!(o = window_of(dev, tr, r0, n, win)).ok) return {false, "embed_gather: " + o.why};
        b[0] = win.b;
        const EmbedPush pc{(uint32_t) n_ids, (uint32_t) dim, (uint32_t) table_rows, (uint32_t) win.delta, (uint32_t) ids.offset, (uint32_t) out.offset,
                           (uint32_t) r0, (uint32_t) (r0 + n), r0 == 0 ? 1u : 0u};
        if (r0 != 0) dev.note_split_dispatch();
        if (!(o = dev.dispatch(vq(q), table.dtype == Dtype::Q8_0 ? ShaderId::EmbedQ8 : ShaderId::EmbedF16, b, 3, &pc, sizeof pc, groups_for((uint64_t) n_ids * dim), 1)).ok) return o;
    }
    return {};
}

Outcome op_add_rms_norm(Device& d, Queue& q, const AddRmsNormArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 0 || a.n <= 0) return {false, "add_rms_norm: rows and n must be positive"};
    const uint64_t total = (uint64_t) a.rows * a.n;
    Binding b[5];
    Outcome o = check_span(dev, "add_rms_norm", "x", a.x, total, b[0]);
    if (o.ok) o = check_span(dev, "add_rms_norm", "y", a.y, total, b[1]);
    if (o.ok) o = check_span(dev, "add_rms_norm", "w", a.w, (uint64_t) a.n, b[2]);
    if (o.ok) o = check_span(dev, "add_rms_norm", "sum", a.sum, total, b[3]);
    if (o.ok) o = check_span(dev, "add_rms_norm", "out", a.out, total, b[4]);
    if (!o.ok) return o;
    if (a.rows == 0) return {};
    const AddNormPush pc{(uint32_t) a.n, (uint32_t) a.rows, (uint32_t) a.x.offset, (uint32_t) a.y.offset, (uint32_t) a.w.offset, (uint32_t) a.sum.offset,
                         (uint32_t) a.out.offset, a.eps};
    uint32_t gx = 0, gy = 0;
    row_groups((uint64_t) a.rows, gx, gy);
    return dev.dispatch(vq(q), ShaderId::AddRmsNorm, b, 5, &pc, sizeof pc, gx, gy);
}

Outcome op_swiglu(Device& d, Queue& q, Span gate, Span up, Span out, int n) {
    VulkanDevice& dev = vk(d);
    if (n < 0) return {false, "swiglu: n must not be negative"};
    Binding b[3];
    const Outcome o = check_swiglu_spans(dev, "swiglu", gate, up, out, (uint64_t) n, b);
    if (!o.ok) return o;
    if (n == 0) return {};
    const SwigluPush pc{(uint32_t) n, (uint32_t) gate.offset, (uint32_t) up.offset, (uint32_t) out.offset};
    return dev.dispatch(vq(q), ShaderId::Swiglu, b, 3, &pc, sizeof pc, groups_for((uint64_t) n), 1);
}

Outcome op_argmax(Device& d, Queue& q, Span x, Span out, int n) {
    VulkanDevice& dev = vk(d);
    if (n <= 0) return {false, "argmax: n must be positive"};
    Binding b[2];
    Outcome o = check_span(dev, "argmax", "x", x, (uint64_t) n, b[0]);
    if (o.ok) o = check_span(dev, "argmax", "out", out, 1, b[1], kI32);
    if (!o.ok) return o;
    const ArgmaxPush pc{(uint32_t) n, (uint32_t) x.offset, (uint32_t) out.offset};
    constexpr uint32_t kParts = 128;   // argmax_part.comp's workgroups, argmax_merge.comp's invocations
    if (dev.kernel_plan().argmax_split && n > (int) (kParts * 256)) {   // KernelChoices::argmax_split: a long row in two stages (a short one is one workgroup's work)
        Buffer part;
        o = dev.scratch_buffer(kParts * 2 * 4, part);
        if (!o.ok) return o;
        Binding pb;
        o = dev.binding_of(part, pb);
        if (!o.ok) return o;
        const Binding b1[2] = {b[0], pb};
        const ArgmaxPartPush p1{(uint32_t) n, (uint32_t) x.offset, kParts};
        o = dev.dispatch(vq(q), ShaderId::ArgmaxPart, b1, 2, &p1, sizeof p1, kParts, 1);
        if (!o.ok) return o;
        const Binding b2[2] = {pb, b[1]};
        const ArgmaxMergePush p2{kParts, (uint32_t) out.offset};
        return dev.dispatch(vq(q), ShaderId::ArgmaxMerge, b2, 2, &p2, sizeof p2, 1, 1);
    }
    return dev.dispatch(vq(q), ShaderId::Argmax, b, 2, &pc, sizeof pc, 1, 1);
}

// the narrow path keeps a list of 1 to 64; no top_k, or one above 64, sorts the whole row and has only top_p, min_p and the temperature
bool sampler_wide(const SamplerParams& sp) { return sp.top_k < 1 || sp.top_k > kSamplerNarrowMax; }

// the samplers that live in the narrow path only: top_a, tfs, typical, xtc, dynamic temperature, smoothing
bool sampler_has_tails(const SamplerParams& sp) {
    return sp.top_a > 0.0f || (sp.tfs_z > 0.0f && sp.tfs_z < 1.0f) || (sp.typical_p > 0.0f && sp.typical_p < 1.0f) || sp.xtc_prob > 0.0f || sp.dyna_low != sp.dyna_high ||
           sp.smooth_factor > 0.0f;
}

// the working copy of each row (the row itself, or on the wide path the sort's four arrays, keys and ids twice) as a binding capped at maxStorageBufferRange
Outcome sample_work(VulkanDevice& dev, uint64_t rows, uint64_t stride, Binding& work) {
    Buffer scratch;
    const uint64_t work_bytes = rows * stride * sizeof(float);
    Outcome o = dev.scratch_buffer(work_bytes, scratch);
    if (!o.ok) return {false, "sample: " + o.why};
    if (!(o = dev.binding_of(scratch, work)).ok) return o;
    if (work.range > dev.limits().maxStorageBufferRange) work.range = dev.limits().maxStorageBufferRange;
    if (work_bytes > work.range) return {false, "sample: the working copy of the rows is above maxStorageBufferRange; sample fewer rows at a time"};
    return {};
}

Outcome op_sample(Device& d, Queue& q, const SampleArgs& a) {
    VulkanDevice& dev = vk(d);
    const SamplerParams& sp = a.params;
    if (a.rows < 0 || a.n_vocab <= 0 || a.n_history < 0) return {false, "sample: rows and n_vocab must be positive and n_history not negative"};
    const bool wide = sampler_wide(sp);
    if (sp.temperature > 0.0f && wide && sampler_has_tails(sp))
        return {false, "sample: top_a, tfs, typical, xtc, dynamic temperature and smoothing need top_k 1 to 64 (the narrow path)"};
    Binding b[4];
    Outcome o = check_span(dev, "sample", "logits", a.logits, (uint64_t) a.rows * a.n_vocab, b[0]);
    // the history window the penalties count in; with no window the binding is a placeholder the shader never reads
    const int window = sp.penalty_last_n > 0 ? std::min(sp.penalty_last_n, a.n_history) : 0;
    if (o.ok && window > 0) o = check_span(dev, "sample", "history", a.history, (uint64_t) a.n_history, b[1], kI32);
    else if (o.ok) b[1] = b[0];
    if (o.ok) o = check_span(dev, "sample", "out", a.out, (uint64_t) a.rows, b[2], kI32);
    if (!o.ok) return o;
    if (a.rows == 0) return {};
    const uint64_t stride = (uint64_t) a.n_vocab * (wide ? 4 : 1);
    if (!(o = sample_work(dev, (uint64_t) a.rows, stride, b[3])).ok) return o;
    const SamplePush pc{(uint32_t) a.n_vocab, (uint32_t) a.rows, (uint32_t) window, (uint32_t) (a.history.offset + (uint64_t) (a.n_history - window)), (uint32_t) a.logits.offset,
                        (uint32_t) a.out.offset, (uint32_t) stride, (uint32_t) std::max(sp.top_k, 0), (uint32_t) std::max(sp.min_keep, 0), wide ? 1u : 0u,
                        sp.penalty_repeat, sp.penalty_freq, sp.penalty_present, sp.top_p, sp.min_p, sp.temperature, (uint32_t) sp.seed, (uint32_t) (sp.seed >> 32),
                        (uint32_t) sp.counter, (uint32_t) (sp.counter >> 32), sp.top_a, sp.tfs_z, sp.typical_p, sp.xtc_prob, sp.xtc_thresh, sp.dyna_low,
                        sp.dyna_high, sp.dyna_exp, sp.smooth_factor, sp.smooth_curve};
    uint32_t gx = 0, gy = 0;
    row_groups((uint64_t) a.rows, gx, gy);
    return dev.dispatch(vq(q), ShaderId::Sample, b, 4, &pc, sizeof pc, gx, gy);
}

}  // namespace

void fill_model_ops(OpTable& t) {
    t.rope = op_rope;
    t.kv_write = op_kv_write;
    t.attention = op_attention;
    t.matvec_q8_0 = op_matvec_q8_0;
    t.embed_gather = op_embed_gather;
    t.add_rms_norm = op_add_rms_norm;
    t.swiglu = op_swiglu;
    t.argmax = op_argmax;
    t.sample = op_sample;
}

}  // namespace basalt::backend::vulkan_detail
