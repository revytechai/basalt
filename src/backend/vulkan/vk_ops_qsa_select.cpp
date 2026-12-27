// src/backend/vulkan/vk_ops_qsa_select.cpp - the sparse-attention layer's cache and block selection: the paged K and V append (FP16 and int8 pools), the indexer's
// key append and pooling, the block scores and the radix select. Each checks its arguments, then makes one dispatch; the arithmetic is in shaders/qsa_*.comp.
// Nothing here names a model: the geometry is every call's arguments.
#include "vk_ops_common.hpp"

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr int kMaxIdxDim = 256;       // one invocation a key dimension (the shader's workgroup)
constexpr int kQ8Group = 64;          // values to an int8 KV scale

struct KvPush {
    uint32_t rows, heads, head_dim, page_size, table_count, k_offset, v_offset, k_count, v_count, ks_offset, vs_offset, ks_count, vs_count, table_offset, pos_offset,
        kcur_offset, vcur_offset, page_base, page_end;   // the pages [page_base, page_end) of the whole pool are this call's pool span
};
struct IdxPush {
    uint32_t rows, idx_dim, idx_block, n_rot, max_cells, pos_base, raw_offset, pos_offset, gamma_offset, tail_offset, dead_offset, pooled_offset, bp_offset, rope_offset;
    float eps;
};
struct ScoresPush { uint32_t nq, max_blocks, stride, heads, idx_dim, idx_block, pooled_offset, dead_offset, q_offset, steps_offset, scores_offset; };
struct TopkPush { uint32_t nq, max_blocks, ids_stride, idx_block, scores_offset, steps_offset, ids_offset, counts_offset, counts_stride; };

// the page table, the positions and the rows of K and V of a kv_append, in bindings b[0..3]
Outcome check_kv_rows(VulkanDevice& dev, const KvAppendArgs& a, Binding* b) {
    const uint64_t R = (uint64_t) a.rows, row_vals = (uint64_t) a.n_head_kv * a.head_dim;
    Outcome o = check_span(dev, "kv_append", "page_table", a.page_table, a.page_table.count, b[0], kI32);
    if (o.ok) o = check_span(dev, "kv_append", "pos", a.pos, R, b[1], kI32);
    if (o.ok) o = check_span(dev, "kv_append", "kcur", a.kcur, R * row_vals, b[2]);
    if (o.ok) o = check_span(dev, "kv_append", "vcur", a.vcur, R * row_vals, b[3]);
    return o;
}

// The spans of one kv_append dispatch, int8 pools: the pool spans are bytes and start on a multiple of 4
Outcome check_kv_q8(VulkanDevice& dev, const KvAppendArgs& a, Binding* b) {
    Outcome o = check_bytes(dev, "kv_append", "k_pool", a.k_pool, a.k_pool.count, b[0]);
    if (o.ok && (a.k_pool.offset % 4 != 0 || a.v_pool.offset % 4 != 0)) o = {false, "kv_append: an int8 pool span must start on a multiple of 4 bytes"};
    if (o.ok) o = check_bytes(dev, "kv_append", "v_pool", a.v_pool, a.v_pool.count, b[1]);
    if (o.ok) o = check_span(dev, "kv_append", "k_scale", a.k_scale, a.k_scale.count, b[2], kF16);
    if (o.ok) o = check_span(dev, "kv_append", "v_scale", a.v_scale, a.v_scale.count, b[3], kF16);
    return o.ok ? check_kv_rows(dev, a, b + 4) : o;
}

// The same for the fp16 pools: pool spans start on an even element
Outcome check_kv_f16(VulkanDevice& dev, const KvAppendArgs& a, Binding* b) {
    Outcome o = check_span(dev, "kv_append", "k_pool", a.k_pool, a.k_pool.count, b[0], kF16);
    if (o.ok && (a.k_pool.offset % 2 != 0 || a.v_pool.offset % 2 != 0)) o = {false, "kv_append: a pool span must start on an even element (the cache is written in pairs)"};
    if (o.ok) o = check_span(dev, "kv_append", "v_pool", a.v_pool, a.v_pool.count, b[1], kF16);
    return o.ok ? check_kv_rows(dev, a, b + 2) : o;
}

// The geometry checks shared by one pool and every bank: `a` carries the pool spans of the call (a bank's, or the whole pool's) and `page_base`, `page_end` the page range they hold
Outcome kv_append_one(VulkanDevice& dev, Queue& q, const KvAppendArgs& a, bool q8, uint32_t page_base, uint32_t page_end) {
    const uint64_t R = (uint64_t) a.rows;
    Binding b[8];
    const Outcome o = q8 ? check_kv_q8(dev, a, b) : check_kv_f16(dev, a, b);
    if (!o.ok) return o;
    const KvPush pc{(uint32_t) a.rows, (uint32_t) a.n_head_kv, (uint32_t) a.head_dim, (uint32_t) a.page_size, (uint32_t) a.page_table.count, (uint32_t) a.k_pool.offset,
                    (uint32_t) a.v_pool.offset, (uint32_t) (a.k_pool.offset + a.k_pool.count), (uint32_t) (a.v_pool.offset + a.v_pool.count), (uint32_t) a.k_scale.offset,
                    (uint32_t) a.v_scale.offset, (uint32_t) (a.k_scale.offset + a.k_scale.count), (uint32_t) (a.v_scale.offset + a.v_scale.count), (uint32_t) a.page_table.offset,
                    (uint32_t) a.pos.offset, (uint32_t) a.kcur.offset, (uint32_t) a.vcur.offset, page_base, page_end};
    if (q8) {
        uint32_t gx = 0, gy = 0;
        row_groups(R * 2 * (uint64_t) a.n_head_kv, gx, gy);
        return dev.dispatch(vq(q), ShaderId::QsaKvAppendQ8, b, 8, &pc, sizeof pc, gx, gy);
    }
    return dev.dispatch(vq(q), ShaderId::QsaKvAppendF16, b, 6, &pc, sizeof pc, groups_for(R * 2 * (uint64_t) a.n_head_kv * (uint64_t) (a.head_dim / 2)), 1);
}

Outcome kv_append_window(Device& d, Queue& q, const KvAppendArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.rows < 1 || a.rows > kMaxDispatchRows) return {false, "kv_append: rows must be 1 to " + std::to_string(kMaxDispatchRows)};
    if (a.n_head_kv < 1 || a.page_size < 1) return {false, "kv_append: n_head_kv and page_size must be positive"};
    const bool q8 = a.k_scale.count != 0 || a.v_scale.count != 0;
    if (q8 && (a.k_scale.count == 0 || a.v_scale.count == 0)) return {false, "kv_append: an int8 pool needs both k_scale and v_scale"};
    if (a.head_dim < 2 || a.head_dim % 2 != 0) return {false, "kv_append: head_dim must be even"};
    if (q8 && a.head_dim % kQ8Group != 0) return {false, "kv_append: head_dim must be a multiple of 64 for an int8 pool"};
    if (a.banks == nullptr) return kv_append_one(dev, q, a, q8, 0, UINT32_MAX);
    const KvBanks& banks = *a.banks;
    const uint64_t page_vals = (uint64_t) a.n_head_kv * a.page_size * a.head_dim;
    Outcome o = check_banks("kv_append", banks, page_vals);
    if (!o.ok) return o;
    // one dispatch a bank, each writing the cells whose page it holds (a page past the banks is written by none)
    for (size_t bank = 0; bank < banks.k.size(); ++bank) {
        const uint64_t base = (uint64_t) bank * (uint64_t) banks.pages_per_bank, pages = banks.k[bank].count / page_vals;
        if (bank != 0) dev.note_split_dispatch();
        KvAppendArgs one = a;
        one.k_pool = banks.k[bank];
        one.v_pool = banks.v[bank];
        o = kv_append_one(dev, q, one, q8, (uint32_t) base, (uint32_t) std::min<uint64_t>(base + pages, UINT32_MAX));
        if (!o.ok) return o;
    }
    return {};
}

// More rows than one dispatch takes are appended as windows in order (cells are independent; the pool's tail, pooled rows and block position carry from window to window)
Outcome op_kv_append(Device& d, Queue& q, const KvAppendArgs& a) {
    if (a.rows < 1) return {false, "kv_append: rows must be at least 1"};
    const uint64_t row_vals = (uint64_t) std::max(a.n_head_kv, 0) * (uint64_t) std::max(a.head_dim, 0);
    return in_windows(a.rows, kMaxDispatchRows, [&](int first, int n) {
        KvAppendArgs w = a;
        w.pos = row_window(a.pos, first, n, 1);
        w.kcur = row_window(a.kcur, first, n, row_vals);
        w.vcur = row_window(a.vcur, first, n, row_vals);
        w.rows = n;
        return kv_append_window(d, q, w);
    });
}

// idx_key_append_pool's geometry: what the arguments say before any span is looked at
Outcome check_idx_geometry(const IdxKeyAppendPoolArgs& a) {
    if (a.rows < 1 || a.rows > kMaxDispatchRows) return {false, "idx_key_append_pool: rows must be 1 to " + std::to_string(kMaxDispatchRows)};
    if (a.idx_dim < 1 || a.idx_dim > kMaxIdxDim) return {false, "idx_key_append_pool: idx_dim must be 1 to " + std::to_string(kMaxIdxDim)};
    if (a.idx_block < 2 || a.idx_block > 8) return {false, "idx_key_append_pool: idx_block must be 2 to 8"};
    if (a.n_rot < 0 || a.n_rot % 2 != 0 || a.n_rot > a.idx_dim) return {false, "idx_key_append_pool: n_rot must be even and at most idx_dim"};
    if (a.max_cells < 1 || a.pos_base < 0 || (uint64_t) a.pos_base + (uint64_t) a.max_cells > INT32_MAX)
        return {false, "idx_key_append_pool: max_cells must be positive and pos_base + max_cells fit 31 bits"};
    if (!(a.eps > 0.0f)) return {false, "idx_key_append_pool: eps must be positive"};
    return {};
}

// and its spans, into the eight bindings of the shader
Outcome check_idx_spans(VulkanDevice& dev, const IdxKeyAppendPoolArgs& a, Binding* b) {
    const uint64_t D = (uint64_t) a.idx_dim, blocks = (uint64_t) a.max_cells / a.idx_block + 1;
    Outcome o = check_span(dev, "idx_key_append_pool", "raw", a.raw, (uint64_t) a.rows * D, b[0]);
    if (o.ok) o = check_span(dev, "idx_key_append_pool", "pos", a.pos, (uint64_t) a.rows, b[1], kI32);
    if (o.ok) o = check_span(dev, "idx_key_append_pool", "gamma", a.gamma, D, b[2]);
    if (o.ok) o = check_span(dev, "idx_key_append_pool", "tail", a.tail, (uint64_t) (a.idx_block - 1) * D, b[3]);
    if (o.ok) o = check_span(dev, "idx_key_append_pool", "dead", a.dead, D, b[4]);
    if (o.ok) o = check_span(dev, "idx_key_append_pool", "pooled", a.pooled, blocks * D, b[5]);
    if (o.ok) o = check_span(dev, "idx_key_append_pool", "block_pos", a.block_pos, 1, b[6], kI32);
    if (o.ok && a.n_rot > 0) {
        const uint64_t need = ((uint64_t) a.pos_base + (uint64_t) a.max_cells) * (uint64_t) a.n_rot;   // the rows up to the last block's first cell and the spare's row 0
        o = check_span(dev, "idx_key_append_pool", "rope_table", a.rope_table, need, b[7]);
    } else if (o.ok) {
        o = check_span(dev, "idx_key_append_pool", "rope_table", a.rope_table, 0, b[7]);
    }
    return o;
}

Outcome idx_append_window(Device& d, Queue& q, const IdxKeyAppendPoolArgs& a) {
    VulkanDevice& dev = vk(d);
    Outcome o = check_idx_geometry(a);
    if (!o.ok) return o;
    Binding b[8];
    o = check_idx_spans(dev, a, b);
    if (!o.ok) return o;
    const IdxPush pc{(uint32_t) a.rows, (uint32_t) a.idx_dim, (uint32_t) a.idx_block, (uint32_t) a.n_rot, (uint32_t) a.max_cells, (uint32_t) a.pos_base, (uint32_t) a.raw.offset,
                     (uint32_t) a.pos.offset, (uint32_t) a.gamma.offset, (uint32_t) a.tail.offset, (uint32_t) a.dead.offset, (uint32_t) a.pooled.offset, (uint32_t) a.block_pos.offset,
                     (uint32_t) a.rope_table.offset, a.eps};
    return dev.dispatch(vq(q), ShaderId::QsaIdxAppend, b, 8, &pc, sizeof pc, 1, 1);
}

Outcome op_idx_key_append_pool(Device& d, Queue& q, const IdxKeyAppendPoolArgs& a) {
    if (a.rows < 1) return {false, "idx_key_append_pool: rows must be at least 1"};
    return in_windows(a.rows, kMaxDispatchRows, [&](int first, int n) {
        IdxKeyAppendPoolArgs w = a;
        w.raw = row_window(a.raw, first, n, (uint64_t) std::max(a.idx_dim, 0));
        w.pos = row_window(a.pos, first, n, 1);
        w.rows = n;
        return idx_append_window(d, q, w);
    });
}

Outcome op_qsa_block_scores(Device& d, Queue& q, const QsaBlockScoresArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.nq < 0 || a.max_blocks < 1) return {false, "qsa_block_scores: nq must not be negative and max_blocks must be positive"};
    if (a.idx_n_head < 1 || a.idx_dim < 1 || a.idx_block < 1 || a.pooled_stride < a.idx_dim)
        return {false, "qsa_block_scores: idx_n_head, idx_dim and idx_block must be positive and pooled_stride at least idx_dim"};
    const uint64_t Q = (uint64_t) a.nq, MB = (uint64_t) a.max_blocks;
    if (Q * MB > (uint64_t) kMaxGroupsPerAxis * kMaxGroupsPerAxis) return {false, "qsa_block_scores: too many queries and blocks for one call"};
    Binding b[5];
    Outcome o = check_span(dev, "qsa_block_scores", "pooled", a.pooled, MB * (uint64_t) a.pooled_stride - (uint64_t) (a.pooled_stride - a.idx_dim), b[0]);
    if (o.ok) o = check_span(dev, "qsa_block_scores", "dead", a.dead, (uint64_t) a.idx_dim, b[1]);
    if (o.ok) o = check_span(dev, "qsa_block_scores", "q_idx", a.q_idx, Q * (uint64_t) a.idx_n_head * a.idx_dim, b[2]);
    if (o.ok) o = check_span(dev, "qsa_block_scores", "steps", a.steps, Q * 4, b[3], kI32);
    if (o.ok) o = check_span(dev, "qsa_block_scores", "scores", a.scores, Q * MB, b[4]);
    if (!o.ok) return o;
    if (a.nq == 0) return {};
    const ScoresPush pc{(uint32_t) a.nq, (uint32_t) a.max_blocks, (uint32_t) a.pooled_stride, (uint32_t) a.idx_n_head, (uint32_t) a.idx_dim, (uint32_t) a.idx_block, (uint32_t) a.pooled.offset,
                        (uint32_t) a.dead.offset, (uint32_t) a.q_idx.offset, (uint32_t) a.steps.offset, (uint32_t) a.scores.offset};
    uint32_t gx = 0, gy = 0;
    row_groups(Q * MB, gx, gy);
    return dev.dispatch(vq(q), ShaderId::QsaBlockScores, b, 5, &pc, sizeof pc, gx, gy);
}

Outcome op_qsa_block_topk(Device& d, Queue& q, const QsaBlockTopkArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.nq < 0 || a.max_blocks < 1 || a.idx_block < 1) return {false, "qsa_block_topk: nq must not be negative, max_blocks and idx_block must be positive"};
    if (a.cap < 1) return {false, "qsa_block_topk: cap must be positive (at least the largest width)"};
    if ((uint64_t) a.nq > (uint64_t) kMaxGroupsPerAxis * kMaxGroupsPerAxis) return {false, "qsa_block_topk: too many queries for one call"};
    const uint64_t Q = (uint64_t) a.nq;
    Binding b[4];
    const bool counted = a.counts.count != 0 || a.counts.buf.bytes != 0;
    Outcome o = check_span(dev, "qsa_block_topk", "scores", a.scores, Q * (uint64_t) a.max_blocks, b[0]);
    if (o.ok) o = check_span(dev, "qsa_block_topk", "steps", a.steps, Q * 4, b[1], kI32);
    if (o.ok) o = check_span(dev, "qsa_block_topk", "ids", a.ids, Q * (uint64_t) a.cap, b[2], kI32);
    if (o.ok && counted) o = check_span(dev, "qsa_block_topk", "counts", a.counts, Q, b[3], kI32);
    if (!counted) b[3] = b[2];   // never written
    if (!o.ok) return o;
    if (a.nq == 0) return {};
    // the widths are on the device: a width above cap is refused by the check the caller can read here only when the steps are on the host, so the shader writes
    // nothing past a query's row: the cap is the caller's promise, stated in the header
    const TopkPush pc{(uint32_t) a.nq, (uint32_t) a.max_blocks, (uint32_t) a.cap, (uint32_t) a.idx_block, (uint32_t) a.scores.offset, (uint32_t) a.steps.offset, (uint32_t) a.ids.offset,
                        counted ? (uint32_t) a.counts.offset : UINT32_MAX, 1u};
    uint32_t gx = 0, gy = 0;
    row_groups(Q, gx, gy);
    return dev.dispatch(vq(q), ShaderId::QsaBlockTopk, b, 4, &pc, sizeof pc, gx, gy);
}

// The selections of nq queries written straight into the attention's rows `sel` [nq][1 + cap]: each row is its cell count, then its cells in place. The same shader as qsa_block_topk (so the same
// bits), with the row stride 1 + cap for the ids and for the counts: one dispatch where the attention layer made one call a query, each into a sub-span of the row.
Outcome op_qsa_topk_sel(Device& d, Queue& q, const QsaTopkSelArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.nq < 0 || a.max_blocks < 1 || a.idx_block < 1 || a.cap < 1) return {false, "qsa_topk_sel: nq must not be negative; max_blocks, idx_block and cap must be positive"};
    const uint64_t Q = (uint64_t) a.nq, row = (uint64_t) a.cap + 1;
    if (Q > (uint64_t) kMaxGroupsPerAxis * kMaxGroupsPerAxis) return {false, "qsa_topk_sel: too many queries for one call"};
    Binding b[4];
    Outcome o = check_span(dev, "qsa_topk_sel", "scores", a.scores, Q * (uint64_t) a.max_blocks, b[0]);
    if (o.ok) o = check_span(dev, "qsa_topk_sel", "steps", a.steps, Q * 4, b[1], kI32);
    if (o.ok) o = check_span(dev, "qsa_topk_sel", "sel", a.sel, Q * row, b[2], kI32);
    if (!o.ok) return o;
    if (a.nq == 0) return {};
    b[3] = b[2];   // the counts are the first word of each row of sel
    const TopkPush pc{(uint32_t) a.nq, (uint32_t) a.max_blocks, (uint32_t) row, (uint32_t) a.idx_block, (uint32_t) a.scores.offset, (uint32_t) a.steps.offset, (uint32_t) a.sel.offset + 1u,
                      (uint32_t) a.sel.offset, (uint32_t) row};
    uint32_t gx = 0, gy = 0;
    row_groups(Q, gx, gy);
    return dev.dispatch(vq(q), ShaderId::QsaBlockTopk, b, 4, &pc, sizeof pc, gx, gy);
}

}  // namespace

void fill_qsa_select_ops(OpTable& t) {
    t.kv_append = op_kv_append;
    t.idx_key_append_pool = op_idx_key_append_pool;
    t.qsa_block_scores = op_qsa_block_scores;
    t.qsa_block_topk = op_qsa_block_topk;
    t.qsa_topk_sel = op_qsa_topk_sel;
}

}  // namespace basalt::backend::vulkan_detail
