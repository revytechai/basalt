// src/backend/vulkan/vk_ops_dense.cpp - the dense formats of Qwen4-class packs and the activation rounding the routed rows read: ggml's
// Q8_0 quantiser, the int8-row, E4M3-row and BF16 matvecs, the W8A8 head and the IQ4_NL row dequantiser. Each checks its arguments, then
// makes its dispatches; the arithmetic is in shaders/{quantize_q8_0_*,matvec_*_rows,matvec_bf16,w8a8_quantize,head_i8,iq4nl_rows}.comp.
#include "vk_ops_dense_rows.hpp"

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr uint64_t kQ8Pair = 64;            // the Q8_0 span starts on a whole word: an even number of 34-byte blocks
constexpr int kMaxHeadIn = 8192;            // keeps the int32 sum of the head far inside 32 bits
constexpr uint64_t kHeadScratchAlign = 256; // the largest minStorageBufferOffsetAlignment a device may report
constexpr uint64_t kIq4Block = 18, kIq4BlockValues = 32;

struct QuantBlocksPush { uint32_t total_bytes, x_offset, q_word_offset, rule; };
struct QuantValuesPush { uint32_t blocks, x_offset, out_offset, rule; };
struct RowsPush { uint32_t k, rows, codes_byte_offset, scales_offset, x_offset, y_offset, tokens, x_stride, y_stride; };   // matvec_i8_rows and matvec_fp8_rows read the same block
struct Bf16Push { uint32_t k, rows, w_offset, x_offset, y_offset, tokens, x_stride, y_stride; };
struct W8a8Push { uint32_t n_in, ncols, x_offset; };
struct HeadPush { uint32_t n_in, rows, ncols, w_byte_offset, scales_offset, y_offset, y_stride; };
struct Iq4Push { uint32_t n_ids, dim, n_rows, table_byte_offset, ids_offset, out_offset, row_bytes; };

/// The f32 values a Q8_0 dot reads back: one thread a block, or (KernelChoices::act_lanes) a lane an element with 8 blocks a workgroup (a longer row keeps the plain kernel).
Outcome quantize_values(VulkanDevice& dev, Queue& q, const Binding& bx, const Binding& br, uint64_t blocks, uint64_t x_offset, uint64_t out_offset) {
    const Binding b[2] = {bx, br};
    const QuantValuesPush pc{(uint32_t) blocks, (uint32_t) x_offset, (uint32_t) out_offset, dev.q8_rule()};
    const bool lanes = dev.kernel_plan().act_lanes && (blocks + 7) / 8 <= kMaxGroupsPerAxis;
    const ShaderId shader = lanes ? ShaderId::QuantizeQ8ValuesLanes : ShaderId::QuantizeQ8Values;
    return dev.dispatch(vq(q), shader, b, 2, &pc, sizeof pc, lanes ? (uint32_t) ((blocks + 7) / 8) : groups_for(blocks), 1);
}

Outcome op_quantize_q8_0(Device& d, Queue& q, Span x, Span out_q, Span rounded, int rows, int n) {
    VulkanDevice& dev = vk(d);
    if (rows < 0 || n <= 0 || n % 32 != 0) return {false, "quantize_q8_0: n must be a positive multiple of 32 (the Q8_0 block)"};
    const bool want_q = out_q.count != 0, want_r = rounded.count != 0;
    if (!want_q && !want_r) return {false, "quantize_q8_0: no output asked for (give a Q8_0 span, an f32 span, or both)"};
    if (want_q && out_q.offset % kQ8Pair != 0) return {false, "quantize_q8_0: the Q8_0 span must start on a multiple of 64 elements (a whole word)"};
    const uint64_t total = (uint64_t) rows * n;
    Binding bx, bq, br;
    Outcome o = check_span(dev, "quantize_q8_0", "x", x, total, bx);
    if (o.ok && want_q) o = check_span(dev, "quantize_q8_0", "q", out_q, total, bq, kQ8);
    if (o.ok && want_r) o = check_span(dev, "quantize_q8_0", "rounded", rounded, total, br);
    if (!o.ok) return o;
    if (rows == 0) return {};
    const uint64_t blocks = total / 32;
    if (want_q) {
        const Binding b[2] = {bx, bq};
        const QuantBlocksPush pc{(uint32_t) (blocks * kQ8BlockBytes), (uint32_t) x.offset, (uint32_t) (out_q.offset / kQ8BlockElems * kQ8BlockBytes / kWordBytes), dev.q8_rule()};
        if (!(o = dev.dispatch(vq(q), ShaderId::QuantizeQ8Blocks, b, 2, &pc, sizeof pc, groups_for((blocks * kQ8BlockBytes + 3) / 4), 1)).ok) return o;
    }
    if (want_r) return quantize_values(dev, q, bx, br, blocks, x.offset, rounded.offset);
    return {};
}

/// The shader and the grid of a dense matvec of `n` rows over `tokens` activation rows: the plain one is a workgroup a (row, token); the 16-tokens form of the kernel plan (KernelChoices::dense_tokens),
/// for more than one token, is a workgroup a (row, block of 16 tokens), or a (pair of rows, block) where `variant_rows` is 2, so a weight word is read once for the 16.
struct DenseGrid {
    ShaderId shader;
    uint32_t gx = 0, gy = 0;
};

DenseGrid dense_grid(ShaderId plain, ShaderId variant, uint64_t n, uint64_t tokens, uint64_t variant_rows) {
    DenseGrid g{plain};
    uint64_t per_row = tokens;
    if (variant != ShaderId::Count && tokens > 1) {
        g.shader = variant;
        per_row = ceil_div(tokens, VulkanDevice::KernelPlan::kDenseTokens);
    }
    row_groups((g.shader == plain ? n : ceil_div(n, variant_rows)) * per_row, g.gx, g.gy);
    return g;
}

/// The 16-tokens form `variant` for a matvec over `tokens` rows: the kernel plan's, from its minimum number of rows (a decode step or a drafting window runs the plain form), else Count.
ShaderId dense_variant(const VulkanDevice::KernelPlan& kp, ShaderId variant, uint64_t tokens) { return tokens >= kp.dense_min_rows ? variant : ShaderId::Count; }

/// The plain shader of a dense matvec and the 16-tokens one of the kernel plan (Count: none, or the activation cannot be read as vec4).
struct DenseShaders {
    ShaderId plain, variant;
    uint64_t variant_rows = 1;   ///< the matrix rows a workgroup of the variant takes
};

constexpr uint64_t kTwoRows = 2;   ///< dense_two_rows.glsl

template <typename Push>
Outcome dispatch_dense(VulkanDevice& dev, Queue& q, const DenseShaders& s, const Binding* b, uint32_t n_bindings, const Push& pc, uint64_t n, uint64_t tokens) {
    const DenseGrid g = dense_grid(s.plain, s.variant, n, tokens, s.variant_rows);
    return dev.dispatch(vq(q), g.shader, b, n_bindings, &pc, sizeof pc, g.gx, g.gy);
}

/// Whether the activation rows can be read as vec4 (the i8 and E4M3 16-tokens forms do): their start, in elements and in bytes of the binding, is a multiple of 4 and of 16.
bool vec4_x(uint64_t x_offset, const Binding& b) { return x_offset % 4 == 0 && b.offset % 16 == 0; }

/// What the two row-scaled matvecs (int8 rows, E4M3 rows) ask of the shared dispatch: the codes in windows, the bindings of the scales, x and y, and where each starts.
struct RowsCall {
    const char* op;
    const Rows* codes;
    Binding scales, x, y;
    uint64_t scales_at, x_offset, y_offset;
    ShaderId plain;
    ShaderId VulkanDevice::KernelPlan::* variant;   // the kernel plan's 16-tokens form of it
    int rows, K, tokens;
};

Outcome run_rows(VulkanDevice& dev, Queue& q, const RowsCall& c) {
    if (c.rows == 0) return {};
    const DenseShaders shaders{c.plain, vec4_x(c.x_offset, c.x) ? dense_variant(dev.kernel_plan(), dev.kernel_plan().*c.variant, (uint64_t) c.tokens) : ShaderId::Count, kTwoRows};
    return for_row_windows(dev, c.op, *c.codes, [&](const Window& win, uint64_t r0, uint64_t n) {
        const Binding b[4] = {win.b, c.scales, c.x, c.y};
        const RowsPush pc{(uint32_t) c.K, (uint32_t) n, (uint32_t) win.delta, (uint32_t) (c.scales_at + r0), (uint32_t) c.x_offset, (uint32_t) (c.y_offset + r0), (uint32_t) c.tokens, (uint32_t) c.K,
                          (uint32_t) c.rows};
        return dispatch_dense(dev, q, shaders, b, 4, pc, n, (uint64_t) c.tokens);
    });
}

/// The activation (K floats a token) and the result (`rows` a token) of a matvec over `tokens` rows: their bindings in b[0] and b[1].
Outcome matvec_i8_impl(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K, int tokens) {
    VulkanDevice& dev = vk(d);
    if (tokens < 1) return {false, "matvec_i8_rows: tokens must be at least 1"};
    if (rows < 0 || K <= 0 || K % 4 != 0) return {false, "matvec_i8_rows: K must be a positive multiple of 4 (the codes are read in words)"};
    if (dense_matrix_usable(dev.kernel_plan(), dev.kernel_plan().dense_matrix_i8, K, tokens)) return dense_matrix_i8_rows(d, q, w, x, y, rows, K, tokens);
    Rows codes;
    Binding scales, xy[2];
    uint64_t scales_delta = 0;
    Outcome o = plan_i8_plane(dev, "matvec_i8_rows", w, (uint64_t) rows, (uint64_t) K, codes, scales, scales_delta);
    if (o.ok) o = check_xy(dev, "matvec_i8_rows", x, y, (uint64_t) rows, (uint64_t) K, tokens, xy);
    if (!o.ok) return o;
    return run_rows(dev, q, {"matvec_i8_rows", &codes, scales, xy[0], xy[1], scales_delta, x.offset, y.offset, ShaderId::MatvecI8Rows, &VulkanDevice::KernelPlan::dense_tok_i8, rows, K, tokens});
}

Outcome matvec_fp8_impl(Device& d, Queue& q, const Fp8MatvecArgs& a) {
    VulkanDevice& dev = vk(d);
    if (a.tokens < 1) return {false, "matvec_fp8_rows: tokens must be at least 1"};
    if (a.rows < 0 || a.K <= 0 || a.K % 4 != 0) return {false, "matvec_fp8_rows: K must be a positive multiple of 4 (the codes are read in words)"};
    if (dense_matrix_usable(dev.kernel_plan(), dev.kernel_plan().dense_matrix_fp8, a.K, a.tokens)) return dense_matrix_fp8_rows(d, q, a);
    Rows codes;
    Binding bs, xy[2];
    Outcome o = plan_fp8_rows(dev, a, codes, bs, xy);
    if (!o.ok) return o;
    return run_rows(dev, q, {"matvec_fp8_rows", &codes, bs, xy[0], xy[1], a.scales.offset, a.x.offset, a.y.offset, ShaderId::MatvecFp8Rows, &VulkanDevice::KernelPlan::dense_tok_fp8, a.rows, a.K, a.tokens});
}

Outcome matvec_bf16_impl(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K, int tokens) {
    VulkanDevice& dev = vk(d);
    if (tokens < 1) return {false, "matvec_bf16: tokens must be at least 1"};
    if (rows < 0 || K <= 0) return {false, "matvec_bf16: rows must not be negative and K must be positive"};
    if (w.offset % 2 == 0 && dense_matrix_usable(dev.kernel_plan(), dev.kernel_plan().dense_matrix_bf16, K, tokens))   // (the matrix form reads whole words of two values)
        return dense_matrix_bf16_rows(d, q, w, x, y, rows, K, tokens);
    Rows wr;
    Binding bx, by;
    Outcome o = plan_raw_rows(dev, "matvec_bf16", "w", w, Dtype::BF16, (uint64_t) rows, (uint64_t) K, wr);
    if (o.ok) o = check_span(dev, "matvec_bf16", "x", x, (uint64_t) K * tokens, bx);
    if (o.ok) o = check_span(dev, "matvec_bf16", "y", y, (uint64_t) rows * tokens, by);
    if (!o.ok) return o;
    if (rows == 0) return {};
    return for_row_windows(dev, "matvec_bf16", wr, [&](const Window& win, uint64_t r0, uint64_t n) {
        const Binding b[3] = {win.b, bx, by};
        const Bf16Push pc{(uint32_t) K, (uint32_t) n, (uint32_t) win.delta, (uint32_t) x.offset, (uint32_t) (y.offset + r0), (uint32_t) tokens, (uint32_t) K, (uint32_t) rows};
        const VulkanDevice::KernelPlan& kp = dev.kernel_plan();
        if (dense_variant(kp, kp.dense_tok_bf16, (uint64_t) tokens) != ShaderId::Count && tokens > 1) {   // KernelChoices::dense_tokens: a window reads each weight once (a single token keeps the rows-a-workgroup form below)
            const DenseGrid g = dense_grid(ShaderId::MatvecBf16, kp.dense_tok_bf16, n, (uint64_t) tokens, 1);
            return dev.dispatch(vq(q), g.shader, b, 3, &pc, sizeof pc, g.gx, g.gy);
        }
        uint32_t gx = 0, gy = 0;
        row_groups(n * (uint64_t) tokens, gx, gy);
        if (kp.bf16 != ShaderId::Count) {   // KernelChoices: several rows a workgroup, the same bits (a lane past the last row takes part in the tree and writes nothing)
            if (gy <= 1) gx = (gx + kp.bf16_rows - 1) / kp.bf16_rows;
            else gy = (gy + kp.bf16_rows - 1) / kp.bf16_rows;
            return dev.dispatch(vq(q), kp.bf16, b, 3, &pc, sizeof pc, gx, gy);
        }
        return dev.dispatch(vq(q), ShaderId::MatvecBf16, b, 3, &pc, sizeof pc, gx, gy);
    });
}

Outcome op_matvec_i8_rows(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K) { return matvec_i8_impl(d, q, w, x, y, rows, K, 1); }
Outcome op_matvec_fp8_rows(Device& d, Queue& q, Span codes, Span scales, Span x, Span y, int rows, int K) {
    return matvec_fp8_impl(d, q, Fp8MatvecArgs{codes, scales, x, y, rows, K, 1});
}
Outcome op_matvec_bf16(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K) { return matvec_bf16_impl(d, q, w, x, y, rows, K, 1); }

/// The three matvecs over `tokens` activation rows, one dispatch (matvec_tokens): row r of token t is the single-row op's row r on x[t], bit for bit.
Outcome op_matvec_tokens(Device& d, Queue& q, const MatvecTokensArgs& a) {
    switch (a.kind) {
        case MatvecKind::I8: return matvec_i8_impl(d, q, a.w, a.x, a.y, a.rows, a.K, a.tokens);
        case MatvecKind::Fp8: return matvec_fp8_impl(d, q, Fp8MatvecArgs{a.w, a.scales, a.x, a.y, a.rows, a.K, a.tokens});
        case MatvecKind::Bf16: return matvec_bf16_impl(d, q, a.w, a.x, a.y, a.rows, a.K, a.tokens);
    }
    return {false, "matvec_tokens: unknown kind"};
}

Outcome op_head_i8_w8a8(Device& d, Queue& q, Span w, Span x, Span y, int rows, int n_in, int ncols) {
    VulkanDevice& dev = vk(d);
    if (rows < 0 || ncols < 0) return {false, "head_i8_w8a8: rows and ncols must not be negative"};
    if (n_in <= 0 || n_in % 4 != 0 || n_in > kMaxHeadIn) return {false, "head_i8_w8a8: n_in must be a positive multiple of 4, at most " + std::to_string(kMaxHeadIn)};
    if ((uint64_t) ncols > kMaxGroupsPerAxis) return {false, "head_i8_w8a8: ncols must be at most " + std::to_string(kMaxGroupsPerAxis)};
    Rows codes;
    Binding wscales, bx, by;
    uint64_t scales_delta = 0;
    Outcome o = plan_i8_plane(dev, "head_i8_w8a8", w, (uint64_t) rows, (uint64_t) n_in, codes, wscales, scales_delta);
    if (o.ok) o = check_span(dev, "head_i8_w8a8", "x", x, (uint64_t) ncols * n_in, bx);
    if (o.ok) o = check_span(dev, "head_i8_w8a8", "y", y, (uint64_t) ncols * rows, by);
    if (!o.ok) return o;
    if (rows == 0 || ncols == 0) return {};
    // the matrix form (KernelChoices::int8_matrix) takes the codes of the tokens in whole tiles of N, so that the last tile's load stays inside the scratch
    const VulkanDevice::KernelPlan& kp = dev.kernel_plan();
    const bool matrix = int8_matrix_usable(kp, n_in, ncols);
    const uint64_t coded_tokens = matrix ? padded_tokens(ncols, kp.int8_matrix_shape.n) : (uint64_t) ncols;
    // the activation rounded first, once, in the device's scratch buffer: the columns' scales, then their packed int8 codes
    const uint64_t scale_bytes = align_up((uint64_t) ncols * sizeof(float), kHeadScratchAlign), code_bytes = coded_tokens * n_in;
    Buffer scratch;
    if (!(o = dev.scratch_buffer(scale_bytes + code_bytes, scratch)).ok) return {false, "head_i8_w8a8: " + o.why};
    Binding whole;
    if (!(o = dev.binding_of(scratch, whole)).ok) return o;
    const Binding scales{whole.id, whole.buffer, whole.offset, (uint64_t) ncols * sizeof(float)};
    const Binding qs{whole.id, whole.buffer, whole.offset + scale_bytes, code_bytes};
    const Binding qb[3] = {bx, qs, scales};
    const W8a8Push qp{(uint32_t) n_in, (uint32_t) ncols, (uint32_t) x.offset};
    if (!(o = dev.dispatch(vq(q), ShaderId::W8a8Quantize, qb, 3, &qp, sizeof qp, (uint32_t) ncols, 1)).ok) return o;
    if (matrix) return head_i8_matrix_rows(d, q, {codes, wscales, qs, scales, by, scales_delta, y.offset, rows, n_in, ncols});
    return for_row_windows(dev, "head_i8_w8a8", codes, [&](const Window& win, uint64_t r0, uint64_t n) {
        const Binding hb[5] = {win.b, qs, scales, by, wscales};
        const HeadPush hp{(uint32_t) n_in, (uint32_t) n, (uint32_t) ncols, (uint32_t) win.delta, (uint32_t) (scales_delta + r0), (uint32_t) (y.offset + r0),
                          (uint32_t) rows};
        return dispatch_dense(dev, q, {ShaderId::HeadI8, dense_variant(dev.kernel_plan(), dev.kernel_plan().dense_tok_head, (uint64_t) ncols)}, hb, 5, hp, n, (uint64_t) ncols);
    });
}

Outcome op_iq4nl_dequant_rows(Device& d, Queue& q, Span table, Span ids, Span out, int n_ids, int dim) {
    VulkanDevice& dev = vk(d);
    if (n_ids < 0 || dim <= 0 || dim % (int) kIq4BlockValues != 0) return {false, "iq4nl_dequant_rows: dim must be a positive multiple of 32 (the IQ4_NL block)"};
    const uint64_t row_bytes = (uint64_t) dim / kIq4BlockValues * kIq4Block;
    if (table.count < row_bytes) return {false, "iq4nl_dequant_rows: table holds " + std::to_string(table.count) + " bytes, less than one row of " + std::to_string(row_bytes)};
    Binding b[3];
    Outcome o = check_bytes(dev, "iq4nl_dequant_rows", "table", table, table.count, b[0]);
    if (o.ok) o = check_span(dev, "iq4nl_dequant_rows", "ids", ids, (uint64_t) n_ids, b[1], kI32);
    if (o.ok) o = check_span(dev, "iq4nl_dequant_rows", "out", out, (uint64_t) n_ids * dim, b[2]);
    if (!o.ok) return o;
    if (n_ids == 0) return {};
    const Iq4Push pc{(uint32_t) n_ids, (uint32_t) dim, (uint32_t) (table.count / row_bytes), (uint32_t) table.offset, (uint32_t) ids.offset,
                     (uint32_t) out.offset, (uint32_t) row_bytes};
    return dev.dispatch(vq(q), ShaderId::Iq4nlRows, b, 3, &pc, sizeof pc, groups_for((uint64_t) n_ids * dim), 1);
}

}  // namespace

void fill_dense_ops(OpTable& t) {
    t.quantize_q8_0 = op_quantize_q8_0;
    t.matvec_i8_rows = op_matvec_i8_rows;
    t.matvec_fp8_rows = op_matvec_fp8_rows;
    t.matvec_bf16 = op_matvec_bf16;
    t.matvec_tokens = op_matvec_tokens;
    t.head_i8_w8a8 = op_head_i8_w8a8;
    t.iq4nl_dequant_rows = op_iq4nl_dequant_rows;
}

}  // namespace basalt::backend::vulkan_detail
