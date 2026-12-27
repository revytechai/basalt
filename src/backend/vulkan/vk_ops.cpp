// src/backend/vulkan/vk_ops.cpp - the ops: each checks its arguments, then makes one dispatch.
//
// Every op takes f32 spans. Element offsets travel in the push constants, so a span may start anywhere in its buffer
// and no descriptor offset has to meet the device's alignment.
#include "vk_ops_common.hpp"

namespace basalt::backend::vulkan_detail {

namespace {

using namespace ops_detail;

constexpr uint32_t kTileEdge = 64;   // rows and columns of the matmul's output tile (matmul.comp)

struct ScalePush { uint32_t count, offset; float factor; };
struct PairPush { uint32_t count, dst_offset, src_offset; };
struct UnaryPush { uint32_t count, offset; };
struct NormPush { uint32_t n, rows, x_offset, w_offset, o_offset; float eps; uint32_t w_period; };
struct SoftmaxPush { uint32_t n, rows, x_offset, o_offset; };
struct MatvecPush { uint32_t k, rows, w_offset, x_offset, y_offset; };
struct MatmulPush { uint32_t m, n, k, a_offset, b_offset, c_offset, ldc; };

Outcome op_scale(Device& d, Queue& q, Span x, float s) {
    VulkanDevice& dev = vk(d);
    Binding b;
    Outcome o = check_span(dev, "scale", "x", x, x.count, b);
    if (!o.ok) return o;
    if (x.count == 0) return {};
    const ScalePush pc{(uint32_t) x.count, (uint32_t) x.offset, s};
    return dev.dispatch(vq(q), ShaderId::Scale, &b, 1, &pc, sizeof pc, groups_for(x.count), 1);
}

Outcome pair_op(Device& d, Queue& q, ShaderId id, const char* name, Span dst, Span src) {
    VulkanDevice& dev = vk(d);
    Binding b[2];
    Outcome o = check_span(dev, name, "dst", dst, dst.count, b[0]);
    if (o.ok) o = check_span(dev, name, "src", src, dst.count, b[1]);
    if (!o.ok) return o;
    if (dst.count == 0) return {};
    const PairPush pc{(uint32_t) dst.count, (uint32_t) dst.offset, (uint32_t) src.offset};
    return dev.dispatch(vq(q), id, b, 2, &pc, sizeof pc, groups_for(dst.count), 1);
}

struct CopyRowsPush { uint32_t rows, n, dst_stride, src_stride, dst_offset, src_offset; };

Outcome op_copy_rows(Device& d, Queue& q, Span dst, Span src, int rows, int n, int dst_stride, int src_stride) {
    VulkanDevice& dev = vk(d);
    if (rows < 0 || n <= 0) return {false, "copy_rows: rows and n must be positive"};
    if (rows > 1 && (dst_stride < n || src_stride < n)) return {false, "copy_rows: a stride shorter than the row (n = " + std::to_string(n) + ", strides " + std::to_string(dst_stride) + " and " + std::to_string(src_stride) + ")"};
    if (rows == 0) return {};
    const uint64_t dst_extent = (uint64_t) (rows - 1) * (uint64_t) dst_stride + (uint64_t) n, src_extent = (uint64_t) (rows - 1) * (uint64_t) src_stride + (uint64_t) n;
    if ((uint64_t) rows * (uint64_t) n > 0xFFFFFFFFull || dst_extent > 0xFFFFFFFFull || src_extent > 0xFFFFFFFFull) return {false, "copy_rows: more than 2^32 values"};
    Binding b[2];
    Outcome o = check_span(dev, "copy_rows", "dst", dst, dst_extent, b[0]);
    if (o.ok) o = check_span(dev, "copy_rows", "src", src, src_extent, b[1]);
    if (!o.ok) return o;
    const CopyRowsPush pc{(uint32_t) rows, (uint32_t) n, (uint32_t) dst_stride, (uint32_t) src_stride, (uint32_t) dst.offset, (uint32_t) src.offset};
    return dev.dispatch(vq(q), ShaderId::CopyRows, b, 2, &pc, sizeof pc, groups_for((uint64_t) rows * (uint64_t) n), 1);
}

Outcome op_add(Device& d, Queue& q, Span dst, Span src) { return pair_op(d, q, ShaderId::Add, "add", dst, src); }
Outcome op_mul(Device& d, Queue& q, Span dst, Span src) { return pair_op(d, q, ShaderId::Mul, "mul", dst, src); }

Outcome op_silu(Device& d, Queue& q, Span x) {
    VulkanDevice& dev = vk(d);
    Binding b;
    Outcome o = check_span(dev, "silu", "x", x, x.count, b);
    if (!o.ok) return o;
    if (x.count == 0) return {};
    const UnaryPush pc{(uint32_t) x.count, (uint32_t) x.offset};
    return dev.dispatch(vq(q), ShaderId::Silu, &b, 1, &pc, sizeof pc, groups_for(x.count), 1);
}

Outcome op_rms_norm_rows(Device& d, Queue& q, Span x, Span w, int rows, int n, float eps, Span out) {
    VulkanDevice& dev = vk(d);
    if (rows < 0 || n <= 0) return {false, "rms_norm_rows: rows and n must be positive"};
    const uint64_t total = (uint64_t) rows * (uint64_t) n;
    Binding b[3];
    Outcome o = check_span(dev, "rms_norm_rows", "x", x, total, b[0]);
    if (o.ok) o = check_span(dev, "rms_norm_rows", "w", w, (uint64_t) n, b[1]);
    if (o.ok) o = check_span(dev, "rms_norm_rows", "out", out, total, b[2]);
    if (!o.ok) return o;
    if (rows == 0) return {};
    const NormPush pc{(uint32_t) n, (uint32_t) rows, (uint32_t) x.offset, (uint32_t) w.offset, (uint32_t) out.offset, eps, 0u};
    uint32_t gx = 0, gy = 0;
    row_groups((uint64_t) rows, gx, gy);
    return dev.dispatch(vq(q), ShaderId::RmsNormRows, b, 3, &pc, sizeof pc, gx, gy);
}

Outcome op_softmax_rows(Device& d, Queue& q, Span x, int rows, int n, Span out) {
    VulkanDevice& dev = vk(d);
    if (rows < 0 || n <= 0) return {false, "softmax_rows: rows and n must be positive"};
    const uint64_t total = (uint64_t) rows * (uint64_t) n;
    Binding b[2];
    Outcome o = check_span(dev, "softmax_rows", "x", x, total, b[0]);
    if (o.ok) o = check_span(dev, "softmax_rows", "out", out, total, b[1]);
    if (!o.ok) return o;
    if (rows == 0) return {};
    const SoftmaxPush pc{(uint32_t) n, (uint32_t) rows, (uint32_t) x.offset, (uint32_t) out.offset};
    uint32_t gx = 0, gy = 0;
    row_groups((uint64_t) rows, gx, gy);
    return dev.dispatch(vq(q), ShaderId::SoftmaxRows, b, 2, &pc, sizeof pc, gx, gy);
}

/// y[r] = w[r] . x over `rows` rows of `K`; w is f32 or f16 and may be larger than one binding (it is bound in windows of
/// whole rows, one dispatch each), x and y f32.
Outcome op_matvec(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K) {
    VulkanDevice& dev = vk(d);
    if (rows < 0 || K <= 0) return {false, "matvec: rows must be at least 0 and K at least 1"};
    Rows wr;
    Binding b[3];
    Outcome o = plan_rows(dev, "matvec", "w", w, (uint64_t) rows, (uint64_t) K, wr);
    if (o.ok) o = check_span(dev, "matvec", "x", x, (uint64_t) K, b[1]);
    if (o.ok) o = check_span(dev, "matvec", "y", y, (uint64_t) rows, b[2]);
    if (!o.ok) return o;
    for (uint64_t r0 = 0; r0 < (uint64_t) rows; r0 += wr.rows_per_window) {
        const uint64_t n = std::min<uint64_t>(wr.rows_per_window, (uint64_t) rows - r0);
        Window win;
        if (!(o = window_of(dev, wr, r0, n, win)).ok) return {false, "matvec: " + o.why};
        b[0] = win.b;
        const MatvecPush pc{(uint32_t) K, (uint32_t) n, (uint32_t) win.delta, (uint32_t) x.offset, (uint32_t) (y.offset + r0)};
        uint32_t gx = 0, gy = 0;
        row_groups(n, gx, gy);
        if (r0 != 0) dev.note_split_dispatch();
        if (!(o = dev.dispatch(vq(q), w.dtype == Dtype::F16 ? ShaderId::MatvecF16 : ShaderId::MatvecF32, b, 3, &pc, sizeof pc, gx, gy)).ok) return o;
    }
    return {};
}

/// C[M][N] = A[M][K] * B[N][K]^T, each input f32 or f16 (the four pairs), accumulated and stored in f32. A and B may each be
/// larger than one binding: they are bound in windows of whole rows and C is written in tiles of the grid of windows.
Outcome op_matmul(Device& d, Queue& q, const MatmulArgs& args) {
    VulkanDevice& dev = vk(d);
    if (args.acc != Dtype::F32) return {false, "matmul: not implemented: accumulation in a type other than f32"};
    if (args.M < 0 || args.N < 0 || args.K < 0) return {false, "matmul: M, N and K must not be negative"};
    Rows ar, br;
    Binding bind[3];
    Outcome o = plan_rows(dev, "matmul", "a", args.a, (uint64_t) args.M, (uint64_t) args.K, ar);
    if (o.ok) o = plan_rows(dev, "matmul", "b", args.b, (uint64_t) args.N, (uint64_t) args.K, br);
    if (o.ok) o = check_span(dev, "matmul", "c", args.c, (uint64_t) args.M * (uint64_t) args.N, bind[2]);
    if (!o.ok) return o;
    if (args.M == 0 || args.N == 0) return {};
    const bool ah = args.a.dtype == Dtype::F16, bh = args.b.dtype == Dtype::F16;
    const ShaderId id = ah && bh ? ShaderId::MatmulF16 : ah ? ShaderId::MatmulF16F32 : bh ? ShaderId::MatmulF32F16 : ShaderId::MatmulF32;
    bool first = true;
    for (uint64_t m0 = 0; m0 < (uint64_t) args.M; m0 += ar.rows_per_window) {
        const uint64_t m = std::min<uint64_t>(ar.rows_per_window, (uint64_t) args.M - m0);
        Window wa;
        if (!(o = window_of(dev, ar, m0, m, wa)).ok) return {false, "matmul: " + o.why};
        bind[0] = wa.b;
        for (uint64_t n0 = 0; n0 < (uint64_t) args.N; n0 += br.rows_per_window) {
            const uint64_t n = std::min<uint64_t>(br.rows_per_window, (uint64_t) args.N - n0);
            Window wb;
            if (!(o = window_of(dev, br, n0, n, wb)).ok) return {false, "matmul: " + o.why};
            bind[1] = wb.b;
            const MatmulPush pc{(uint32_t) m, (uint32_t) n, (uint32_t) args.K, (uint32_t) wa.delta, (uint32_t) wb.delta,
                                (uint32_t) (args.c.offset + m0 * (uint64_t) args.N + n0), (uint32_t) args.N};
            if (!first) dev.note_split_dispatch();
            first = false;
            if (!(o = dev.dispatch(vq(q), id, bind, 3, &pc, sizeof pc, ceil_div(n, kTileEdge), ceil_div(m, kTileEdge))).ok) return o;
        }
    }
    return {};
}

}  // namespace

OpTable vulkan_op_table() {
    OpTable t;
    t.scale = op_scale;
    t.add = op_add;
    t.copy_rows = op_copy_rows;
    t.mul = op_mul;
    t.silu = op_silu;
    t.rms_norm_rows = op_rms_norm_rows;
    t.softmax_rows = op_softmax_rows;
    t.matmul = op_matmul;
    t.matvec = op_matvec;
    fill_model_ops(t);
    fill_moe_ops(t);
    fill_moe_coded_ops(t);
    fill_dense_ops(t);
    fill_hc_ops(t);
    fill_qsa_attend_ops(t);
    fill_gdn_ops(t);
    fill_stq_ops(t);
    fill_draft_ops(t);
    fill_qsa_select_ops(t);
    return t;
}

}  // namespace basalt::backend::vulkan_detail
