// src/backend/vulkan/vk_ops_dense_rows.hpp - what the dense row-scaled matvecs share: the codes of a matrix in windows of whole rows, the row scales bound apart, and the
// activation and the result of a matvec over a window of tokens. The plain form is in vk_ops_dense.cpp, the cooperative-matrix form in vk_ops_dense_matrix.cpp.
#pragma once

#include "vk_ops_common.hpp"

namespace basalt::backend::vulkan_detail::ops_detail {

/// dense_matrix.comp: the K values a step (the op needs K a multiple of it). The rows and the tokens a workgroup are the shape's: kMatrixRowTiles * M rows and
/// kMatrixSubgroups * kMatrixTokenTiles * N tokens.
constexpr uint32_t kMatrixStep = 128;

/// The scratch's alignment: the largest minStorageBufferOffsetAlignment a device may report.
constexpr uint64_t kScratchAlign = 256;

/// The rows and the tokens a workgroup of the cooperative-matrix form takes, for the device's matrix shape.
inline uint32_t matrix_rows_per_workgroup(const MatrixShape& s) { return kMatrixRowTiles * s.m; }
inline uint32_t matrix_tokens_per_workgroup(const MatrixShape& s) { return kMatrixSubgroups * kMatrixTokenTiles * s.n; }

/// The tokens of a window, rounded up to a whole number of the groups of `per_workgroup`: the product's last tile reads the padding, which the op's scratch holds.
inline uint32_t padded_tokens(int tokens, uint32_t per_workgroup) { return (uint32_t) (((uint64_t) tokens + per_workgroup - 1) / per_workgroup * per_workgroup); }

/// Whether the cooperative-matrix form of a dense matvec runs this call: the plan has the kernel of that format, the window is big enough, and K suits it.
inline bool dense_matrix_usable(const VulkanDevice::KernelPlan& plan, ShaderId module, int K, int tokens) {
    if (module == ShaderId::Count) return false;   // the plan has no kernel of that format
    if (tokens < (int) plan.dense_matrix_min_rows) return false;
    if (K <= 0 || K % kMatrixStep != 0) return false;
    return true;
}

/// Whether the head's product on int8 cooperative matrices runs this call: the plan has the kernel, the window of tokens is big enough, and K is a multiple of the shape's K (else the plain head runs).
inline bool int8_matrix_usable(const VulkanDevice::KernelPlan& plan, int K, int tokens) {
    if (plan.int8_matrix == ShaderId::Count) return false;   // the plan has no int8 matrix head
    if (tokens < (int) plan.int8_matrix_min_rows) return false;
    if (K <= 0 || plan.int8_matrix_shape.k == 0 || (uint32_t) K % plan.int8_matrix_shape.k != 0) return false;
    return true;
}

/// The codes of a row-scaled matrix as windows of whole rows, then `each(window, first_row, n_rows)` for every window; a window's dispatch counts as
/// a split when it is not the first.
template <typename Each>
Outcome for_row_windows(VulkanDevice& dev, const char* op, const Rows& codes, Each each) {
    for (uint64_t r0 = 0; r0 < codes.rows; r0 += codes.rows_per_window) {
        const uint64_t n = std::min<uint64_t>(codes.rows_per_window, codes.rows - r0);
        Window win;
        Outcome o = window_of(dev, codes, r0, n, win);
        if (!o.ok) return {false, std::string(op) + ": " + o.why};
        if (r0 != 0) dev.note_split_dispatch();
        if (!(o = each(win, r0, n)).ok) return o;
    }
    return {};
}

/// `w` of the i8 forms: U8 codes [rows][K] then f32 scales [rows]; the codes planned in windows, the scales bound on their own.
inline Outcome plan_i8_plane(VulkanDevice& dev, const char* op, const Span& w, uint64_t rows, uint64_t K, Rows& codes, Binding& scales, uint64_t& scales_delta) {
    Outcome o = plan_raw_rows(dev, op, "w", Span{w.buf, w.offset, rows * K, Dtype::U8}, Dtype::U8, rows, K, codes);
    if (!o.ok) return o;
    if (w.count < rows * K + rows * 4) return {false, std::string(op) + ": w holds " + std::to_string(w.count) + " bytes, needs " + std::to_string(rows * K + rows * 4)};
    if (w.offset + w.count > w.buf.bytes) return {false, std::string(op) + ": w reaches past its buffer"};
    return region_binding(dev, op, "w scales", Region{w.buf, w.offset + rows * K, rows * 4, 4}, scales, scales_delta);
}

/// The activation (K floats a token) and the result (`rows` a token) of a matvec over `tokens` rows: their bindings in b[0] and b[1].
inline Outcome check_xy(VulkanDevice& dev, const char* op, const Span& x, const Span& y, uint64_t rows, uint64_t K, int tokens, Binding (&b)[2]) {
    Outcome o = check_span(dev, op, "x", x, K * tokens, b[0]);
    if (o.ok) o = check_span(dev, op, "y", y, rows * tokens, b[1]);
    return o;
}

/// The FP8 form's plan: the codes of the matrix in windows of whole rows, the row scales (bf16) bound apart, and the activation and the result. The plain form
/// and the cooperative-matrix form both take it.
inline Outcome plan_fp8_rows(VulkanDevice& dev, const Fp8MatvecArgs& a, Rows& codes, Binding& scales, Binding (&xy)[2]) {
    Outcome o = plan_raw_rows(dev, "matvec_fp8_rows", "codes", a.codes, Dtype::U8, (uint64_t) a.rows, (uint64_t) a.K, codes);
    if (o.ok) o = check_bf16(dev, "matvec_fp8_rows", "scales", a.scales, (uint64_t) a.rows, scales);
    if (o.ok) o = check_xy(dev, "matvec_fp8_rows", a.x, a.y, (uint64_t) a.rows, (uint64_t) a.K, a.tokens, xy);
    return o;
}

}  // namespace basalt::backend::vulkan_detail::ops_detail
