// src/backend/vulkan/vk_ops_dense_matrix.cpp - the dense products of a window of activation rows on fp16 cooperative matrices (KernelChoices::dense_matrix): the coding pass
// (dense_code.comp) and, on the coded activations, the int8, the FP8 and the BF16 products (dense_matrix.comp). The plain forms are in vk_ops_dense.cpp.
//
// The form is NOT exact: the cooperative matrix adds the K values in the order the hardware chooses, so a row's bits are not the plain matvec's. What it promises is that a token's
// result does not depend on the other tokens of its window or on its place in it.
#include "vk_ops_dense_rows.hpp"

namespace basalt::backend::vulkan_detail {

using namespace ops_detail;

namespace {

/// The push constants of dense_matrix.comp.
struct MatrixPush {
    uint32_t k, rows, tokens, weights_offset, scales_offset, y_offset, y_stride;
};

/// The push constants of dense_code.comp.
struct CodePush {
    uint32_t tokens, padded, n, x_offset;
};

/// What the matrix form needs of a call: the weights of the matrix in windows of whole rows, the row scales bound apart, the activation and the result.
struct MatrixCall {
    Rows weights;              // the weights of the matrix in windows of whole rows: the codes (the int8 and the FP8 forms) or the BF16 values
    Binding scales, x, y;      // the row scales (the int8 and the FP8 forms), the activations, the results
    uint64_t scales_at = 0;    // the first row's scale, in elements of the scale's dtype
    uint64_t x_offset = 0;     // the first element of the activation
    uint64_t y_offset = 0;     // the first element of the result
    int rows = 0, K = 0, tokens = 0;
    uint32_t scale_bytes = 0;  // the bytes a row's scale takes (4 for the int8 form, 2 for the FP8 one; none for the BF16 form)
    ShaderId shader = ShaderId::Count;
    bool bf16 = false;         // the weights are BF16 values: the row's scale is made in the workgroup, so there is no scales buffer
};

/// The coding pass's arguments: the activation it codes, the scratch it writes, and the shape of the window.
struct CodeCall {
    Binding x;             ///< the activation
    uint64_t x_offset = 0; ///< the first element of the activation
    Binding values;        ///< the scratch: the fp16 values of the coded activations
    Binding scales;        ///< the scratch: a token's scale
    int tokens = 0, K = 0;
    uint32_t per_workgroup = 0;
};

/// The coding pass: the activations of the window into the device's scratch, as the fp16 values and a scale a token.
Outcome code_activations(VulkanDevice& dev, VulkanQueue& q, const CodeCall& c) {
    const uint32_t padded = padded_tokens(c.tokens, c.per_workgroup);
    const CodePush pc{(uint32_t) c.tokens, padded, (uint32_t) c.K, (uint32_t) c.x_offset};
    const Binding b[3] = {c.x, c.values, c.scales};
    return dev.dispatch(q, ShaderId::DenseCode, b, 3, &pc, sizeof pc, padded, 1);
}

/// The product: the coded activations against the matrix's rows, a window of the matrix's rows a dispatch.
Outcome product_rows(VulkanDevice& dev, VulkanQueue& q, const MatrixCall& c, const Binding& values, const Binding& token_scales) {
    const ShaderId shader = c.shader;
    if (shader == ShaderId::Count) return {false, "dense_matrix: the device's kernel plan has no dense matrix kernel (KernelChoices::dense_matrix)"};
    const uint32_t rows_per_wg = matrix_rows_per_workgroup(dev.kernel_plan().dense_matrix_shape), tokens_per_wg = matrix_tokens_per_workgroup(dev.kernel_plan().dense_matrix_shape);
    const uint32_t gy = (uint32_t) ((c.tokens + tokens_per_wg - 1) / tokens_per_wg);
    return for_row_windows(dev, "dense_matrix", c.weights, [&](const Window& win, uint64_t r0, uint64_t n) {
        const uint32_t gx = (uint32_t) ((n + rows_per_wg - 1) / rows_per_wg);   // the window's rows, not the matrix's
        const uint32_t y_at = (uint32_t) (c.y_offset + r0);                      // where the window's first row is in a token's results
        // the weights' offset in bytes: the window's delta is in the weights' own unit (a byte for the codes, two for the BF16 values)
        const uint32_t weights_at = (uint32_t) (win.delta * c.weights.unit);
        const uint32_t scales = (uint32_t) ((c.scales_at + r0) * c.scale_bytes);
        if (c.bf16) {   // the BF16 build: the weights, the coded activations, the tokens' scales and the results (the row's scale is made in the workgroup)
            const Binding b[4] = {win.b, values, token_scales, c.y};
            const MatrixPush pc{(uint32_t) c.K, (uint32_t) n, (uint32_t) c.tokens, weights_at, 0u, y_at, (uint32_t) c.rows};
            return dev.dispatch(q, shader, b, 4, &pc, sizeof pc, gx, gy);
        }
        const Binding b[5] = {win.b, c.scales, values, token_scales, c.y};
        const MatrixPush pc{(uint32_t) c.K, (uint32_t) n, (uint32_t) c.tokens, weights_at, scales, y_at, (uint32_t) c.rows};
        return dev.dispatch(q, shader, b, 5, &pc, sizeof pc, gx, gy);
    });
}

/// The coding pass into the device's scratch, then the product in windows of the matrix's rows.
Outcome run_matrix(VulkanDevice& dev, VulkanQueue& q, const MatrixCall& c) {
    if (c.rows == 0 || c.tokens == 0) return {};
    const uint32_t tokens_per_wg = matrix_tokens_per_workgroup(dev.kernel_plan().dense_matrix_shape);
    const uint64_t padded = padded_tokens(c.tokens, tokens_per_wg);
    const uint64_t scale_bytes = padded * 4, value_bytes = padded * (uint64_t) c.K * 2;
    const uint64_t values_at = align_up(scale_bytes, kScratchAlign);
    Buffer scratch;
    Outcome o = dev.scratch_buffer(values_at + value_bytes, scratch);
    if (!o.ok) return {false, "dense_matrix: " + o.why};
    Binding whole;
    if (!(o = dev.binding_of(scratch, whole)).ok) return {false, "dense_matrix: " + o.why};
    const Binding scales{whole.id, whole.buffer, whole.offset, scale_bytes};
    const Binding values{whole.id, whole.buffer, whole.offset + values_at, value_bytes};
    const CodeCall code{.x = c.x, .x_offset = c.x_offset, .values = values, .scales = scales, .tokens = c.tokens, .K = c.K, .per_workgroup = tokens_per_wg};
    if (!(o = code_activations(dev, vq(q), code)).ok) return o;
    return product_rows(dev, vq(q), c, values, scales);
}

/// The int8 form: the codes of the matrix and their f32 scales a row.
Outcome dense_matrix_i8(VulkanDevice& dev, VulkanQueue& q, Span w, Span x, Span y, int rows, int K, int tokens) {
    Rows codes;
    Binding scales, xy[2];
    uint64_t scales_delta = 0;
    Outcome o = plan_i8_plane(dev, "matvec_i8_rows", w, (uint64_t) rows, (uint64_t) K, codes, scales, scales_delta);
    if (o.ok) o = check_xy(dev, "matvec_i8_rows", x, y, (uint64_t) rows, (uint64_t) K, tokens, xy);
    if (!o.ok) return o;
    const MatrixCall c{codes, scales, xy[0], xy[1], scales_delta, x.offset, y.offset, rows, K, tokens, 4, dev.kernel_plan().dense_matrix_i8, false};
    return run_matrix(dev, vq(q), c);
}

/// The FP8 form: the codes of the matrix and their bf16 scales a row.
Outcome dense_matrix_fp8(VulkanDevice& dev, VulkanQueue& q, const Fp8MatvecArgs& a) {
    Rows codes;
    Binding bs, xy[2];
    Outcome o = plan_fp8_rows(dev, a, codes, bs, xy);
    if (!o.ok) return o;
    const MatrixCall c{codes, bs, xy[0], xy[1], a.scales.offset, a.x.offset, a.y.offset, a.rows, a.K, a.tokens, 2, dev.kernel_plan().dense_matrix_fp8, false};
    return run_matrix(dev, vq(q), c);
}

/// The BF16 form: the matrix's rows of BF16 values (two a word) and the row's scale made in the workgroup.
Outcome dense_matrix_bf16(VulkanDevice& dev, VulkanQueue& q, Span w, Span x, Span y, int rows, int K, int tokens) {
    Rows weights;
    Binding xy[2];
    Outcome o = plan_raw_rows(dev, "matvec_bf16", "w", w, Dtype::BF16, (uint64_t) rows, (uint64_t) K, weights);
    if (o.ok) o = check_xy(dev, "matvec_bf16", x, y, (uint64_t) rows, (uint64_t) K, tokens, xy);
    if (!o.ok) return o;
    const MatrixCall c{weights, {}, xy[0], xy[1], 0, x.offset, y.offset, rows, K, tokens, 0, dev.kernel_plan().dense_matrix_bf16, true};
    return run_matrix(dev, vq(q), c);
}

/// The push constants of head_i8_matrix.comp.
struct HeadMatrixPush {
    uint32_t k, rows, tokens, w_byte_offset, scales_offset, y_offset, y_stride;
};

/// The head's product on the int8 cooperative matrices the plan names: the codes of a window of the head's rows against the coded activations of the window's tokens. The sum of a row and a token is an
/// int32, so the result is the plain kernel's bit for bit.
Outcome head_i8_matrix(VulkanDevice& dev, VulkanQueue& q, const HeadMatrixCall& c) {
    const ShaderId shader = dev.kernel_plan().int8_matrix;
    if (shader == ShaderId::Count) return {false, "head_i8_w8a8: the device's kernel plan has no int8 matrix head (KernelChoices::int8_matrix)"};
    const uint32_t rows_per_wg = matrix_rows_per_workgroup(dev.kernel_plan().int8_matrix_shape);
    const uint32_t tokens_per_wg = matrix_tokens_per_workgroup(dev.kernel_plan().int8_matrix_shape);
    const uint32_t gy = (uint32_t) ((c.tokens + tokens_per_wg - 1) / tokens_per_wg);
    return for_row_windows(dev, "head_i8_w8a8", c.weights, [&](const Window& win, uint64_t r0, uint64_t n) {
        const uint32_t gx = (uint32_t) ((n + rows_per_wg - 1) / rows_per_wg);   // the window's rows, not the head's
        const Binding b[5] = {win.b, c.values, c.token_scales, c.y, c.scales};
        const HeadMatrixPush pc{(uint32_t) c.K, (uint32_t) n, (uint32_t) c.tokens, (uint32_t) win.delta, (uint32_t) (c.scales_at + r0), (uint32_t) (c.y_offset + r0), (uint32_t) c.rows};
        return dev.dispatch(q, shader, b, 5, &pc, sizeof pc, gx, gy);
    });
}

}  // namespace

/// The dense product of a matrix of int8 rows against a window of activation rows, on the cooperative matrices the plan names (KernelChoices::dense_matrix).
Outcome dense_matrix_i8_rows(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K, int tokens) {
    return dense_matrix_i8(vk(d), vq(q), w, x, y, rows, K, tokens);
}

/// The dense product of a matrix of FP8 rows against a window of activation rows, on the cooperative matrices the plan names (KernelChoices::dense_matrix).
Outcome dense_matrix_fp8_rows(Device& d, Queue& q, const Fp8MatvecArgs& a) {
    return dense_matrix_fp8(vk(d), vq(q), a);
}

/// The dense product of a matrix of BF16 rows against a window of activation rows, on the cooperative matrices the plan names (KernelChoices::dense_matrix).
Outcome dense_matrix_bf16_rows(Device& d, Queue& q, Span w, Span x, Span y, int rows, int K, int tokens) {
    return dense_matrix_bf16(vk(d), vq(q), w, x, y, rows, K, tokens);
}

/// The head's product on int8 cooperative matrices (KernelChoices::int8_matrix): the op head_i8_w8a8 calls it when the plan names the kernel.
Outcome head_i8_matrix_rows(Device& d, Queue& q, const HeadMatrixCall& c) { return head_i8_matrix(vk(d), vq(q), c); }

}  // namespace basalt::backend::vulkan_detail
