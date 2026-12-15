// src/models/ergo/kernels/ops.cuh - Amazon Ergo (2823) CUDA kernels: the declarations of kernels/ops.cu, one launcher
// per op of src/models/ergo/ref_ops.hpp in float on the device.  The kernels themselves are in kernels/ops.cu.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::ergo {

/// ref::rms_norm, one block per row: out[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w.  The squares are accumulated in
/// float by a block reduction in a fixed order (the reference accumulates them in double), and the division and the
/// product with w are separate IEEE operations, as the reference's are.  x and out are [n_rows, n], w is [n].
/// A null pointer or a non-positive n_rows / n launches nothing and returns cudaErrorInvalidValue.
cudaError_t rms_norm_launch(const float* x, const float* w, int n_rows, int n, float eps, float* out,
                            cudaStream_t stream);

/// ref::residual_gate, elementwise over n values: out[i] = sigmoid(w[i]) * branch[i] + sqrt(1 + sigmoid(w[i])) *
/// exp(-softplus(w[i]) / 2) * residual[i], the softplus taken as log1p(exp(-|w|)) + max(w, 0) so that neither tail
/// overflows, and the whole expression in float (the reference takes it in double).
/// A null pointer or a non-positive n launches nothing and returns cudaErrorInvalidValue.
cudaError_t residual_gate_launch(const float* branch, const float* residual, const float* w, int64_t n, float* out,
                                 cudaStream_t stream);

/// ref::route, one block per token: the scores are sigmoid(logits), the pick is the top_k by (score + bias) with a
/// tie going to the lower index, and the weights are the picked scores over their sum, times `scaling`, rounded to
/// BF16, in pick order.  logits is [n_tokens, n_expert], bias [n_expert], idx and weight [n_tokens, top_k]; a top_k
/// larger than n_expert picks every expert and leaves the rest of the row unwritten, as the reference does.
/// n_expert <= 1024 and top_k <= 32, and the block's experts live in dynamic shared memory.
/// A null pointer, a non-positive count or a geometry beyond those bounds launches nothing and returns
/// cudaErrorInvalidValue.
cudaError_t router_topk_launch(const float* logits, const float* bias, int n_tokens, int n_expert, int top_k,
                               float scaling, int32_t* idx, float* weight, cudaStream_t stream);

/// The up half of ref::expert_forward, one warp per up row: y[i] = relu^2(bf16(up_row_i . x)) for the ff up rows of
/// `blob`, each an MXFP4 row of `hidden` values (ref::mxfp4_dequant_row: 17 bytes per 32 values, the first byte an
/// E8M0 scale of 2^(e - 127), the next 16 bytes holding value j in the low nibble of byte 1 + j and value j + 16 in
/// its high nibble).  x is held in shared memory, so hidden <= 8192; the dot product accumulates in float over a warp
/// (the reference accumulates it in double, serially).
/// A null pointer, a non-positive count, a hidden that is not a multiple of 32 or one beyond the shared memory
/// launches nothing and returns cudaErrorInvalidValue.
cudaError_t mxfp4_expert_up_launch(const uint8_t* blob, int hidden, int ff, const float* x, float* y,
                                   cudaStream_t stream);

/// The down half of ref::expert_forward, one warp per down row: z[j] = bf16(down_row_j . y) for the hidden down rows
/// of `blob`, each an MXFP4 row of `ff` values in the layout mxfp4_expert_up_launch describes.  `blob` is the whole
/// expert blob: the down rows start after the ff up rows.  y is held in shared memory, so ff <= 8192.
/// A null pointer, a non-positive count, a width that is not a multiple of 32 or an ff beyond the shared memory
/// launches nothing and returns cudaErrorInvalidValue.
cudaError_t mxfp4_expert_down_launch(const uint8_t* blob, int hidden, int ff, const float* y, float* z,
                                     cudaStream_t stream);

/// ref::bf16_round in place over n values: the last loop of ref::expert_forward, which rounds the expert's
/// normalized output.  A null pointer or a non-positive n launches nothing and returns cudaErrorInvalidValue.
cudaError_t bf16_round_launch(float* v, int64_t n, cudaStream_t stream);

/// The floats expert_forward_launch needs as scratch, device memory: y [ff] then z [hidden].
inline int expert_workspace_floats(int hidden, int ff) { return hidden + ff; }

/// ref::expert_forward on `stream`: mxfp4_expert_up_launch, mxfp4_expert_down_launch, rms_norm_launch over the
/// hidden z and bf16_round_launch over its output, so out = bf16(rms_norm(bf16(down @ relu^2(bf16(up @ x))))).
/// `workspace` holds expert_workspace_floats(hidden, ff) floats and must stay untouched until the stream has run
/// the launches (reuse it on the same stream, or after a sync or an event recorded after this call).
/// Every pointer and geometry is checked before the first launch: a refusal queues nothing.
cudaError_t expert_forward_launch(const uint8_t* blob, int hidden, int ff, const float* x, const float* out_norm,
                                  float eps, float* out, float* workspace, cudaStream_t stream);

/// ref::bf16_matvec on the device, one warp per output row: out[r] = W_r . x for a BF16 weight W of n_out rows of
/// n_in values, the dot product accumulated in float over the warp (the reference takes it in double).  With
/// round_bf16 set, for the projections the reference rounds, it is ref::bf16_matvec followed by ref::bf16_round, to
/// within one BF16 ulp (or the float accumulation error, for a row that cancels to near zero), the bound
/// check_bf16_matvec in ops_gpu_test.cu holds it to; without, ref::bf16_matvec alone in float (the router's logits).
/// x is read from global memory, so n_in has no shared-memory bound (the dense ffn_down takes 32768).
/// A null pointer, a non-positive count, or an n_in or n_out so large that the kernel's lane stride or the grid size
/// would overflow int launches nothing and returns cudaErrorInvalidValue.
cudaError_t bf16_matvec_launch(const uint16_t* w, int n_out, int n_in, const float* x, bool round_bf16, float* out,
                               cudaStream_t stream);

}  // namespace basalt::models::ergo
