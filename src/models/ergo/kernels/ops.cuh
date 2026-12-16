// src/models/ergo/kernels/ops.cuh - Amazon Ergo (2823) CUDA kernels: the declarations of kernels/ops.cu, one launcher
// per op of src/models/ergo/ref_ops.hpp in float on the device.  The kernels themselves are in kernels/ops.cu.
#pragma once

#include <cuda_runtime.h>

#include <climits>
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

/// expert_forward_launch straight from an expert's 2-bit copy (q2.hpp, the warm tier): the same up and down kernels
/// reading Q2 rows (9 bytes per 32 values) instead of MXFP4, no dequantized buffer, against q2_expert_forward.  The
/// same refusals and workspace (expert_workspace_floats) as expert_forward_launch.
cudaError_t q2_expert_forward_launch(const uint8_t* q2_blob, int hidden, int ff, const float* x, const float* out_norm,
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

/// The device pointers of one MoE branch, laid out as ref::MoeWeights describes (same shapes, device memory).
struct MoeDevice {
    int hidden = 0, ff = 0, shared_ff = 0, n_expert = 0, top_k = 0;
    float scaling = 1.0f, eps = 1e-6f;
    const uint16_t* gate = nullptr;
    const float* bias = nullptr;
    const uint8_t* blobs = nullptr;
    uint64_t blob_stride = 0;
    const float* out_norm = nullptr;
    const uint16_t* up_sh = nullptr;
    const uint16_t* down_sh = nullptr;
    const float* sh_norm = nullptr;
};

/// The floats moe_branch_launch needs as device scratch.
inline int64_t moe_workspace_floats(const MoeDevice& m) {
    return (int64_t) m.n_expert + 2 * (int64_t) m.top_k + (int64_t) m.top_k * m.hidden +
           expert_workspace_floats(m.hidden, m.ff) + (int64_t) m.shared_ff + 2 * (int64_t) m.hidden;
}

/// ref::moe_branch on `stream` for a single input vector, in this order. bf16_matvec_launch for the router's logits (float), router_topk_launch,
/// a copy of the top_k picks to the host (the stream is synchronized there: the picked blobs are chosen on the
/// host), expert_forward_launch per pick, the shared expert (bf16_matvec_launch, relu^2, bf16_matvec_launch,
/// rms_norm_launch, BF16 rounding) and the combine out = bf16(bf16(sum_k w_k * expert_k) + shared), the sum in float
/// in pick order.  idx and weight (host, [top_k]) get the picks (a top_k past n_expert picks every expert).  top_k,
/// n_expert, hidden and ff are held to the router's and the expert kernels' bounds and shared_ff to int grid sizes;
/// every pointer and geometry is checked before the first launch, and every pick from the router before the first
/// expert launch.  A later launch failure returns with the earlier launches still queued on the stream: sync it before
/// reusing the buffers.  On the seeded test inputs each output is within one BF16 ulp of ref::moe_branch; where the
/// routed sum nearly cancels the shared expert the two roundings (float against double) can differ by more.
cudaError_t moe_branch_launch(const MoeDevice& m, const float* x, float* out, float* workspace, int32_t* idx,
                              float* weight, cudaStream_t stream);

/// ref::attention_decode on the device, one block per query head: the scores of the allowed positions (BF16-rounded
/// dot product times scale, rounded again) into `workspace` ([n_heads x n_pos] floats), a block max and sum, the
/// weights rounded to BF16, then out = bf16(weights @ v), all in float (the reference takes them in double).
/// q is [n_heads x head_dim], k and v [n_pos x n_kv x head_dim]; window <= 0 means a global layer.
/// A null pointer, a non-positive count or n_kv not dividing n_heads launches nothing and returns
/// cudaErrorInvalidValue.
struct AttnDecodeShape {
    int n_heads = 0, n_kv = 0, head_dim = 0, n_pos = 0, window = 0;   // window <= 0: a global layer
    float scale = 1.0f;
};
cudaError_t attention_decode_launch(const AttnDecodeShape& a, const float* q, const float* k, const float* v,
                                    float* out, float* workspace, cudaStream_t stream);

/// ref::rope on the device, in place over n_rows rows of head_dim values at position pos: a thread per (row, pair),
/// the angle, cos and sin in double rounded to float, the rotation in double rounded to BF16, as the reference's.
/// A null pointer, a non-positive count or an odd head_dim launches nothing and returns cudaErrorInvalidValue.
cudaError_t rope_launch(float* v, int n_rows, int head_dim, int pos, double theta, cudaStream_t stream);

/// The device weights and geometry of one attention branch, laid out as ref::AttnWeights describes.
struct AttnDevice {
    int hidden = 0, n_heads = 0, n_kv = 0, head_dim = 0, window = 0;   // window <= 0: global attention
    int n_pos = 0;       // rows in k_cache and v_cache, and the workspace capacity; pos must be below it
    bool rope = false;   // RoPE on q and the new k row, independent of window (Ergo: both on the local layers)
    float eps = 1e-6f;
    double theta = 10000.0;
    const uint16_t* qkv = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const uint16_t* wo = nullptr;
};

/// The floats attention_branch_launch needs as device scratch for a cache of a.n_pos rows.
inline int64_t attention_branch_workspace_floats(const AttnDevice& a) {
    const int64_t n_pos = a.n_pos;
    const int64_t nq = (int64_t) a.n_heads * a.head_dim, nk = (int64_t) a.n_kv * a.head_dim;
    return (nq + 2 * nk) + 2 * nq + (int64_t) a.n_heads * n_pos;
}

/// ref::attention_branch on `stream` at position pos: bf16_matvec_launch for qkv (rounded), rms_norm_launch per head
/// and BF16 rounding for q and k (k and v land in row pos of the device caches), rope_launch when a.rope,
/// attention_decode_launch over rows 0..pos and bf16_matvec_launch for the output (rounded).  Every pointer and
/// geometry is checked before the first launch; a null pointer, a non-positive count, a pos outside 0..n_pos-1, a qkv width past INT_MAX, n_kv
/// not dividing n_heads or an odd head_dim launches nothing and returns cudaErrorInvalidValue.
cudaError_t attention_branch_launch(const AttnDevice& a, const float* x, float* k_cache, float* v_cache, int pos,
                                    float* out, float* workspace, cudaStream_t stream);

/// ref::dense_ffn on `stream`: bf16_matvec_launch for up (rounded), relu^2 rounded to BF16, bf16_matvec_launch for
/// down (rounded).  `workspace` holds dense_ff floats.  A null pointer or a non-positive count launches nothing and
/// returns cudaErrorInvalidValue.
cudaError_t dense_ffn_launch(const uint16_t* up, const uint16_t* down, int hidden, int dense_ff, const float* x,
                             float* out, float* workspace, cudaStream_t stream);


/// The device pointers of one layer: the same fields and shapes as ref::LayerWeights (device memory), with the six
/// norm and gate vectors of ref::LayerNorms flattened into the struct, each [hidden] floats.
struct LayerDevice {
    int hidden = 0;
    float eps = 1e-6f;
    const float* attn_norm = nullptr;
    const float* attn_post_norm = nullptr;
    const float* attn_gate = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_post_norm = nullptr;
    const float* ffn_gate = nullptr;
    AttnDevice attn;    // attn.hidden must equal hidden; attn.n_pos is the layer's cache rows
    int dense_ff = 0;   // > 0: a dense layer (up, down); 0: an MoE layer (moe, whose hidden must equal hidden)
    const uint16_t* up = nullptr;
    const uint16_t* down = nullptr;
    MoeDevice moe;
};

/// Where an MoE layer's picks go (host): idx and weight each hold capacity entries, at least the layer's top_k; a
/// dense layer takes none.
struct MoePicks {
    int32_t* idx = nullptr;
    float* weight = nullptr;
    int capacity = 0;
};

/// A device scratch buffer and its length in floats, so a launcher can refuse one that is too short.
struct DeviceSpan {
    float* p = nullptr;
    int64_t floats = 0;
};

/// The [hidden] vectors at the front of layer_step_launch's scratch: x, the branch output, and the gated
/// residual's two (its output is copied back into h, because residual_gate_launch must not alias residual and out).
inline constexpr int kLayerFixedVectors = 4;

/// The floats layer_step_launch needs as device scratch: kLayerFixedVectors [hidden] vectors and the larger
/// branch's scratch.
inline int64_t layer_workspace_floats(const LayerDevice& L) {
    const int64_t attn = attention_branch_workspace_floats(L.attn);
    const int64_t ffn = L.dense_ff > 0 ? (int64_t) L.dense_ff : moe_workspace_floats(L.moe);
    return kLayerFixedVectors * (int64_t) L.hidden + (attn > ffn ? attn : ffn);
}

/// ref::layer_step on the given stream: rms_norm_launch and BF16 rounding, attention_branch_launch, the gated
/// residual (rms_norm_launch, residual_gate_launch, h overwritten), rms_norm_launch and BF16 rounding,
/// dense_ffn_launch or moe_branch_launch (which synchronizes the stream for its picks), the gated residual.  h
/// [hidden] is updated in place.  The layer's own inputs (h, both caches, the norm pointers, hidden matching the
/// branches', pos inside the cache, a workspace of at least layer_workspace_floats(L), up and down on a dense layer,
/// picks on an MoE layer) are checked before the first launch and refused with cudaErrorInvalidValue, h untouched.  After any other failure (a branch launcher's own refusal or a
/// launch error) earlier launches may be queued: synchronize the stream and treat h and the caches as undefined.
cudaError_t layer_step_launch(const LayerDevice& L, float* h, float* k_cache, float* v_cache, int pos,
                              DeviceSpan workspace, MoePicks picks, cudaStream_t stream);

/// ref::embed on the device: h = token_embd[id] ([hidden] floats) from embd [vocab x hidden] BF16.
/// A null pointer, a non-positive hidden or vocab, or an id outside 0..vocab-1 launches nothing and returns
/// cudaErrorInvalidValue.
cudaError_t embed_launch(const uint16_t* embd, int hidden, int vocab, int id, float* h, cudaStream_t stream);

/// The model's head (output_norm and output), device memory: out_w [vocab x hidden] BF16, norm_w [hidden].
struct HeadDevice {
    int hidden = 0, vocab = 0;
    float eps = 1e-6f;
    const uint16_t* out_w = nullptr;
    const float* norm_w = nullptr;
};

/// The floats lm_head_launch needs as device scratch: the normed, rounded input.
inline int64_t head_workspace_floats(const HeadDevice& d) { return d.hidden; }

/// ref::lm_head on the stream: rms_norm_launch, BF16 rounding, bf16_matvec_launch unrounded into logits [vocab].
/// A null pointer, a non-positive hidden or vocab, or a workspace shorter than head_workspace_floats launches
/// nothing and returns cudaErrorInvalidValue.
cudaError_t lm_head_launch(const HeadDevice& d, const float* h, float* logits, DeviceSpan workspace,
                           cudaStream_t stream);

/// argmax_launch's block width: one block covers any n by striding.
inline constexpr int kArgmaxThreads = 1024;

/// ref::argmax on the device, one block: the index of the largest of v [n] into *out (device), the lower index on a
/// tie, a NaN never winning, -1 when every value is NaN.  A null pointer, a non-positive n or an n past
/// INT_MAX - 1024 (the stride would overflow the int index) launches nothing and returns cudaErrorInvalidValue.
cudaError_t argmax_launch(const float* v, int n, int32_t* out, cudaStream_t stream);

/// Every layer's K and V caches in two allocations: layer l's rows are [n_pos x row_floats] at l * n_pos *
/// row_floats, contiguous and disjoint, so a layer's slice is what layer_step_launch takes as k_cache and v_cache.
struct KvCache {
    float* k = nullptr;
    float* v = nullptr;
    int n_layers = 0, n_pos = 0, row_floats = 0;   // row_floats = n_kv * head_dim
};

/// The floats each of KvCache's k and v needs; 0 for a non-positive count or a size past int64.
inline int64_t kv_cache_floats(int n_layers, int n_pos, int row_floats) {
    if (n_layers <= 0 || n_pos <= 0 || row_floats <= 0) return 0;
    const int64_t per_layer = (int64_t) n_pos * row_floats;
    if (per_layer > INT64_MAX / n_layers) return 0;
    return per_layer * n_layers;
}

/// Layer l's offset into either of KvCache's arrays, or -1 for a layer outside 0..n_layers-1, a non-positive count,
/// or a cache whose size would overflow int64 (both the cases where kv_cache_floats returns 0).
inline int64_t kv_layer_offset(const KvCache& c, int layer) {
    if (layer < 0 || layer >= c.n_layers || kv_cache_floats(c.n_layers, c.n_pos, c.row_floats) == 0) return -1;
    return (int64_t) layer * c.n_pos * c.row_floats;
}

/// Layer l's K rows, or null for an unset cache or an offset kv_layer_offset refuses.
inline float* kv_layer_k(const KvCache& c, int layer) {
    const int64_t at = kv_layer_offset(c, layer);
    return c.k && at >= 0 ? c.k + at : nullptr;
}

/// Layer l's V rows, or null for an unset cache or an offset kv_layer_offset refuses.
inline float* kv_layer_v(const KvCache& c, int layer) {
    const int64_t at = kv_layer_offset(c, layer);
    return c.v && at >= 0 ? c.v + at : nullptr;
}

/// A whole model on the device: the embedding, n_layers layers (a host array of LayerDevice), the head and every
/// layer's KV cache.  kv.n_layers must equal n_layers, and each layer's attention must match kv's rows and positions.
struct ModelDevice {
    int hidden = 0, vocab = 0;
    const uint16_t* embd = nullptr;          // [vocab x hidden] BF16, device
    const LayerDevice* layers = nullptr;     // host array [n_layers]
    int n_layers = 0;
    HeadDevice head;
    KvCache kv;
};

/// The floats decode_step_launch needs as device scratch: the residual stream [hidden], then the larger of every
/// layer's and the head's scratch.
inline int64_t decode_workspace_floats(const ModelDevice& m) {
    int64_t most = head_workspace_floats(m.head);
    for (int l = 0; m.layers && l < m.n_layers; ++l) {
        const int64_t w = layer_workspace_floats(m.layers[l]);
        if (w > most) most = w;
    }
    return (int64_t) m.hidden + most;
}

/// ref::decode_step on the stream: embed_launch, layer_step_launch per layer on its kv_layer_k / kv_layer_v slice,
/// lm_head_launch into logits [vocab] and argmax_launch into *pick (device).  picks is the host scratch every MoE
/// layer writes its picks into (capacity at least the widest MoE layer's top_k, checked).  The model's wiring (every
/// layer and the head as their own launchers check them, the KV cache geometry agreeing, hidden and vocab), token and pos, and the workspace length are checked before the first launch
/// and refused with cudaErrorInvalidValue; after any other failure synchronize the stream and treat the caches and
/// outputs as undefined.
cudaError_t decode_step_launch(const ModelDevice& m, int token, int pos, DeviceSpan workspace, MoePicks picks,
                               float* logits, int32_t* pick, cudaStream_t stream);
/// A verify window (2823): the anchor token and the drafted tokens after it, n rows in all, run at positions pos ..
/// pos + n - 1.
struct VerifyWindow {
    const int32_t* tokens = nullptr;   // host [n]
    int n = 0;
    int pos = 0;
};

/// What verify_window_launch hands back, all host memory.  picks is [n] (required): the greedy token after each row.
/// taps, when n_taps > 0, is [n, n_taps * hidden] and tap_layers [n_taps]: row r's residual stream after each layer of
/// tap_layers (0-based layer indices, each below n_layers), in tap order; n_taps 0 reports no taps and n_taps < 0 is
/// refused.  moe_idx and top_k_cap come together: both unset (moe_idx null, top_k_cap 0) reports no routed experts;
/// both set reports [n_layers, n, top_k_cap], the routed experts of row r in layer l, -1 past the layer's top_k and on
/// every row of a dense layer, and top_k_cap must be at least the widest MoE layer's top_k.  One set without the other
/// is refused.
struct VerifyOutput {
    int32_t* picks = nullptr;
    const int* tap_layers = nullptr;
    int n_taps = 0;
    float* taps = nullptr;
    int32_t* moe_idx = nullptr;
    int top_k_cap = 0;
};

/// The floats verify_window_launch needs as device scratch for a window of n rows: the residual streams of the
/// first n - 1 rows, then decode_workspace_floats(m) (the last row's residual stream and the larger branch's scratch).
inline int64_t verify_workspace_floats(const ModelDevice& m, int n) {
    return (int64_t) (n > 0 ? n - 1 : 0) * m.hidden + decode_workspace_floats(m);
}

/// The k-token verify pass on the stream: the target checks a window's rows in one pass over the layers.  Every row is
/// embedded, then the layers run in order with every row passing layer l before layer l + 1 (so the routed experts of
/// the whole window are known per layer), each row on its own position's KV rows, and the head and the greedy pick
/// are taken per row.  The picks are those of n decode_step_launch calls on the same tokens.  `logits` is [vocab] and
/// `d_picks` [n] int32, both device scratch; moe_scratch is the host buffer every MoE layer writes one row's routed
/// experts into (decode_step_launch's MoePicks).  Every input is checked before the first launch (the model, the
/// window inside the cache, every token inside the vocabulary, the tap layers, the output buffers and the pairing of
/// moe_idx with top_k_cap, a null logits, d_picks or workspace, the workspace length) and refused with
/// cudaErrorInvalidValue, nothing launched.  The stream is synchronized before a successful return, so every host
/// output is complete.  After any other failure synchronize the stream and treat the caches and outputs as undefined.
cudaError_t verify_window_launch(const ModelDevice& m, const VerifyWindow& w, DeviceSpan workspace, MoePicks moe_scratch,
                                 float* logits, int32_t* d_picks, const VerifyOutput& out, cudaStream_t stream);

/// q2.hpp's q2_dequant_row on the device: n values (a whole number of 32-value Q2 blocks, 9 bytes each) of q2 into
/// out, level * 2^(s - 127) exactly as the CPU reference.  A null pointer, an n that is not positive or not whole
/// blocks, or an n past INT_MAX launches nothing and returns cudaErrorInvalidValue.
cudaError_t q2_dequant_launch(const uint8_t* q2, int64_t n, float* out, cudaStream_t stream);
}  // namespace basalt::models::ergo
