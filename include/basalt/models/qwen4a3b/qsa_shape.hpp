// include/basalt/models/qwen4a3b/qsa_shape.hpp - Qwen4-35B-A3B's sparse-attention (QSA) layer geometry, as data for the tests and the readers of the backend
// layer's QSA ops (the ops take every one of these as an argument and name no model). Citations are to the tree at the base of this stack:
//   n_head 24 query heads is the engine's QsaShapes default, n_head_kv 2, head_dim 256, n_rot 64, idx_n_head 4, idx_dim 128, idx_block 4, idx_top_k 2048,
//   page_size 4: include/basalt/models/qwen4exp/kernels/qsa.hpp:qsa_real_shapes (the shape table: qwen4exp/shape.hpp:23 kA3b has 16 attention heads of 256,
//   the 24 is Flash-Next's: the ops below do not read n_head).
//   the selection width is idx_top_k + idx_block - 1 (qsa.hpp:124-130); the int8 KV pool's scale covers 64 values (kv_q8.hpp:5-11).
#pragma once

#include <cstdint>

namespace basalt::models::qwen4a3b {

struct QsaShape {
    int n_head_kv, head_dim, n_rot, idx_n_head, idx_dim, idx_block, idx_top_k, page_size;
    /// min(n_kv, idx_top_k + idx_block - 1): the cells a query's selection holds
    constexpr int64_t selection_width(int64_t n_kv) const {
        const int64_t w = (int64_t) idx_top_k + idx_block - 1;
        return n_kv < w ? n_kv : w;
    }
};
inline constexpr QsaShape kQsaShape = {2, 256, 64, 4, 128, 4, 2048, 4};
/// The values of one int8 KV scale (kv_q8.hpp: KV_Q8_GROUP).
inline constexpr int kKvQ8Group = 64;
/// The pooled-keys' tail block that has cells scores this much more than any real block (qsa_select.hpp:8-11).
inline constexpr float kQsaTailBonus = 1e9f;

}  // namespace basalt::models::qwen4a3b
