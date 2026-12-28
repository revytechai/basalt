// include/basalt/models/qwen4a3b/offload_profile.hpp - Qwen4-35B-A3B for the offload layer: the geometry its pack must have (a PackProfile) and the
// constants of the n-gram hash the published pack states. Data only: the readers of include/basalt/offload take these as arguments.
#pragma once

#include "basalt/offload/pack_profile.hpp"
#include "basalt/offload/pack_reader.hpp"

namespace basalt::offload {

/// Qwen4-35B-A3B. Citations are to the tree at the base of this stack:
///   n_embd 2048, heads 16, gdn_v_heads 32, idx_head_dim 128, ff 512, hc_rank 256: include/basalt/models/qwen4exp/shape.hpp:23 (kA3b)
///   qsa_interval 4:                      include/basalt/models/qwen4exp/decode/layout.hpp:30
///   gdn_head_dim 128, gdn_k_heads 16:    layout.hpp:33-34
///   n_head_kv 2, head_dim 256:           layout.hpp:42-43 (docs/models/qwen4-35b-a3b.md:55 states 2 KV heads of 256)
///   idx_heads 4, idx_top_k 2048, idx_block 4, n_rot 64: layout.hpp:44, 46-48
///   hc_streams 4:                        layout.hpp:51
///   ple_layer 1, ple_eos 248044:         layout.hpp:72, 74
///   ple_heads 16:                        include/basalt/models/qwen4exp/kernels/ngram.hpp:43 (PLE_N_HEADS); ple_dim = n_embd / 16 = 128,
///                                        the check at src/models/qwen4exp/meta.hpp:126
///   vocab 248320:                        src/models/qwen4exp/meta.hpp:172
///   n_layers 40, n_expert 256, n_expert_used 8: the pack's own metadata (src/models/qwen4exp/meta.hpp:42-43, 55, 56), stated by
///                                        docs/models/qwen4-35b-a3b.md:55-57 (40 layers, 30 gated delta-net and 10 sparse attention,
///                                        256 routed experts, top-8); the shipped profile is data/profiles/qwen4exp-40x256.prof
inline constexpr PackProfile kQwen4A3b = {"Qwen4-35B-A3B", "qwen4exp", 40, 4, 256, 8, 2048, 16, 256, 2, 32, 16, 128, 128, 4, 2048, 4,
                                          512, 4, 256, 64, 248320, 1, 128, 16, 248044, "qwen4exp-40x256.prof"};

/// The fewest positions the KV cache may hold: the indexer selects idx_top_k cells and pools them into blocks of idx_block, so one row's selection spans idx_top_k + idx_block - 1 cells; the cache is
/// paged in fours, so the fewest is that width in whole fours. The sizing's floor and the model's own check read it from here, so there is one number and not two.
inline int min_context_cells(const PackProfile& p) {
    const int64_t width = p.idx_top_k + p.idx_block - 1;
    return (int) ((width + 3) / 4 * 4);
}

/// The published pack's own n-gram hash constants (src/models/qwen4exp/kernels/ngram.cpp:35-58), for tests and for a pack that states none.
inline PleConsts ple_published_consts() {
    PleConsts c;
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[kPleHeads] = {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                                       20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[kPleHeads] = {0,         20000003,  40000026,  60000059,  80000106,  100000165, 120000228, 140000297,
                                        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < kPleHeads; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    c.eos = 248044;
    return c;
}

}  // namespace basalt::offload
