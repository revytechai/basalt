// include/basalt/offload/pack_profile.hpp - the geometry of a model the layer serves, as a data table.
//
// Every number is taken from the engine's own constants or from the model's published description, and the line that holds it
// is cited, so a change on either side is found by following the citation (tests/offload/pack_reader_test.cpp compares the
// table with the engine's constexpr shape and geometry defaults where the engine's header is plain C++). The table is data: the
// reader takes a profile as an argument, so a second model is one more table, not more code. A model's table lives in that model's own
// header (include/basalt/models/...): shared code names no model (tools/check_model_layering.py).
#pragma once

#include <cstdint>

namespace basalt::offload {

/// What a pack of one model must be. A field is the model's, never a kernel's guess: a pack that states another number is refused
/// with both numbers.
struct PackProfile {
    const char* name;
    const char* arch;              ///< the architecture key prefix of the pack's metadata ("<arch>.block_count", ...)
    int64_t n_layers;
    int64_t qsa_interval;          ///< every qsa_interval-th layer is sparse attention, the rest gated delta-net
    int64_t n_expert;              ///< routed experts a layer
    int64_t n_expert_used;         ///< the router's top-k
    int64_t n_embd;
    int64_t heads;                 ///< attention query heads
    int64_t head_dim;
    int64_t n_head_kv;
    int64_t gdn_v_heads;
    int64_t gdn_k_heads;
    int64_t gdn_head_dim;
    int64_t idx_head_dim;          ///< the indexer's head width
    int64_t idx_heads;
    int64_t idx_top_k;             ///< cells the indexer selects (a whole number of blocks)
    int64_t idx_block;             ///< cells pooled into one indexer key
    int64_t ff;                    ///< routed (and shared) expert width
    int64_t hc_streams;            ///< hyper-connection streams
    int64_t hc_rank;               ///< hyper-connection low rank
    int64_t n_rot;                 ///< rotated channels of an attention head (partial rotary)
    int64_t vocab;
    int64_t ple_layer;             ///< the layer the per-layer n-gram table feeds
    int64_t ple_dim;               ///< a table row's width in values (the hidden size over ple_heads)
    int64_t ple_heads;             ///< rows read for one token
    int64_t ple_eos;               ///< the id that ends a document for the n-gram hash
    const char* profile_file;      ///< the routing profile shipped for the model (data/profiles), n_layers x n_expert
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
    constexpr int64_t gdn_conv_channels() const { return 2 * gdn_head_dim * gdn_k_heads + gdn_head_dim * gdn_v_heads; }
    constexpr int64_t gdn_value_dim() const { return gdn_head_dim * gdn_v_heads; }
};

}  // namespace basalt::offload
