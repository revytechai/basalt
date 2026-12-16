// src/models/ergo/ref_verify.hpp - Amazon Ergo (2823) CPU reference of the k-token verify window, header-only.
//
// A verify window is the anchor token plus up to k drafted tokens, run through the target at consecutive positions.
// The window goes through the model layer by layer: every row passes layer l before any row enters layer l + 1. Row
// r's attention is causal (the cache rows below pos + r, including the rows this window wrote), so the order of the
// rows inside a layer is the order of a decode loop, and the picks are the picks of n decode steps (ref::decode_step).
// Taking the rows layer by layer is what lets the router's picks of every row of a layer be known together: the
// experts the window needs are their union (expert_union in spec/generic_spec.hpp), each read once for the window.
//
// The reference also reports what the speculative loop needs from the target: the hidden state of each row after the
// layers a drafter taps, and every row's routed experts per layer.
#pragma once

#include "models/ergo/ref_ops.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::ergo::ref {

/// What a verify window reports, host memory.
struct WindowOut {
    std::vector<int> picks;      // [n]: the greedy pick after each row
    std::vector<float> taps;     // [n, n_taps * hidden]: row r's hidden state after each tapped layer, in tap order
    std::vector<int> moe_idx;    // [n_layers, n, top_k_cap]: the routed experts of row r in layer l, -1 past the
                                 // layer's top_k and on every row of a dense layer
};

/// The window: tokens[0..n) at positions pos .. pos + n - 1.  tap_layers lists layer indices (0-based, in any order);
/// a tap is the residual stream after that layer has run.  top_k_cap is the widest MoE layer's top_k.
struct WindowIn {
    const int* tokens = nullptr;
    int n = 0;
    int pos = 0;
    const int* tap_layers = nullptr;
    int n_taps = 0;
    int top_k_cap = 0;
};

/// The model's KV caches: layer l's are k[l] and v[l], rows 0..pos-1 filled.
struct CacheRows {
    float* const* k = nullptr;
    float* const* v = nullptr;
};

/// Runs the window on the model's caches and fills `out`.
inline void verify_window(const ModelWeights& m, const WindowIn& w, const CacheRows& kv, WindowOut& out) {
    const int n = w.n, pos = w.pos, n_taps = w.n_taps, top_k_cap = w.top_k_cap;
    const int* const tokens = w.tokens;
    const int* const tap_layers = w.tap_layers;
    float* const* const k_caches = kv.k;
    float* const* const v_caches = kv.v;
    const size_t hidden = (size_t) m.hidden;
    std::vector<float> h((size_t) n * hidden);
    for (int r = 0; r < n; ++r) embed(m.embd, m.hidden, tokens[r], h.data() + (size_t) r * hidden);
    out.taps.assign((size_t) n * (size_t) n_taps * hidden, 0.0f);
    out.moe_idx.assign((size_t) m.n_layers * (size_t) n * (size_t) top_k_cap, -1);
    for (int l = 0; l < m.n_layers; ++l) {
        const int top_k = m.layers[l].dense_ff > 0 ? 1 : m.layers[l].moe.top_k;
        std::vector<int> idx((size_t) top_k);
        std::vector<float> weight((size_t) top_k);
        for (int r = 0; r < n; ++r) {
            float* row = h.data() + (size_t) r * hidden;
            layer_step(m.layers[l], row, k_caches[l], v_caches[l], pos + r, idx.data(), weight.data());
            if (m.layers[l].dense_ff == 0)
                for (int j = 0; j < top_k; ++j)
                    out.moe_idx[((size_t) l * (size_t) n + (size_t) r) * (size_t) top_k_cap + (size_t) j] = idx[(size_t) j];
            for (int t = 0; t < n_taps; ++t)
                if (tap_layers[t] == l)
                    for (size_t j = 0; j < hidden; ++j)
                        out.taps[((size_t) r * (size_t) n_taps + (size_t) t) * hidden + j] = row[j];
        }
    }
    out.picks.assign((size_t) n, -1);
    std::vector<float> logits((size_t) m.vocab);
    for (int r = 0; r < n; ++r) {
        lm_head(m.out_w, m.out_norm, m.hidden, m.vocab, m.eps, h.data() + (size_t) r * hidden, logits.data());
        out.picks[(size_t) r] = argmax(logits.data(), m.vocab);
    }
}

}  // namespace basalt::models::ergo::ref
