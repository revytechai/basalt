// basalt/core/expert_peer.hpp - the seam between a model's MoE dispatch and a helper that computes part of a layer's
// routed experts: today the second card (core::PeerExperts), next a basalt worker on another node over the expert link
// (core/expert_link.hpp). CUDA-free on purpose, so a remote peer and its tests build without the toolkit.
//
// Contract, per MoE layer and verify window: launch() starts the peer's share, the entries i with kind[i] == kExpertKindPeer of
// (ids, n_tok x k), for x = n_tok rows of n_embd floats; finish() waits for it and writes row i (entry i, n_embd floats)
// into out. With out given to launch (pinned, mapped host rows) the peer writes there itself and finish only waits.
// has() says whether the peer holds (layer, expert) now; the adaptive-tier calls move experts between windows only.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {

/// The kind value that gives an entry to the peer (the other kinds are the main card's and the CPU's).
inline constexpr int32_t kExpertKindPeer = 2;
/// Every kind an entry can have, the CPU's being the lowest: -1 the CPU, 0 this card, 1 over PCIe, 2 the peer, 3 the peer's scratch slot.
inline constexpr int32_t kExpertKindLowest = -1, kExpertKindHighest = 3;

/// Whether (layer, expert) names an expert of a model of n_layers x n_expert: true only for a pair a table of that size can be indexed with.
inline constexpr bool expert_in_model(int64_t layer, int64_t expert, int64_t n_layers, int64_t n_expert) {
    return layer >= 0 && layer < n_layers && expert >= 0 && expert < n_expert;
}

class ExpertPeer {
public:
    virtual ~ExpertPeer() = default;

    /// Any two numbers may be asked, from the wire too: false for a pair outside the model.
    virtual bool has(int64_t layer, int64_t expert) const = 0;
    virtual bool launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                        std::string& err, float* out = nullptr) = 0;
    virtual bool finish(float* out, std::string& err) = 0;

    virtual bool adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err) = 0;
    virtual void apply_pending(bool wait) = 0;
    virtual bool has_pending() const = 0;
    virtual void close() = 0;

    /// True while a launch given out rows may still be writing them (the dispatch must not clear those rows).
    virtual bool launched_direct() const = 0;
    /// The most entries (n_tok x k) one launch takes; a wider window's peer entries run on the main side instead.
    virtual int64_t max_entries() const = 0;
};

}  // namespace basalt::core
