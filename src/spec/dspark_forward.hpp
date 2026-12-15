// src/spec/dspark_forward.hpp - the CPU reference of a DSpark drafter with a Qwen3-style DFlash backbone (2823).
//
// Used by Ergo's drafter (Amazon-FMR/Ergo-dspark) and any DSpark drafter of the same shape. Host memory, float32
// arithmetic over BF16 weights.
//
//   context   for each committed position j: t_j = hidden_norm(fc [h_l1(j) ; ... ; h_ln(j)]) over the tap layers.
//             In draft layer l: Kc = rope(headnorm(k_proj t_j), j), Vc = v_proj t_j.
//   block     rows: the anchor at position pos, then mask rows; block_size rows when sample_from_anchor, else
//             block_size + 1. x = embed(token). Each layer is a Qwen3 block: y = input_norm(x); q, k, v of y, q and k
//             head-normed and rotated (NeoX) at the row's position; a row attends the context positions in its sliding
//             window and the block rows (all of them, or up to itself when the layer is causal); x += o_proj; x +=
//             down(silu(gate(z)) * up(z)), z = post_attention_norm(x). h = norm(x).
//   drafts    draft i from row i (sample_from_anchor) or row i + 1: logits = lm_head(h) + markov_w2 markov_w1[prev],
//             prev = anchor for draft 0, else draft i - 1; the draft is the argmax. Confidence: sigmoid of the
//             confidence head on [h ; markov_w1[prev]].
#pragma once

#include "spec/drafter.hpp"
#include "spec/drafter_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::spec {

/// The target's shared embedding [vocab, hidden] (F32 or BF16) and output head [vocab, hidden] (BF16 or F32).
struct SharedHead {
    const void* embed = nullptr;
    bool embed_bf16 = false;
    const void* lm_head = nullptr;
    bool lm_head_bf16 = true;
    int vocab = 0, hidden = 0;
};

class DSparkCpuDrafter : public Drafter {
public:
    /// Loads the drafter's weights (kept as BF16) and notes the target's shared embedding and head.
    static std::unique_ptr<DSparkCpuDrafter> load(const DSparkDrafter& d, const SharedHead& shared, std::string& err);
    ~DSparkCpuDrafter() override;
    const DrafterDecl& decl() const override;
    int tap_width() const override;
    bool commit(const float* taps, int n_rows, int64_t pos0, std::string& err) override;
    bool draft(int32_t anchor, int64_t pos, DraftBlock& out, std::string& err) override;
    /// The block's normed hidden states [rows, hidden] of the last draft() call, for comparison with a reference.
    const std::vector<float>& last_hidden() const;
    /// The base logits [drafts, vocab] before the Markov bias, of the last draft() call.
    const std::vector<float>& last_base_logits() const;
    int block_rows() const;

private:
    DSparkCpuDrafter();
    std::unique_ptr<struct DSparkImpl> impl_;
};

}  // namespace basalt::spec
