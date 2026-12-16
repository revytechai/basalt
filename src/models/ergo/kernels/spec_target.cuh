// src/models/ergo/kernels/spec_target.cuh - the Ergo model on the GPU as the speculative loop's target (2823).
//
// ErgoVerifier gives spec::Verifier (src/spec/spec_run.hpp) the k-token verify pass of verify_window_launch: a runner
// that has the model on the device builds one of these and passes it to spec::run_with_spec. It owns the device scratch a
// window needs (sized for the widest window set up at creation), reports the tapped rows a drafter commits, and keeps
// the routed experts of the last window so the expert union of any layer can be asked for.
#pragma once

#include "models/ergo/kernels/ops.cuh"
#include "spec/spec_run.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::ergo {

class ErgoVerifier : public spec::Verifier {
public:
    /// The model must stay alive (and its layers array with it) as long as the verifier. tap_layers are the 0-based
    /// layers whose residual streams a drafter wants (empty: none, and no drafter can be used); max_rows is the
    /// widest window (the anchor and the most drafts) that will be run. Null with err set for a model that is not set
    /// up, a tap layer outside it, a window of no rows or a failed allocation.
    static std::unique_ptr<ErgoVerifier> create(const ModelDevice& m, int max_rows, std::vector<int> tap_layers,
                                                std::string& err);
    ~ErgoVerifier() override;
    ErgoVerifier(const ErgoVerifier&) = delete;
    ErgoVerifier& operator=(const ErgoVerifier&) = delete;

    int tap_width() const override;
    int64_t capacity() const override;
    bool verify(const int32_t* tokens, int n, int64_t pos, std::vector<int32_t>& picks, std::vector<float>& taps,
                std::string& err) override;

    /// The experts the last window needs in one layer: the union of its rows' router picks, each expert once with the
    /// rows that use it (spec::expert_union). Empty for a dense layer. False, with err, before any window has run or
    /// for a layer outside the model.
    bool layer_expert_union(int layer, std::vector<spec::ExpertUse>& out, std::string& err) const;

private:
    explicit ErgoVerifier(const ModelDevice& m);
    ModelDevice m_;
    int max_rows_ = 0;
    int top_k_cap_ = 0;
    int window_rows_ = 0;                  // rows of the last window, 0 before the first
    std::vector<int> tap_layers_;
    std::vector<int32_t> experts_;         // [n_layers, window_rows, top_k_cap] of the last window
    std::vector<int32_t> scratch_idx_;     // the router picks of one row, the layers' shared host scratch
    std::vector<float> scratch_weight_;
    int64_t ws_floats_ = 0;
    float* d_ws_ = nullptr;
    float* d_logits_ = nullptr;
    int32_t* d_picks_ = nullptr;
};

}  // namespace basalt::models::ergo
