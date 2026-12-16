// src/models/ergo/kernels/spec_target.cu - the Ergo model on the GPU as the speculative loop's target (2823). See
// spec_target.cuh.
#include "models/ergo/kernels/spec_target.cuh"

#include <algorithm>
#include <utility>

namespace basalt::models::ergo {

namespace {

/// The widest top_k of the model's MoE layers (0 when every layer is dense).
int widest_moe_top_k(const ModelDevice& m) {
    int most = 0;
    for (int l = 0; l < m.n_layers; ++l)
        if (m.layers[l].dense_ff == 0) most = std::max(most, m.layers[l].moe.top_k);
    return most;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("ergo verify: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

ErgoVerifier::ErgoVerifier(const ModelDevice& m) : m_(m) {}

ErgoVerifier::~ErgoVerifier() {
    cudaFree(d_ws_);
    cudaFree(d_logits_);
    cudaFree(d_picks_);
}

std::unique_ptr<ErgoVerifier> ErgoVerifier::create(const ModelDevice& m, int max_rows, std::vector<int> tap_layers,
                                                   std::string& err) {
    if (max_rows < 1) { err = "ergo verify: a window needs at least one row"; return nullptr; }
    if (!m.layers || m.n_layers <= 0 || m.hidden <= 0 || m.vocab <= 0 || m.kv.n_pos <= 0) {
        err = "ergo verify: the model is not set up";
        return nullptr;
    }
    for (int l : tap_layers)
        if (l < 0 || l >= m.n_layers) { err = "ergo verify: tap layer " + std::to_string(l) + " is outside the model"; return nullptr; }
    std::unique_ptr<ErgoVerifier> v(new ErgoVerifier(m));
    v->max_rows_ = max_rows;
    v->tap_layers_ = std::move(tap_layers);
    v->top_k_cap_ = widest_moe_top_k(m);
    v->scratch_idx_.assign((size_t) std::max(v->top_k_cap_, 1), 0);
    v->scratch_weight_.assign(v->scratch_idx_.size(), 0.0f);
    v->ws_floats_ = verify_workspace_floats(m, max_rows);
    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&v->d_ws_), sizeof(float) * (size_t) v->ws_floats_), "workspace", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&v->d_logits_), sizeof(float) * (size_t) m.vocab), "logits", err) ||
        !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&v->d_picks_), sizeof(int32_t) * (size_t) max_rows), "picks", err))
        return nullptr;
    return v;
}

int ErgoVerifier::tap_width() const { return (int) tap_layers_.size() * m_.hidden; }

int64_t ErgoVerifier::capacity() const { return m_.kv.n_pos; }

bool ErgoVerifier::verify(const int32_t* tokens, int n, int64_t pos, std::vector<int32_t>& picks,
                          std::vector<float>& taps, std::string& err) {
    if (n < 1 || n > max_rows_) {
        err = "ergo verify: a window of " + std::to_string(n) + " rows does not fit the " + std::to_string(max_rows_) + " rows set up";
        return false;
    }
    if (pos < 0 || pos > INT32_MAX) { err = "ergo verify: position out of range"; return false; }
    picks.assign((size_t) n, -1);
    taps.assign((size_t) n * (size_t) tap_width(), 0.0f);
    experts_.assign((size_t) m_.n_layers * (size_t) n * (size_t) top_k_cap_, -1);
    window_rows_ = 0;
    VerifyOutput out;
    out.picks = picks.data();
    out.tap_layers = tap_layers_.data();
    out.n_taps = (int) tap_layers_.size();
    out.taps = out.n_taps > 0 ? taps.data() : nullptr;
    out.moe_idx = top_k_cap_ > 0 ? experts_.data() : nullptr;
    out.top_k_cap = top_k_cap_;
    const cudaError_t e = verify_window_launch(m_, {tokens, n, (int) pos}, {d_ws_, ws_floats_},
                                               {scratch_idx_.data(), scratch_weight_.data(), (int) scratch_idx_.size()},
                                               d_logits_, d_picks_, out, nullptr);
    if (e == cudaErrorInvalidValue) { err = "ergo verify: the window was refused (outside the cache or the vocabulary)"; return false; }
    if (!cuda_ok(e, "verify window", err)) return false;
    window_rows_ = n;
    return true;
}

bool ErgoVerifier::layer_expert_union(int layer, std::vector<spec::ExpertUse>& out, std::string& err) const {
    out.clear();
    if (layer < 0 || layer >= m_.n_layers) { err = "ergo verify: layer outside the model"; return false; }
    if (window_rows_ == 0) { err = "ergo verify: no window has run"; return false; }
    if (m_.layers[layer].dense_ff > 0) return true;   // a dense layer routes nothing
    const int top_k = m_.layers[layer].moe.top_k;
    std::vector<int> picks;
    picks.reserve((size_t) window_rows_ * (size_t) top_k);
    for (int r = 0; r < window_rows_; ++r) {
        const int32_t* row = experts_.data() + ((size_t) layer * (size_t) window_rows_ + (size_t) r) * (size_t) top_k_cap_;
        picks.insert(picks.end(), row, row + top_k);
    }
    return spec::expert_union(picks.data(), window_rows_, top_k, out, err);
}

}  // namespace basalt::models::ergo
