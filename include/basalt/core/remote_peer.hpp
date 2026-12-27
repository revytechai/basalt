// basalt/core/remote_peer.hpp - an ExpertPeer whose experts live in another basalt process, reached over the expert
// link (core/expert_link.hpp), and the worker loop that serves a local ExpertPeer to it.
//
// Per launch the main side sends one frame (kind kLaunch): a fixed header (layer, n_tok, k, n_embd), x, ids and kind.
// The worker runs its local peer's launch and finish and answers with one frame (kind kRows) holding the rows of the
// entries with kind kExpertKindPeer, in entry order; finish on the main side scatters them into out. Rows travel as raw floats, so
// they are bit-identical to the worker's own. A refusal on the worker comes back as a kError frame with its reason.
// Which experts the worker holds is fixed at construction for now; the adaptive tier does not move experts over the
// link yet (adapt refuses), which leaves the main card's own tier adapting as before.
// The frame is the host's own byte order; both nodes are little-endian (Arm64 and x64), which this states.
#pragma once

#include "basalt/core/expert_link.hpp"
#include "basalt/core/expert_peer.hpp"

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <bit>

namespace basalt::core {

static_assert(std::endian::native == std::endian::little, "the remote peer's frames are little-endian");

class RemotePeer final : public ExpertPeer {
public:
    static constexpr uint32_t kLaunch = 1, kRows = 2, kError = 3, kClose = 4;
    static constexpr int64_t kMaxEntries = 1 << 16;   ///< entries (n_tok x k) in one launch frame

    RemotePeer(link::Channel& ch, std::set<std::pair<int64_t, int64_t>> held, int64_t n_embd)
        : ch_(ch), held_(std::move(held)), n_embd_(n_embd) {}

    bool has(int64_t layer, int64_t expert) const override { return held_.count({layer, expert}) != 0; }
    bool launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                std::string& err, float* out = nullptr) override;
    bool finish(float* out, std::string& err) override;
    bool adapt(const float*, const int32_t*, int, std::string& err) override {
        err = "the adaptive tier does not move experts over the expert link yet";
        return false;
    }
    void apply_pending(bool) override {}
    bool has_pending() const override { return false; }
    void close() override;
    bool launched_direct() const override { return false; }   // the rows land at finish, never during the window
    int64_t max_entries() const override { return kMaxEntries; }

private:
    link::Channel& ch_;
    std::set<std::pair<int64_t, int64_t>> held_;
    int64_t n_embd_;
    bool launched_ = false;
    bool broken_ = false;   // a launch send or a finish receive failed: the link may hold a cut frame or a late reply
    float* direct_ = nullptr;
    std::vector<int64_t> remote_entries_;   // the entries of the running launch with kind kExpertKindPeer, in order
};

/// Serves local over ch until the main side sends kClose (true) or the link fails (false, err says why). `launched` says whether a launch
/// came, a refused one included.
bool serve_expert_peer(link::Channel& ch, ExpertPeer& local, int64_t n_embd, std::string& err, bool* launched = nullptr);

}  // namespace basalt::core
