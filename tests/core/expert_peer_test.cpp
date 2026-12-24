// tests/core/expert_peer_test.cpp - the ExpertPeer contract (basalt/core/expert_peer.hpp), driven only through the
// interface, as a model's dispatch drives it. CPU only. The peer here is a reference one: it holds the odd experts and
// its row for an entry is x's row times (expert + 1), so every row can be checked by hand.
#include "basalt/core/expert_peer.hpp"

#include <cstdio>
#include <string>
#include <vector>

using basalt::core::ExpertPeer;
using basalt::core::kExpertKindPeer;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("expert_peer %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

class OddPeer final : public ExpertPeer {
public:
    explicit OddPeer(int64_t n_embd) : n_embd_(n_embd) {}
    bool has(int64_t, int64_t expert) const override { return expert % 2 == 1; }
    bool launch(int64_t, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, std::string& err,
                float* out) override {
        if (launched_) { err = "launch while a share is running"; return false; }
        rows_.assign((size_t) (n_tok * k * n_embd_), 0.0f);
        for (int64_t e = 0; e < n_tok * k; ++e) {
            if (kind[e] != kExpertKindPeer) continue;
            if (!has(0, ids[e])) { err = "entry names an expert the peer does not hold"; return false; }
            for (int64_t c = 0; c < n_embd_; ++c) rows_[(size_t) (e * n_embd_ + c)] = x[(e / k) * n_embd_ + c] * (float) (ids[e] + 1);
        }
        mine_.assign(kind, kind + n_tok * k);
        direct_ = out;
        if (direct_) copy_mine(direct_);
        launched_ = true;
        return true;
    }
    bool finish(float* out, std::string& err) override {
        if (!launched_) { err = "finish without a launch"; return false; }
        if (!direct_) copy_mine(out);
        launched_ = false;
        return true;
    }
    bool adapt(const float*, const int32_t*, int, std::string&) override { pending_ = true; return true; }
    void apply_pending(bool) override { pending_ = false; }
    bool has_pending() const override { return pending_; }
    void close() override { closed_ = true; }
    bool launched_direct() const override { return launched_ && direct_ != nullptr; }
    int64_t max_entries() const override { return 6; }
    bool closed_ = false;

private:
    void copy_mine(float* out) const {   // exactly the rows of the peer's entries, zeros included
        for (size_t i = 0; i < rows_.size(); ++i)
            if (mine_[i / (size_t) n_embd_] == kExpertKindPeer) out[i] = rows_[i];
    }
    int64_t n_embd_;
    std::vector<float> rows_;
    std::vector<int32_t> mine_;
    float* direct_ = nullptr;
    bool launched_ = false;
    bool pending_ = false;
};

// One layer's dispatch as a model writes it against the seam: the peer's entries get kind 2, the rest are the main card's.
struct Window {
    std::vector<float> x;
    std::vector<int32_t> ids;
    int64_t n_tok, k, n_embd;
};
bool dispatch(ExpertPeer& peer, const Window& w, std::vector<float>& out, bool direct, std::string& err) {
    std::vector<int32_t> kind(w.ids.size());
    for (size_t e = 0; e < w.ids.size(); ++e) kind[e] = peer.has(0, w.ids[e]) ? kExpertKindPeer : 0;
    out.assign(w.ids.size() * (size_t) w.n_embd, -1.0f);
    return peer.launch(0, w.x.data(), w.ids.data(), w.n_tok, w.k, kind.data(), err, direct ? out.data() : nullptr) &&
           peer.finish(out.data(), err);
}
// The dispatch's wide-window rule (qwen4exp decode): more entries than the peer takes and its entries go to the CPU.
int64_t peer_kinds(const ExpertPeer& peer, const std::vector<int32_t>& ids, std::vector<int32_t>& kind) {
    kind.assign(ids.size(), -1);
    const bool fits = (int64_t) ids.size() <= peer.max_entries();
    int64_t n = 0;
    for (size_t e = 0; e < ids.size(); ++e)
        if (fits && peer.has(0, ids[e])) { kind[e] = kExpertKindPeer; ++n; }
    return n;
}
}  // namespace

// the pairs a table of 40 layers x 256 experts can be indexed with, and the ones around them; a product of the two would overflow for the last
void in_model() {
    using basalt::core::expert_in_model;
    static_assert(expert_in_model(0, 0, 40, 256) && expert_in_model(39, 255, 40, 256));
    check(!expert_in_model(-1, 0, 40, 256) && !expert_in_model(40, 0, 40, 256) && !expert_in_model(0, -1, 40, 256) && !expert_in_model(0, 256, 40, 256),
          "a layer or expert just outside the model is not in it");
    check(!expert_in_model(0, 2000000000, 40, 256) && !expert_in_model((int64_t) 1 << 40, 0, 40, 256) && !expert_in_model(INT64_MAX, INT64_MAX, 40, 256) &&
              !expert_in_model(INT64_MIN, 0, 40, 256),
          "nor is a far one, whatever its product");
    check(!expert_in_model(0, 0, 0, 0), "a peer that is not open has none");
}

int main() {
    in_model();
    const int64_t n_embd = 4;
    // token 0 routes to experts 1, 2, 5; token 1 to 4, 3, 0
    const Window w{{1, 2, 3, 4, 5, 6, 7, 8}, {1, 2, 5, 4, 3, 0}, 2, 3, n_embd};
    // an all-zero token routed to the peer: its row is 0 + nothing else, and must arrive as 0, not be skipped
    const Window zero{{0, 0, 0, 0, 1, 1, 1, 1}, {1, 2, 4, 3, 2, 4}, 2, 3, n_embd};
    for (bool direct : {false, true}) {
        OddPeer p(n_embd);
        ExpertPeer& peer = p;
        std::vector<float> out;
        std::string err;
        const std::string how = direct ? "rows written by the peer" : "rows copied at finish";
        check(dispatch(peer, w, out, direct, err), how + ": launch and finish succeed");
        check(out[0] == 2 && out[3] == 8, how + ": entry 0 (expert 1) is x row 0 times 2");
        check(out[2 * n_embd] == 6 && out[2 * n_embd + 3] == 24, how + ": entry 2 (expert 5) is x row 0 times 6");
        check(out[4 * n_embd] == 20 && out[4 * n_embd + 3] == 32, how + ": entry 4 (expert 3) is x row 1 times 4");
        check(out[1 * n_embd] == -1 && out[5 * n_embd] == -1, how + ": the main card's entries are left alone");
        std::vector<float> z;
        check(dispatch(peer, zero, z, direct, err) && z[0] == 0 && z[3] == 0, how + ": a zero row of the peer's arrives as zeros");
    }
    {
        OddPeer q(n_embd);
        const ExpertPeer& view = q;
        std::vector<int32_t> kind;
        check(peer_kinds(view, {1, 2, 5, 4, 3, 0}, kind) == 3, "a window within max_entries gives the peer its experts");
        check(peer_kinds(view, {1, 2, 5, 4, 3, 0, 7}, kind) == 0 && kind[0] == -1, "a wider window gives the peer nothing");
        ExpertPeer& peer = q;
        std::vector<float> out(w.ids.size() * (size_t) n_embd, 0.0f);
        std::vector<int32_t> k2(w.ids.size(), 0);
        for (size_t e = 0; e < w.ids.size(); ++e) k2[e] = peer.has(0, w.ids[e]) ? kExpertKindPeer : 0;
        std::string e1;
        check(!peer.launched_direct(), "no launch: nothing is being written directly");
        check(peer.launch(0, w.x.data(), w.ids.data(), w.n_tok, w.k, k2.data(), e1, out.data()) && peer.launched_direct(),
              "a launch with rows given is a direct one");
        check(peer.finish(out.data(), e1) && !peer.launched_direct(), "finish ends it");
        check(peer.launch(0, w.x.data(), w.ids.data(), w.n_tok, w.k, k2.data(), e1) && !peer.launched_direct(),
              "a launch without rows is not direct");
        check(peer.finish(out.data(), e1), "and finishes");
    }
    OddPeer p(n_embd);
    ExpertPeer& peer = p;
    std::string err;
    std::vector<float> rows(4, 0.0f);
    check(!peer.finish(rows.data(), err) && !err.empty(), "finish without a launch is refused with a reason");
    check(peer.adapt(nullptr, nullptr, 4, err) && peer.has_pending(), "adapt leaves work pending");
    peer.apply_pending(true);
    check(!peer.has_pending(), "apply_pending lands it");
    peer.close();
    check(p.closed_, "close reaches the implementation");
    std::printf("expert_peer: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
