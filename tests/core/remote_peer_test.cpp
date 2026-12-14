// tests/core/remote_peer_test.cpp - RemotePeer and the worker loop (basalt/core/remote_peer.hpp) against a local
// reference peer, over the in-process fake and over TCP on 127.0.0.1. CPU only. The rows that come back over the link
// must be bit-identical to the rows the same peer gives when called in-process.
#include "basalt/core/remote_peer.hpp"
#include "basalt/platform/socket.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>

using namespace basalt::core;
using link::Channel;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("remote_peer %-62s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

// The reference: holds the experts divisible by 3; an entry's row is x's row plus expert / 7 (inexact in binary on purpose).
class ThirdsPeer final : public ExpertPeer {
public:
    explicit ThirdsPeer(int64_t n_embd) : n_embd_(n_embd) {}
    bool has(int64_t, int64_t expert) const override { return expert % 3 == 0; }
    bool launch(int64_t, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, std::string& err,
                float*) override {
        rows_.assign((size_t) (n_tok * k * n_embd_), 0.0f);
        for (int64_t e = 0; e < n_tok * k; ++e) {
            if (kind[e] != kExpertKindPeer) continue;
            if (!has(0, ids[e])) { err = "expert " + std::to_string(ids[e]) + " is not held here"; return false; }
            for (int64_t c = 0; c < n_embd_; ++c)
                rows_[(size_t) (e * n_embd_ + c)] = x[(e / k) * n_embd_ + c] + (float) ids[e] / 7.0f;
        }
        return true;
    }
    bool finish(float* out, std::string&) override {
        std::memcpy(out, rows_.data(), rows_.size() * sizeof(float));
        return true;
    }
    bool adapt(const float*, const int32_t*, int, std::string&) override { return true; }
    void apply_pending(bool) override {}
    bool has_pending() const override { return false; }
    void close() override {}
    bool launched_direct() const override { return false; }
    int64_t max_entries() const override { return 1 << 20; }

private:
    int64_t n_embd_;
    std::vector<float> rows_;
};

// A local peer whose kernels throw (an allocation or driver failure): the worker must answer, not die.
// Throws on its first launch, then serves like ThirdsPeer: proves the worker answers the throw and keeps serving.
class ThrowingPeer final : public ExpertPeer {
public:
    explicit ThrowingPeer(int64_t n_embd) : inner_(n_embd) {}
    bool has(int64_t layer, int64_t e) const override { return inner_.has(layer, e); }
    bool launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, std::string& err,
                float* direct) override {
        if (!thrown_) {
            thrown_ = true;
            throw std::runtime_error("boom in the local peer");
        }
        return inner_.launch(layer, x, ids, n_tok, k, kind, err, direct);
    }
    bool finish(float* out, std::string& err) override { return inner_.finish(out, err); }
    bool adapt(const float* x, const int32_t* ids, int n, std::string& err) override { return inner_.adapt(x, ids, n, err); }
    void apply_pending(bool keep) override { inner_.apply_pending(keep); }
    bool has_pending() const override { return inner_.has_pending(); }
    void close() override { inner_.close(); }
    bool launched_direct() const override { return inner_.launched_direct(); }
    int64_t max_entries() const override { return inner_.max_entries(); }

private:
    ThirdsPeer inner_;
    bool thrown_ = false;
};

constexpr int64_t kEmbd = 64, kTok = 6, kK = 8, kExperts = 256;

struct Window {
    std::vector<float> x;
    std::vector<int32_t> ids, kind;
};
Window window(uint32_t seed, const ExpertPeer& holder) {
    Window w;
    for (int64_t i = 0; i < kTok * kEmbd; ++i) w.x.push_back((float) ((seed * 2654435761u + (uint32_t) i * 40503u) % 1000) / 97.0f);
    for (int64_t e = 0; e < kTok * kK; ++e) {
        w.ids.push_back((int32_t) ((seed * 31 + (uint32_t) e * 17) % kExperts));
        w.kind.push_back(holder.has(0, w.ids.back()) ? kExpertKindPeer : 0);
    }
    return w;
}
std::vector<float> rows_of(ExpertPeer& p, const Window& w, bool direct, bool& ok, std::string& err) {
    std::vector<float> out((size_t) (kTok * kK * kEmbd), -1.0f);
    ok = p.launch(3, w.x.data(), w.ids.data(), kTok, kK, w.kind.data(), err, direct ? out.data() : nullptr) && p.finish(out.data(), err);
    for (size_t e = 0; e < w.kind.size(); ++e)   // only the peer's entries are compared
        if (w.kind[e] != kExpertKindPeer) std::fill(out.begin() + (long) (e * kEmbd), out.begin() + (long) ((e + 1) * kEmbd), -1.0f);
    return out;
}
std::set<std::pair<int64_t, int64_t>> thirds() {
    std::set<std::pair<int64_t, int64_t>> s;
    for (int64_t e = 0; e < kExperts; e += 3) s.insert({3, e});
    return s;
}

using Pair = std::pair<std::unique_ptr<link::ByteStream>, std::unique_ptr<link::ByteStream>>;

void suite(const std::string& n, const std::function<Pair()>& make) {
    ThirdsPeer local(kEmbd), served(kEmbd);
    auto [a, b] = make();
    Channel main_ch(std::move(a), 4, 3000), worker_ch(std::move(b), 4, 3000);
    bool served_ok = false;
    std::string werr;
    std::thread worker([&] { served_ok = serve_expert_peer(worker_ch, served, kEmbd, werr); });
    RemotePeer remote(main_ch, thirds(), kEmbd);
    check(remote.has(3, 0) && remote.has(3, 255) && !remote.has(3, 1) && !remote.has(2, 0), n + ": has() answers from the held set");
    check(remote.max_entries() == RemotePeer::kMaxEntries, n + ": max_entries() is the launch frame's entry bound");
    {   // rows and k each in bounds, their product past kMaxEntries: refused before anything is sent
        const int64_t rows = 1 << 16, k2 = 2;
        std::vector<float> xw((size_t) (rows * kEmbd), 0.0f);
        std::vector<int32_t> idw((size_t) (rows * k2), 0), kw((size_t) (rows * k2), 0);
        std::string ew;
        check(!remote.launch(3, xw.data(), idw.data(), rows, k2, kw.data(), ew) && ew.find("bounds") != std::string::npos,
              n + ": a window of more than max_entries() entries is refused: " + ew);
    }
    {
        Window w0 = window(77, local);
        bool ok0 = false;
        std::string e0;
        std::vector<float> out0((size_t) (kTok * kK * kEmbd), 0.0f);
        ok0 = remote.launch(3, w0.x.data(), w0.ids.data(), kTok, kK, w0.kind.data(), e0, out0.data());
        check(ok0 && !remote.launched_direct(), n + ": the remote rows land at finish, so the dispatch may clear its rows first");
        check(remote.finish(out0.data(), e0), n + ": and that window finishes: " + e0);
    }
    bool all_same = true, all_ok = true;
    for (uint32_t s = 1; s <= 200; ++s) {
        Window w = window(s, local);
        bool ok1 = false, ok2 = false;
        std::string e1, e2;
        auto want = rows_of(local, w, false, ok1, e1);
        auto got = rows_of(remote, w, s % 2 == 0, ok2, e2);
        all_ok &= ok1 && ok2;
        all_same &= std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0;
    }
    check(all_ok, n + ": 200 windows launch and finish over the link");
    check(all_same, n + ": every remote row is bit-identical to the in-process peer's");
    Window bad = window(7, local);
    bad.kind[1] = kExpertKindPeer; bad.ids[1] = 1;   // an expert the worker does not hold
    bool okb = true;
    std::string eb;
    rows_of(remote, bad, false, okb, eb);
    check(!okb && eb.find("not held") != std::string::npos, n + ": a refusal on the worker comes back with its reason");
    std::string ea;
    check(!remote.adapt(nullptr, nullptr, 4, ea) && !ea.empty(), n + ": adapt is refused, with a reason");
    remote.close();
    worker.join();
    check(served_ok, n + ": close ends the worker cleanly");
}

// Frames a broken or hostile main side could send: the worker answers kError with a reason and keeps serving.
void hostile_frames(const std::string& n, const std::function<Pair()>& make) {
    ThirdsPeer served(kEmbd);
    auto [a, b] = make();
    Channel main_ch(std::move(a), 4, 3000), worker_ch(std::move(b), 4, 3000);
    bool served_ok = false;
    std::string werr;
    std::thread worker([&] { served_ok = serve_expert_peer(worker_ch, served, kEmbd, werr); });
    const int64_t huge[4] = {0, (int64_t) 1 << 62, 4, kEmbd};   // n_tok * n_embd overflows if multiplied unchecked
    const int64_t wrong_embd[4] = {0, 1, 1, kEmbd + 1};
    auto refused = [&](uint32_t kind, const void* p, size_t len, const char* why) {
        main_ch.send(kind, p, len);
        link::Frame f = main_ch.recv();
        return f.kind == RemotePeer::kError && std::string(f.payload.begin(), f.payload.end()).find(why) != std::string::npos;
    };
    check(refused(RemotePeer::kLaunch, huge, sizeof huge, "bounds"), n + ": a launch whose sizes would overflow is refused");
    check(refused(RemotePeer::kLaunch, wrong_embd, sizeof wrong_embd, "bounds"), n + ": a launch for another width is refused");
    check(refused(RemotePeer::kLaunch, huge, 8, "not a launch"), n + ": a frame shorter than the header is refused");
    check(refused(RemotePeer::kRows, huge, sizeof huge, "not a launch"), n + ": a rows frame sent to the worker is refused");
    main_ch.send(RemotePeer::kClose, nullptr, 0);
    worker.join();
    check(served_ok, n + ": and the worker still closes cleanly after them");
}

void worker_survives_throw(const std::string& n, const std::function<Pair()>& make) {
    ThrowingPeer thrower(kEmbd);
    ThirdsPeer local(kEmbd);
    auto [a, b] = make();
    Channel main_ch(std::move(a), 4, 3000), worker_ch(std::move(b), 4, 3000);
    bool served_ok = false;
    std::string werr;
    std::thread worker([&] { served_ok = serve_expert_peer(worker_ch, thrower, kEmbd, werr); });
    RemotePeer remote(main_ch, thirds(), kEmbd);
    Window w = window(5, local);
    bool ok = true;
    std::string err;
    rows_of(remote, w, false, ok, err);
    check(!ok && err.find("boom") != std::string::npos, n + ": an exception in the worker's peer comes back as its reason");
    Window w2 = window(6, local);
    bool ok_local = false, ok_remote = false;
    std::string e_local, e_remote;
    auto want = rows_of(local, w2, false, ok_local, e_local);
    auto got = rows_of(remote, w2, false, ok_remote, e_remote);
    check(ok_local && ok_remote && want == got, n + ": the next window after the throw is served bit-identical: " + e_remote);
    remote.close();
    worker.join();
    check(served_ok, n + ": and the worker keeps serving until close");
}

// A launch whose frame cannot leave (no reader, tiny buffer): the peer is broken and says so on the next launch.
void send_fails(const std::string& n) {
    ThirdsPeer local(kEmbd);
    auto [a, b] = link::fake_pair(256);
    Channel main_ch(std::move(a), 4, 100);
    RemotePeer remote(main_ch, thirds(), kEmbd);
    Window w = window(9, local);
    std::string e1, e2;
    bool first = remote.launch(3, w.x.data(), w.ids.data(), kTok, kK, w.kind.data(), e1);
    bool second = remote.launch(3, w.x.data(), w.ids.data(), kTok, kK, w.kind.data(), e2);
    check(!first && !e1.empty(), n + ": a launch whose frame cannot be sent fails");
    check(!second && e2.find("earlier window") != std::string::npos, n + ": the next launch is refused as broken");
}

void worker_gone(const std::string& n, const std::function<Pair()>& make) {
    ThirdsPeer local(kEmbd);
    auto [a, b] = make();
    Channel main_ch(std::move(a), 4, 2000);
    RemotePeer remote(main_ch, thirds(), kEmbd);
    Window w = window(3, local);
    std::string err;
    bool launched = remote.launch(3, w.x.data(), w.ids.data(), kTok, kK, w.kind.data(), err);
    b->close();   // the worker dies mid-decode
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> out((size_t) (kTok * kK * kEmbd));
    bool fin = launched && remote.finish(out.data(), err);
    long ms = (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(launched && !fin && err.find("gone") != std::string::npos, n + ": worker gone mid-decode: finish fails, 'the other node is gone'");
    check(ms < 1500, n + ": and well inside the timeout");
    std::string e2;
    check(!remote.launch(3, w.x.data(), w.ids.data(), kTok, kK, w.kind.data(), e2) && !e2.empty(),
          n + ": after a failed finish the next launch is refused, not answered by a late reply");
}
}  // namespace

int main() {
    const std::function<Pair()> fake = [] { return link::fake_pair(64 << 10); };
    suite("fake", fake);
    hostile_frames("fake", fake);
    worker_survives_throw("fake", fake);
    send_fails("fake");
    worker_gone("fake", fake);
    const std::function<Pair()> tcp = [] {
        link::TcpListener l("127.0.0.1", 0);
        auto c = link::tcp_connect("127.0.0.1", l.port(), 2000);
        auto s = l.accept(2000);
        return Pair(std::move(c), std::move(s));
    };
    if constexpr (basalt::platform::kTcpLinkBuilt) {  // see kTcpLinkBuilt
        suite("tcp", tcp);
        hostile_frames("tcp", tcp);
        worker_survives_throw("tcp", tcp);
        worker_gone("tcp", tcp);
    }
    std::printf("remote_peer: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
