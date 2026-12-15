// tests/core/expert_worker_test.cpp - a worker and the main side's connection to it: the hello names exactly the held
// experts, a RemotePeer from it gives rows bit-identical to the same peer in-process over TCP, and a bad hello (other
// width, other version, wrong length, hostile count) is refused with a reason. CPU only.
#include "basalt/core/expert_worker.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::core;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("expert_worker: %s -> %s\n", what.c_str(), ok ? "ok" : "FAILED");
    failures |= !ok;
}

constexpr int64_t kEmbd = 32, kTok = 4, kK = 6;

// Holds the pairs of its set; an entry's row is x's row times (expert + 1) plus layer.
class SetPeer final : public ExpertPeer {
public:
    explicit SetPeer(ExpertSet held) : held_(std::move(held)) {}
    bool has(int64_t layer, int64_t expert) const override { return held_.count({layer, expert}) != 0; }
    // keeps the window; the rows are made at finish
    bool launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, std::string& err,
                float*) override {
        const size_t entries = (size_t) (n_tok * k);
        for (size_t e = 0; e < entries; ++e)
            if (kind[e] == kExpertKindPeer && !has(layer, ids[e])) { err = "not held"; return false; }
        layer_ = layer;
        k_ = k;
        x_.assign(x, x + n_tok * kEmbd);
        ids_.assign(ids, ids + entries);
        kind_.assign(kind, kind + entries);
        return true;
    }
    bool finish(float* out, std::string&) override {
        for (size_t e = 0; e < ids_.size(); ++e) {
            if (kind_[e] != kExpertKindPeer) continue;
            const float scale = (float) (ids_[e] + 1), shift = (float) layer_;
            const float* row = x_.data() + (e / (size_t) k_) * kEmbd;
            for (int64_t c = 0; c < kEmbd; ++c) out[e * kEmbd + (size_t) c] = row[c] * scale + shift;
        }
        return true;
    }
    bool adapt(const float*, const int32_t*, int, std::string&) override { return true; }
    void apply_pending(bool) override {}
    bool has_pending() const override { return false; }
    void close() override {}
    bool launched_direct() const override { return false; }
    int64_t max_entries() const override { return 1 << 16; }

private:
    ExpertSet held_;
    int64_t layer_ = 0, k_ = 1;
    std::vector<float> x_;
    std::vector<int32_t> ids_, kind_;
};

std::vector<float> rows_of(ExpertPeer& p, int64_t layer, uint32_t seed, bool& ok, std::string& err) {
    std::vector<float> x((size_t) (kTok * kEmbd));
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((seed * 2654435761u + (uint32_t) i * 40503u) % 1000) / 97.0f;
    std::vector<int32_t> ids((size_t) (kTok * kK)), kind(ids.size());
    for (size_t e = 0; e < ids.size(); ++e) {
        ids[e] = (int32_t) ((seed + e * 7) % 16);
        kind[e] = p.has(layer, ids[e]) ? kExpertKindPeer : 0;
    }
    std::vector<float> out((size_t) (kTok * kK * kEmbd), -1.0f);
    ok = p.launch(layer, x.data(), ids.data(), kTok, kK, kind.data(), err) && p.finish(out.data(), err);
    for (size_t e = 0; e < kind.size(); ++e)
        if (kind[e] != kExpertKindPeer) std::fill(out.begin() + (long) (e * kEmbd), out.begin() + (long) ((e + 1) * kEmbd), -1.0f);
    return out;
}

void put_u32(std::vector<uint8_t>& b, size_t at, uint32_t v) { std::memcpy(b.data() + at, &v, 4); }
void put_u64(std::vector<uint8_t>& b, size_t at, uint64_t v) { std::memcpy(b.data() + at, &v, 8); }

void hello_codec() {
    ExpertSet held{{0, 1}, {0, 3}, {2, 15}};
    ExpertSet got;
    std::string err;
    std::vector<uint8_t> h;
    check(encode_hello(kEmbd, held, h, err), "a hello encodes");
    check(h.size() == 20 + 8 * held.size(), "the hello is 20 bytes plus 8 per pair");
    check(decode_hello(h, kEmbd, got, err) && got == held, "a hello decodes to exactly the held pairs");
    check(!decode_hello(h, kEmbd * 2, got, err) && err.find("width") != std::string::npos, "another model width is refused: " + err);
    auto v = h;
    put_u32(v, 0, 2);
    check(!decode_hello(v, kEmbd, got, err) && err.find("version") != std::string::npos, "another version is refused: " + err);
    auto shortp = h;
    shortp.pop_back();
    check(!decode_hello(shortp, kEmbd, got, err), "a cut hello is refused: " + err);
    auto hostile = h;
    put_u64(hostile, 12, ~0ull);
    check(!decode_hello(hostile, kEmbd, got, err), "a count of ~0 is refused: " + err);
    auto wraps = h;
    put_u64(wraps, 12, (1ull << 61) + 3);   // 8 x count wraps to 24, so only the kMaxHeld bound refuses it
    check(!decode_hello(wraps, kEmbd, got, err), "a count whose byte size wraps to the real length is refused: " + err);
    std::vector<uint8_t> big;
    ExpertSet neg_set{{-1, 0}};
    check(!encode_hello(kEmbd, neg_set, big, err), "a negative pair is not encoded: " + err);
    auto neg = h;
    int32_t m1 = -1;
    std::memcpy(neg.data() + 20, &m1, 4);
    check(!decode_hello(neg, kEmbd, got, err), "a negative layer is refused: " + err);
    check(!decode_hello({}, kEmbd, got, err), "an empty hello is refused");
}

void over_tcp() {
    ExpertSet held;
    for (int64_t l = 0; l < 3; ++l)
        for (int64_t e = 0; e < 16; e += 2) held.insert({l, e});
    SetPeer served(held), local(held);
    link::TcpListener l("127.0.0.1", 0);
    bool served_ok = false;
    std::string werr;
    std::thread worker([&] { served_ok = run_expert_worker(l, served, held, kEmbd, 3000, werr); });
    std::string err;
    auto rw = connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, kEmbd, 3000, err);
    check(rw != nullptr && rw->peer != nullptr, "the main side connects and reads the hello: " + err);
    if (rw) {
        check(rw->peer->has(2, 14) && !rw->peer->has(2, 15) && !rw->peer->has(3, 0), "has() is the worker's held set");
        bool same = true, all_ok = true;
        for (uint32_t s = 1; s <= 50; ++s) {
            bool ok1 = false, ok2 = false;
            std::string e1, e2;
            auto want = rows_of(local, (int64_t) (s % 3), s, ok1, e1);
            auto got = rows_of(*rw->peer, (int64_t) (s % 3), s, ok2, e2);
            all_ok = all_ok && ok1 && ok2;
            same = same && want == got;
        }
        check(all_ok && same, "50 windows over TCP are bit-identical to the peer in-process");
        rw->peer->close();
    }
    worker.join();
    check(served_ok, "the worker ends cleanly when the main side closes: " + werr);
}

void width_mismatch() {
    ExpertSet held{{0, 0}};
    SetPeer served(held);
    link::TcpListener l("127.0.0.1", 0);
    std::string werr;
    std::thread worker([&] { (void) run_expert_worker(l, served, held, kEmbd, 1500, werr); });
    std::string err;
    auto rw = connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, kEmbd + 1, 1500, err);
    check(rw == nullptr && err.find("width") != std::string::npos, "a worker of another width is refused: " + err);
    rw.reset();
    worker.join();
}

void bad_first_frame_and_port() {
    auto [a, b] = link::fake_pair(4096);
    std::string err;
    std::thread side([s = std::move(b)]() mutable {
        link::Channel ch(std::move(s), kWorkerWindow, 1000);
        const uint8_t junk[4] = {1, 2, 3, 4};
        ch.send(RemotePeer::kRows, junk, sizeof junk);
    });
    auto rw = open_expert_worker(std::move(a), kEmbd, 1000, err);
    side.join();
    check(rw == nullptr && err.find("hello") != std::string::npos, "a first frame that is not a hello is refused: " + err);
    rw = connect_expert_worker(Endpoint{"127.0.0.1", 65537}, kEmbd, 500, err);
    check(rw == nullptr && err.find("port") != std::string::npos, "a port past 65535 is refused, not wrapped: " + err);
}

void held_not_local() {
    SetPeer served(ExpertSet{{0, 0}});
    link::TcpListener l("127.0.0.1", 0);
    std::string err;
    check(!run_expert_worker(l, served, ExpertSet{{0, 0}, {0, 1}}, kEmbd, 500, err) && err.find("does not hold") != std::string::npos,
          "a worker told to serve an expert its peer lacks refuses to start: " + err);
}

void no_worker() {
    auto [a, b] = link::fake_pair(4096);
    b->close();
    std::string err;
    auto rw = open_expert_worker(std::move(a), kEmbd, 500, err);
    check(rw == nullptr && !err.empty(), "a worker that closes before its hello is reported: " + err);
}
}  // namespace

int main() {
    hello_codec();
#if !defined(_WIN32)
    over_tcp();
    width_mismatch();
#endif
    no_worker();
    bad_first_frame_and_port();
#if !defined(_WIN32)
    held_not_local();
#endif
    std::printf("expert_worker: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
