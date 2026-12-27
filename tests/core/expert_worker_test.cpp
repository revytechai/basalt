// tests/core/expert_worker_test.cpp - a worker and the main side's connection to it: the hello names exactly the held
// experts, a RemotePeer from it gives rows bit-identical to the same peer in-process over TCP, and a bad hello (other
// width, other version, wrong length, hostile count) is refused with a reason. CPU only.
#include "basalt/core/expert_worker.hpp"
#include "basalt/platform/socket.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if BASALT_TCP_LINK_BUILT
#include <netinet/in.h>
#include <sys/socket.h>
#endif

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

#if BASALT_TCP_LINK_BUILT
// Connects and resets the connection at once, as a port scan does; false when that did not work.
bool connect_and_reset(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    const basalt::platform::TcpSocket closes(fd);
    const linger reset{1, 0};   // close() sends a reset
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(port);
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return fd >= 0 && ::connect(fd, reinterpret_cast<const sockaddr*>(&to), sizeof to) == 0 &&
           ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &reset, sizeof reset) == 0;
}
#endif

// What a worker makes of connections that are not its main process: `strangers` runs once it listens, then a real one connects.
struct Visit {
    bool served = false;   // the real one got its hello and a window, and the worker ended cleanly
    int skipped = 0;       // connections the worker gave up
    std::string why;
};

// A stream that gives at most 128 KiB every 40 ms: a slow network.
class SlowStream final : public link::ByteStream {
public:
    explicit SlowStream(std::unique_ptr<link::ByteStream> s) : s_(std::move(s)) {}
    void write_all(const void* data, size_t n, int ms) override { s_->write_all(data, n, ms); }
    size_t read_some(void* data, size_t n, int ms) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const size_t want = std::min<size_t>(n, 128 << 10);
        size_t got = 0;
        while (got < want) {   // TCP may hand out less at a time: the pace is by bytes
            const size_t k = s_->read_some(static_cast<uint8_t*>(data) + got, want - got, ms);
            if (k == 0) break;
            got += k;
        }
        return got;
    }
    void close() override { s_->close(); }

private:
    std::unique_ptr<link::ByteStream> s_;
};

template <class F> Visit after(const ExpertSet& held, int hello_ms, F&& strangers, bool slow = false) {
    SetPeer served(held);
    link::TcpListener l("127.0.0.1", 0);
    Visit v;
    bool ended_well = false;
    const auto keep = strangers(l.port());   // queued before the worker looks, open until the real one is done
    std::thread worker([&] {
        try {
            ended_well = run_expert_worker(l, served, held, kEmbd, 10000, v.why, hello_ms, [&](const std::string&) { ++v.skipped; });
        } catch (const std::exception& e) {   // the listener itself failed
            v.why = e.what();
        }
    });
    std::string err;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));   // the worker meets the strangers alone first
    auto stream = link::tcp_connect("127.0.0.1", l.port(), 3000);
    if (slow) stream = std::make_unique<SlowStream>(std::move(stream));
    auto rw = open_expert_worker(std::move(stream), kEmbd, 15000, err);
    if (rw) {
        (void) rows_of(*rw->peer, 0, 1, v.served, err);
        rw->peer->close();
    }
    worker.join();   // without a main process the worker ends at its own limit
    v.served = v.served && ended_well;
    if (!err.empty()) v.why = err;
    return v;
}

const ExpertSet kPair{{0, 0}, {0, 2}};
using Streams = std::vector<std::unique_ptr<link::ByteStream>>;

void silent_or_closing() {
    auto v = after(kPair, 300, [](uint16_t port) {
        Streams s;
        s.push_back(link::tcp_connect("127.0.0.1", port, 3000));
        return s;
    });
    check(v.served && v.skipped == 1, "a silent connection is given up and the main process after it is served: " + v.why);
    v = after(kPair, 5000, [](uint16_t port) {
        for (int i = 0; i < 3; ++i) link::tcp_connect("127.0.0.1", port, 3000)->close();
        return Streams{};
    });
    check(v.served && v.skipped == 3, "so are three that close at once: " + v.why);
}

#if BASALT_TCP_LINK_BUILT
void resetting() {
    int resets = 0;
    auto v = after(kPair, 5000, [&](uint16_t port) {
        for (int i = 0; i < 5; ++i) resets += connect_and_reset(port);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return Streams{};
    });
    check(v.served && resets == 5, "and five that reset the connection before the worker looks (" + std::to_string(v.skipped) + " reached it): " + v.why);
    // resets that arrive while the worker accepts: a fault of one connection is not one of the listener
    v = after(kPair, 5000, [](uint16_t port) {
        auto* scan = new std::thread([port] { for (int i = 0; i < 3000; ++i) (void) connect_and_reset(port); });
        return std::shared_ptr<std::thread>(scan, [](std::thread* t) { t->join(); delete t; });
    });
    check(v.served, "and three thousand that reset it while the worker accepts (" + std::to_string(v.skipped) + " reached it): " + v.why);
}
#endif

void largest_hello() {
    ExpertSet large;
    for (int64_t e = 0; e < (int64_t) kMaxHeld; ++e) large.insert({e / 4096, e % 4096});
    auto v = after(large, 2000, [](uint16_t) { return Streams{}; }, true);
    check(v.served && v.skipped == 0, "the largest hello over a slow link takes longer than the limit and is not cut off: " + v.why);
}

// a main process that takes the hello and ends before its first launch, by itself or cleanly, was not the one to serve
void gone_before_a_launch() {
    for (const bool cleanly : {false, true}) {
        const auto v = after(kPair, 5000, [&](uint16_t port) {
            auto* first = new std::thread([port, cleanly] {
                std::string e;
                const auto rw = open_expert_worker(link::tcp_connect("127.0.0.1", port, 3000), kEmbd, 5000, e);
                if (rw && cleanly) rw->peer->close();
            });
            return std::shared_ptr<std::thread>(first, [](std::thread* t) { t->join(); delete t; });
        });
        check(v.served && v.skipped == 1, std::string("a main process that ") + (cleanly ? "closes" : "ends") + " before its first launch leaves the worker waiting: " + v.why);
    }
}

// a launch the worker refuses is a launch: the clean close after it ends the worker
void refused_launch() {
    SetPeer served(kPair);
    link::TcpListener l("127.0.0.1", 0);
    std::string werr, err;
    bool ended_well = false;
    std::thread worker([&] { ended_well = run_expert_worker(l, served, kPair, kEmbd, 10000, werr); });
    link::Channel ch(link::tcp_connect("127.0.0.1", l.port(), 3000), kWorkerWindow, 3000);
    const uint8_t junk[4] = {1, 2, 3, 4};
    bool refused = false;
    try {
        refused = ch.recv().kind == kHello;
        ch.send(RemotePeer::kLaunch, junk, sizeof junk);
        refused = refused && ch.recv().kind == RemotePeer::kError;
        ch.send(RemotePeer::kClose, nullptr, 0);
    } catch (const link::LinkError& e) { err = e.what(); }
    const auto t0 = std::chrono::steady_clock::now();
    worker.join();
    check(refused && ended_well && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3), "a refused launch and a clean close end the worker: " + err + werr);
}

// the whole wait has one limit, however many connections come
void one_limit() {
    SetPeer served(kPair);
    link::TcpListener l("127.0.0.1", 0);
    Streams quiet;
    for (int i = 0; i < 8; ++i) quiet.push_back(link::tcp_connect("127.0.0.1", l.port(), 3000));
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = run_expert_worker(l, served, kPair, kEmbd, 900, err, 300);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(!ok && !err.empty() && ms >= 800 && ms < 2000, "silent connections do not extend the worker's wait: " + std::to_string(ms) + " ms, " + err);
}

void strangers_first() {
    silent_or_closing();
#if BASALT_TCP_LINK_BUILT
    resetting();
#endif
    largest_hello();
    gone_before_a_launch();
    refused_launch();
    one_limit();
}

void over_tcp() {
    strangers_first();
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
    if (basalt::platform::kTcpLinkBuilt) {   // where the link is not built (the refusing stubs) the cases that need a live connection do not apply
        over_tcp();
        width_mismatch();
    }
    no_worker();
    bad_first_frame_and_port();
    if (basalt::platform::kTcpLinkBuilt) held_not_local();
    std::printf("expert_worker: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
