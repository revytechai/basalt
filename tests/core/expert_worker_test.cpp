// tests/core/expert_worker_test.cpp - a worker and the main side's connection to it: the hello names exactly the held
// experts, a RemotePeer from it gives rows bit-identical to the same peer in-process over TCP, and a bad hello (other
// width, other version, wrong length, hostile count) is refused with a reason. CPU only.
#include "basalt/core/expert_worker.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/socket.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if BASALT_TCP_LINK_BUILT
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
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
constexpr PackId kPack{0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 1}, kOtherPack{0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 2};   // alike at the start
const WorkerModel kModel{kEmbd, kPack}, kOther{kEmbd, kOtherPack};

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
    check(encode_hello(kModel, held, h, err), "a hello encodes");
    check(h.size() == 52 + 8 * held.size(), "the hello is 52 bytes plus 8 per pair");
    check(decode_hello(h, kModel, got, err) && got == held, "a hello decodes to exactly the held pairs");
    check(!decode_hello(h, WorkerModel{kEmbd * 2, kPack}, got, err) && err.find("width") != std::string::npos, "another model width is refused: " + err);
    auto v = h;
    put_u32(v, 0, 1);
    check(!decode_hello(v, kModel, got, err) && err.find("version") != std::string::npos, "another version is refused: " + err);
    check(!decode_hello(h, kOther, got, err) && err.find("123456789abcdef001") != std::string::npos && err.find("123456789abcdef002") != std::string::npos,
          "another pack of the same width is refused, naming both: " + err);
    check(!encode_hello(WorkerModel{kEmbd, {}}, held, h, err) && !err.empty(), "a pack without an identity makes no hello: " + err);
    check(encode_hello(kModel, held, h, err), "and one with it does");
    auto shortp = h;
    shortp.pop_back();
    check(!decode_hello(shortp, kModel, got, err), "a cut hello is refused: " + err);
    auto hostile = h;
    put_u64(hostile, 12, ~0ull);
    check(!decode_hello(hostile, kModel, got, err), "a count of ~0 is refused: " + err);
    auto wraps = h;
    put_u64(wraps, 12, (1ull << 61) + 3);   // 8 x count wraps to 24, so only the kMaxHeld bound refuses it
    check(!decode_hello(wraps, kModel, got, err), "a count whose byte size wraps to the real length is refused: " + err);
    std::vector<uint8_t> big;
    ExpertSet neg_set{{-1, 0}};
    check(!encode_hello(kModel, neg_set, big, err), "a negative pair is not encoded: " + err);
    auto neg = h;
    int32_t m1 = -1;
    std::memcpy(neg.data() + 52, &m1, 4);
    check(!decode_hello(neg, kModel, got, err), "a negative layer is refused: " + err);
    check(!decode_hello({}, kModel, got, err), "an empty hello is refused");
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

// `there`: the real one waits until the strangers say that they have done their part, not for a while: a busy machine keeps no times.
template <class F> Visit after(const ExpertSet& held, int hello_ms, F&& strangers, bool slow = false, const std::atomic<bool>* there = nullptr) {
    SetPeer served(held);
    link::TcpListener l("127.0.0.1", 0);
    Visit v;
    bool ended_well = false;
    const auto keep = strangers(l.port());   // queued before the worker looks, open until the real one is done
    std::thread worker([&] {
        try {
            ended_well = run_expert_worker(l, served, held, kModel, 40000, v.why, hello_ms, [&](const std::string&) { ++v.skipped; });
        } catch (const std::exception& e) {   // the listener itself failed
            v.why = e.what();
        }
    });
    std::string err;
    if (there == nullptr) std::this_thread::sleep_for(std::chrono::milliseconds(100));   // the strangers are there: the worker may meet them alone first, or not
    for (int i = 0; there != nullptr && !*there && i < 3000; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    // as a real main process: a full queue may lose its connection, and it makes another
    auto rw = slow ? open_expert_worker(std::make_unique<SlowStream>(link::tcp_connect("127.0.0.1", l.port(), 15000)), kModel, 15000, err)
                   : connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, kModel, 40000, err);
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
        s.push_back(link::tcp_connect("127.0.0.1", port, 15000));
        return s;
    });
    check(v.served && v.skipped == 1, "a silent connection is given up and the main process after it is served: " + v.why);
    v = after(kPair, 5000, [](uint16_t port) {
        for (int i = 0; i < 3; ++i) link::tcp_connect("127.0.0.1", port, 15000)->close();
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

// a connection that ends before the hello is made again, a few times, within the one limit
void lost_before_the_hello() {
    SetPeer served(kPair);
    link::TcpListener l("127.0.0.1", 0);
    std::string err, werr;
    std::vector<std::string> told;
    std::atomic<int> to_lose{2};
    std::thread worker([&] {
        try {
            while (to_lose > 0) { l.accept(5000)->close(); --to_lose; }
        } catch (const link::LinkError&) { return; }   // no further try came
        (void) run_expert_worker(l, served, kPair, kModel, 10000, werr);
    });
    const auto again = [&](const std::string& why) { told.push_back(why); };
    auto rw = connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, kModel, 20000, err, again);
    bool ok = false;
    if (rw) { (void) rows_of(*rw->peer, 0, 1, ok, err); rw->peer->close(); }
    worker.join();
    check(ok && told.size() == 2 && told[1].find("try 3 of 6") != std::string::npos, "a connection lost before the hello is made again: " + (told.empty() ? err : told.back()));
    std::atomic<bool> stop{false};
    std::thread closes([&] {
        while (!stop) try { l.accept(100)->close(); } catch (const link::LinkError&) {}
    });
    told.clear();
    const auto t0 = std::chrono::steady_clock::now();
    rw = connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, kModel, 2500, err, again);
    const auto s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stop = true;
    closes.join();
    check(rw == nullptr && told.size() == 1 && s < 2.5 && err.find("lost this way: 2") != std::string::npos, "and given up when there is no time for another: " + err);
}

#if BASALT_TCP_LINK_BUILT && defined(__FreeBSD__)
// The queue is full and the system holds back the reset that would say so (it sends about 200 a second): the client is connected to nobody. A flood on
// the full queue uses the resets up for as long as the first connection lasts, those for the client's own questions too.
void held_back_reset() {
    int held_back = 0;
    for (int round = 0; round < 5 && held_back == 0; ++round) {
        SetPeer served(kPair);
        link::TcpListener l("127.0.0.1", 0);
        Streams waiting;
        for (int i = 0; i < l.queue() * 3 / 2 + 8; ++i) waiting.push_back(link::tcp_connect("127.0.0.1", l.port(), 15000));
        std::atomic<bool> first{true};
        std::thread flood([&] {
            while (first) { for (int i = 0; i < 20; ++i) (void) connect_and_reset(l.port()); std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        std::string err, werr;
        long noticed = -1;
        const auto t0 = std::chrono::steady_clock::now();
        std::thread worker;
        auto rw = connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, kModel, 60000, err, [&](const std::string&) {
            if (!first) return;
            noticed = (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            first = false;
            waiting.clear();
            worker = std::thread([&] { (void) run_expert_worker(l, served, kPair, kModel, 60000, werr); });
        });
        bool ok = false;
        if (rw) { (void) rows_of(*rw->peer, 0, 1, ok, err); rw->peer->close(); }
        first = false;
        flood.join();
        if (worker.joinable()) worker.join();
        held_back += noticed >= 3000;
        check(ok && noticed >= 0 && noticed < 20000, "a client that a full queue turned away " + std::string(noticed >= 3000 ? "without a word" : "with a reset") + " notices after " +
                                                         std::to_string(noticed) + " ms and is served: " + err);
    }
    check(held_back > 0, "one of them had its reset held back");
}
#endif

#if BASALT_TCP_LINK_BUILT && defined(TCP_KEEPIDLE)
// the short questions are for the wait only: a link that is up must outlast a cable that is out for a minute
void watched_for_the_wait_only() {
    const link::TcpListener l("127.0.0.1", 0);
    std::string err;
    auto s = basalt::platform::TcpSocket::connect("127.0.0.1", l.port(), 15000, err);
    const auto idle = [&] {
        int v = -1;
        socklen_t len = sizeof v;
        return ::getsockopt((int) s.fd(), IPPROTO_TCP, TCP_KEEPIDLE, &v, &len) == 0 ? v : -1;
    };
    const auto alive = [&] {
        int v = -1;
        socklen_t len = sizeof v;
        return ::getsockopt((int) s.fd(), SOL_SOCKET, SO_KEEPALIVE, &v, &len) == 0 ? v : -1;
    };
    s.watch(true);
    const int on = idle();
    const int on_alive = alive();
    s.watch(false);
    const int off_alive = alive();
    check(on == basalt::platform::kWatchIdleS && idle() >= 3600, "the connection is asked for every " + std::to_string(on) + " s only while it waits for the hello");
    check(on_alive != 0 && off_alive != 0,
          "the system goes on asking while the link waits for the hello and after it (" + std::to_string(on_alive) + " and " + std::to_string(off_alive) + ")");
}
#endif

void short_queue() {
    check(short_queue_text(0, 512).empty() && short_queue_text(512, 512).empty() && short_queue_text(4096, 512).empty(), "a queue as long as asked for, or not known, is no news");
    const std::string s = short_queue_text(128, 512);
    check(s.find("128 connections") != std::string::npos && s.find("512") != std::string::npos && s.find("somaxconn") != std::string::npos, "a shorter one is named: " + s);
    if (!basalt::platform::kTcpLinkBuilt) return;
    const link::TcpListener l("127.0.0.1", 0);
    check(l.queue() >= 0 && l.queue() <= basalt::platform::kListenQueue, "the listener knows its own: " + std::to_string(l.queue()));
    if (basalt::platform::kListenQueueKnown) check(l.queue() > 0, "here the system tells it");
}

void largest_hello() {
    ExpertSet large;
    for (int64_t e = 0; e < (int64_t) kMaxHeld; ++e) large.insert({e / 4096, e % 4096});
    auto v = after(large, 2000, [](uint16_t) { return Streams{}; }, true);
    check(v.served && v.skipped == 0, "the largest hello over a slow link takes longer than the limit and is not cut off: " + v.why);
}

// a main process that takes the hello and ends before its first launch, by itself or cleanly, was not the one to serve
void gone_before_a_launch() {
    for (const bool cleanly : {false, true}) {
        std::atomic<bool> there{false};
        const auto v = after(kPair, 5000, [&](uint16_t port) {
            auto* first = new std::thread([port, cleanly, &there] {
                std::string e;
                auto rw = open_expert_worker(link::tcp_connect("127.0.0.1", port, 15000), kModel, 5000, e);
                if (rw && cleanly) rw->peer->close();
                rw.reset();
                there = true;
            });
            return std::shared_ptr<std::thread>(first, [](std::thread* t) { t->join(); delete t; });
        }, false, &there);
        check(v.served && v.skipped == 1, std::string("a main process that ") + (cleanly ? "closes" : "ends") + " before its first launch leaves the worker waiting (" + std::to_string(v.skipped) + " given up): " + v.why);
    }
}

// a launch the worker refuses is a launch: the clean close after it ends the worker
void refused_launch() {
    SetPeer served(kPair);
    link::TcpListener l("127.0.0.1", 0);
    std::string werr, err;
    bool ended_well = false;
    std::thread worker([&] { ended_well = run_expert_worker(l, served, kPair, kModel, 10000, werr); });
    link::Channel ch(link::tcp_connect("127.0.0.1", l.port(), 15000), kWorkerWindow, 15000);
    const uint8_t junk[4] = {1, 2, 3, 4};
    bool refused = false;
    try {
        refused = ch.recv().kind == kHello;
        const auto mine = encode_main(kModel);
        ch.send(kMainModel, mine.data(), mine.size());
        ch.send(RemotePeer::kLaunch, junk, sizeof junk);
        refused = refused && ch.recv().kind == RemotePeer::kError;
        ch.send(RemotePeer::kClose, nullptr, 0);
    } catch (const link::LinkError& e) { err = e.what(); }
    const auto t0 = std::chrono::steady_clock::now();
    worker.join();
    check(refused && ended_well && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(8), "a refused launch and a clean close end the worker: " + err + werr);
}

// the whole wait has one limit, however many connections come
void one_limit() {
    SetPeer served(kPair);
    link::TcpListener l("127.0.0.1", 0);
    Streams quiet;
    for (int i = 0; i < 8; ++i) quiet.push_back(link::tcp_connect("127.0.0.1", l.port(), 15000));
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = run_expert_worker(l, served, kPair, kModel, 900, err, 800);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(!ok && !err.empty() && ms >= 800 && ms < 5000, "silent connections do not extend the worker's wait: " + std::to_string(ms) + " ms, " + err);
}

long ms_since(std::chrono::steady_clock::time_point t0) {
    return (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}

// one that never takes the hello, and keeps itself alive with the bytes of a frame of its own: the step has one end, whatever comes
void trickle_before_the_hello() {
    std::atomic<bool> stop{false}, there{false};
    const auto t0 = std::chrono::steady_clock::now();
    const auto v = after(kPair, 500, [&](uint16_t port) {
        auto* one = new std::thread([port, &stop, &there] {
            try {
                const auto s = link::tcp_connect("127.0.0.1", port, 15000);
                uint8_t head[link::kHeaderBytes];
                link::encode_header({link::kMagic, 1, 0, link::kMaxPayload}, head);
                s->write_all(head, sizeof head, 1000);
                there = true;
                for (int i = 0; i < 200 && !stop; ++i) {   // twenty seconds, if nobody is served before
                    s->write_all("x", 1, 1000);
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            } catch (const link::LinkError&) {}
        });
        return std::shared_ptr<std::thread>(one, [&](std::thread* t) { stop = true; t->join(); delete t; });
    }, false, &there);
    const long ms = ms_since(t0);
    check(v.served && v.skipped == 1 && ms < 10000, "a frame before the hello is taken ends that connection: " + std::to_string(ms) + " ms, " + v.why);
}

// Silent connections before the main process, with the worker's own limit: they cost it nothing, also when there are more than are held at once.
void behind_silent_ones(int n) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto v = after(kPair, kHelloTakenMs, [n](uint16_t port) {
        Streams s;
        for (int i = 0; i < n; ++i) s.push_back(link::tcp_connect("127.0.0.1", port, 15000));
        return s;
    });
    const long ms = ms_since(t0);
    check(v.served && ms < 10000, "a main process behind " + std::to_string(n) + " silent connections is served promptly: " + std::to_string(ms) + " ms, " + v.why);
}

// One that takes the largest hello in small sips holds nobody up either.
void behind_a_slow_reader() {
    ExpertSet large;
    for (int64_t e = 0; e < (int64_t) kMaxHeld; ++e) large.insert({e / 4096, e % 4096});
    std::atomic<bool> stop{false}, there{false};
    const auto t0 = std::chrono::steady_clock::now();
    const auto v = after(large, 20000, [&](uint16_t port) {
        auto* one = new std::thread([port, &stop, &there] {
            try {
                const auto s = link::tcp_connect("127.0.0.1", port, 15000);
                std::vector<uint8_t> sip(1024);
                there = s->read_some(sip.data(), sip.size(), 15000) != 0;
                while (!stop && s->read_some(sip.data(), sip.size(), 15000) != 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            } catch (const link::LinkError&) {}
        });
        return std::shared_ptr<std::thread>(one, [&](std::thread* t) { stop = true; t->join(); delete t; });
    }, false, &there);
    const long ms = ms_since(t0);
    check(v.served && ms < 15000, "a main process behind a slow reader of the largest hello is served: " + std::to_string(ms) + " ms, " + v.why);
}

// one that takes the hello late and is silent then has what is left of the whole wait, not all of it again
void silent_after_the_hello() {
    SetPeer served(kPair);
    link::TcpListener l("127.0.0.1", 0);
    const auto first = link::tcp_connect("127.0.0.1", l.port(), 15000);   // silent for the 4 s of the hello
    std::string err, e;
    std::unique_ptr<RemoteWorker> rw;
    std::thread second([&] { rw = open_expert_worker(link::tcp_connect("127.0.0.1", l.port(), 15000), kModel, 15000, e); });
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = run_expert_worker(l, served, kPair, kModel, 5000, err, 4000);
    const long ms = ms_since(t0);
    second.join();
    check(!ok && rw != nullptr && ms >= 4900 && ms < 8000, "a main process that never launches does not extend the wait: " + std::to_string(ms) + " ms, " + err + e);
}

// Two main processes that have both taken the hello load beside each other: the first to launch is served, and the other hears why it is not.
void two_main_processes() {
    SetPeer served(kPair);
    link::TcpListener l("127.0.0.1", 0);
    std::string werr, e1, e2;
    std::vector<std::string> told;
    bool ended_well = false, first = true, second = false;
    std::thread worker([&] { ended_well = run_expert_worker(l, served, kPair, kModel, 10000, werr, 5000, [&](const std::string& s) { told.push_back(s); }); });
    auto a = open_expert_worker(link::tcp_connect("127.0.0.1", l.port(), 15000), kModel, 15000, e1);
    auto b = open_expert_worker(link::tcp_connect("127.0.0.1", l.port(), 15000), kModel, 15000, e2);
    check(a && b, "two main processes both get the hello: " + e1 + e2);
    if (a && b) {
        (void) rows_of(*b->peer, 0, 1, second, e2);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));   // the first is still loading when it is refused
        (void) rows_of(*a->peer, 0, 1, first, e1);
        b->peer->close();
    }
    worker.join();
    check(second && ended_well, "the one that launches first is served: " + e2 + werr);
    check(!first && e1.find("another one started before it") != std::string::npos && told.size() == 1, "the other is told why: " + e1);
}

// Two main processes that both send their launch before the worker looks: the one that connected first is served. The two
// launch frames go out one after the other, so the worker finds them both ready in one look and has to choose.
void first_of_two_that_launch_together() {
    constexpr int kRounds = 20;   // twenty rounds of the race
    int wrong = 0;
    std::string last;
    for (int round = 0; round < kRounds; ++round) {
        SetPeer served(kPair);
        link::TcpListener l("127.0.0.1", 0);
        std::string werr, e1, e2;
        bool ended_well = false;
        std::thread worker([&] { ended_well = run_expert_worker(l, served, kPair, kModel, 5000, werr, 2000); });
        auto a = open_expert_worker(link::tcp_connect("127.0.0.1", l.port(), 15000), kModel, 15000, e1);
        auto b = open_expert_worker(link::tcp_connect("127.0.0.1", l.port(), 15000), kModel, 15000, e2);
        if (!a || !b) {
            ++wrong;
            last = "one of them did not get the hello: " + e1 + e2;
            a.reset();
            b.reset();
            worker.join();
            continue;
        }
        const std::vector<float> x((size_t) (kTok * kEmbd), 1.0f);
        std::vector<int32_t> ids((size_t) (kTok * kK), 0), kind(ids.size(), kExpertKindPeer);
        std::vector<float> o1((size_t) (kTok * kK * kEmbd)), o2(o1.size());
        bool ok1 = false, ok2 = false;
        const bool sent1 = a->peer->launch(0, x.data(), ids.data(), kTok, kK, kind.data(), e1);
        const bool sent2 = b->peer->launch(0, x.data(), ids.data(), kTok, kK, kind.data(), e2);
        ok1 = sent1 && a->peer->finish(o1.data(), e1);
        ok2 = sent2 && b->peer->finish(o2.data(), e2);
        a->peer->close();
        b->peer->close();
        worker.join();
        if (!ok1 || ok2 || !ended_well) {
            ++wrong;
            last = "the one that connected first was not served: " + e1 + " / " + e2 + " / " + werr;
        }
    }
    check(wrong == 0, "in twenty rounds of two main processes that launch together, the one that connected first is served every time (" +
                         std::to_string(wrong) + " wrong: " + last + ")");
}

// One that has taken the hello and loads is not pushed out by any number that have not.
void loading_among_silent_ones() {
    SetPeer served(kPair);
    link::TcpListener l("127.0.0.1", 0);
    std::string werr, err;
    bool ended_well = false, ok = false;
    std::thread worker([&] { ended_well = run_expert_worker(l, served, kPair, kModel, 10000, werr, 5000); });
    auto rw = open_expert_worker(link::tcp_connect("127.0.0.1", l.port(), 15000), kModel, 15000, err);
    Streams quiet;
    for (int i = 0; i < 100; ++i) quiet.push_back(link::tcp_connect("127.0.0.1", l.port(), 15000));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (rw) {
        (void) rows_of(*rw->peer, 0, 1, ok, err);
        rw->peer->close();
    }
    worker.join();
    check(ok && ended_well, "a loading main process stays while a hundred silent ones come: " + err + werr);
}

// One that takes the hello and is silent then holds nobody up.
void behind_one_that_took_the_hello() {
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<bool> stop{false}, there{false};
    const auto v = after(kPair, 5000, [&](uint16_t port) {
        auto* one = new std::thread([port, &stop, &there] {
            std::string e;
            const auto rw = open_expert_worker(link::tcp_connect("127.0.0.1", port, 15000), kModel, 15000, e);
            there = rw != nullptr;
            for (int i = 0; i < 400 && !stop; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));   // twenty seconds, if nobody is served before
        });
        return std::shared_ptr<std::thread>(one, [&](std::thread* t) { stop = true; t->join(); delete t; });
    }, false, &there);
    check(v.served && v.skipped == 1 && ms_since(t0) < 10000, "a main process behind a silent one that took the hello is served: " + std::to_string(ms_since(t0)) + " ms, " + v.why);
}

// a credit for more than was sent is not one
void wrong_credit() {
    const auto v = after(kPair, 5000, [](uint16_t port) {
        Streams s;
        s.push_back(link::tcp_connect("127.0.0.1", port, 15000));
        uint8_t head[link::kHeaderBytes];
        link::encode_header({link::kMagic, link::kCreditKind, 2, 0}, head);
        s[0]->write_all(head, sizeof head, 1000);
        return s;
    });
    check(v.served && v.skipped == 1, "a wrong credit ends that connection: " + v.why);
}

#if BASALT_TCP_LINK_BUILT
int open_descriptors() {
    int n = 0;
    for (int fd = 3; fd < 1024; ++fd) n += fcntl(fd, F_GETFD) >= 0;
    return n;
}
#endif

// many given-up connections make a few log lines
void few_lines() {
    const auto v = after(kPair, 5000, [](uint16_t port) {
        for (int i = 0; i < 40; ++i) link::tcp_connect("127.0.0.1", port, 15000)->close();
        return Streams{};
    });
    check(v.served && v.skipped == 6, "forty connections that close at once make six lines: " + std::to_string(v.skipped) + ", " + v.why);
}

void strangers_first() {
#if BASALT_TCP_LINK_BUILT
    const int before = open_descriptors();
#endif
    silent_or_closing();
#if BASALT_TCP_LINK_BUILT
    resetting();
#endif
    lost_before_the_hello();
#if BASALT_TCP_LINK_BUILT && defined(__FreeBSD__)
    held_back_reset();
#endif
    largest_hello();
    gone_before_a_launch();
    refused_launch();
    one_limit();
    trickle_before_the_hello();
    behind_silent_ones(1);
    behind_silent_ones(22);
    behind_silent_ones(100);
    behind_a_slow_reader();
    silent_after_the_hello();
    few_lines();
    wrong_credit();
    two_main_processes();
    first_of_two_that_launch_together();
    loading_among_silent_ones();
    behind_one_that_took_the_hello();
#if BASALT_TCP_LINK_BUILT
    const int left = open_descriptors() - before;
    check(left == 0, "no descriptor is left over from all of them: " + std::to_string(left));
#endif
}

// Two packs of one width: the main process refuses the worker, and the worker waits for the right one.
void pack_mismatch() {
    const ExpertSet held{{0, 0}, {0, 2}};
    SetPeer served(held);
    link::TcpListener l("127.0.0.1", 0);
    std::string werr, err, why;
    bool ended_well = false, ok = false;
    std::vector<std::string> skipped;
    std::thread worker([&] {
        ended_well = run_expert_worker(l, served, held, kModel, 10000, werr, 2000, [&](const std::string& s) { skipped.push_back(s); });
    });
    const Endpoint at{"127.0.0.1", (int) l.port()};
    auto rw = connect_expert_worker(at, kOther, 15000, why);
    check(rw == nullptr && why.find("same model file") != std::string::npos, "the main process refuses a worker with another pack: " + why);
    {   // one that does not check for itself is refused by the worker, with the reason
        link::Channel ch(link::tcp_connect("127.0.0.1", l.port(), 15000), kWorkerWindow, 15000);
        std::string said;
        try {
            (void) ch.recv();
            const auto mine = encode_main(kOther);
            ch.send(kMainModel, mine.data(), mine.size());
            const link::Frame f = ch.recv();
            if (f.kind == RemotePeer::kError) said.assign(f.payload.begin(), f.payload.end());
        } catch (const link::LinkError& e) { said = e.what(); }
        check(said.find("same model file") != std::string::npos, "the worker refuses a main process with another pack: " + said);
    }
    {   // and so is one that launches without having named its pack
        link::Channel ch(link::tcp_connect("127.0.0.1", l.port(), 15000), kWorkerWindow, 15000);
        bool refused = false;
        try {
            (void) ch.recv();
            ch.send(RemotePeer::kLaunch, "x", 1);
            refused = ch.recv().kind == RemotePeer::kError;
        } catch (const link::LinkError&) {}
        check(refused, "a launch before the pack is named is refused");
    }
    rw = connect_expert_worker(at, kModel, 15000, err);
    if (rw) {
        (void) rows_of(*rw->peer, 0, 1, ok, err);
        rw->peer->close();
    }
    worker.join();
    check(ok && ended_well && skipped.size() == 3, "the main process with the same pack is then served: " + err + werr);
}

void over_tcp() {
    strangers_first();
    pack_mismatch();
    ExpertSet held;
    for (int64_t l = 0; l < 3; ++l)
        for (int64_t e = 0; e < 16; e += 2) held.insert({l, e});
    SetPeer served(held), local(held);
    link::TcpListener l("127.0.0.1", 0);
    bool served_ok = false;
    std::string werr;
    std::thread worker([&] { served_ok = run_expert_worker(l, served, held, kModel, 15000, werr); });
    std::string err;
    auto rw = connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, kModel, 15000, err);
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

// The main process lets go of its worker without a word of its own, as a server does that ends on QUIT.
void let_go() {
    const ExpertSet held{{0, 0}};
    SetPeer served(held);
    link::TcpListener l("127.0.0.1", 0);
    bool ended_well = false;
    std::string werr, err;
    std::thread worker([&] { ended_well = run_expert_worker(l, served, held, kModel, 15000, werr); });
    auto rw = connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, kModel, 15000, err);
    check(rw != nullptr, "the main side connects: " + err);
    if (rw) {
        bool ok = false;
        std::string e;
        (void) rows_of(*rw->peer, 0, 1, ok, e);
    }
    rw.reset();
    worker.join();
    check(ended_well, "a main process that lets go of its worker has closed the link, so the worker ends cleanly: " + werr);
}

void width_mismatch() {
    ExpertSet held{{0, 0}};
    SetPeer served(held);
    link::TcpListener l("127.0.0.1", 0);
    std::string werr;
    std::thread worker([&] { (void) run_expert_worker(l, served, held, kModel, 1500, werr); });
    std::string err;
    auto rw = connect_expert_worker(Endpoint{"127.0.0.1", (int) l.port()}, WorkerModel{kEmbd + 1, kPack}, 1500, err);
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
    auto rw = open_expert_worker(std::move(a), kModel, 1000, err);
    side.join();
    check(rw == nullptr && err.find("hello") != std::string::npos, "a first frame that is not a hello is refused: " + err);
    rw = connect_expert_worker(Endpoint{"127.0.0.1", 65537}, kModel, 500, err);
    check(rw == nullptr && err.find("port") != std::string::npos, "a port past 65535 is refused, not wrapped: " + err);
}

void held_not_local() {
    SetPeer served(ExpertSet{{0, 0}});
    link::TcpListener l("127.0.0.1", 0);
    std::string err;
    check(!run_expert_worker(l, served, ExpertSet{{0, 0}, {0, 1}}, kModel, 500, err) && err.find("does not hold") != std::string::npos,
          "a worker told to serve an expert its peer lacks refuses to start: " + err);
}

void no_worker() {
    auto [a, b] = link::fake_pair(4096);
    b->close();
    std::string err;
    auto rw = open_expert_worker(std::move(a), kModel, 500, err);
    check(rw == nullptr && !err.empty(), "a worker that closes before its hello is reported: " + err);
}
}  // namespace

int main() {
    hello_codec();
    short_queue();
#if BASALT_TCP_LINK_BUILT && defined(TCP_KEEPIDLE)
    watched_for_the_wait_only();
#endif
    if (basalt::platform::kTcpLinkBuilt) {   // where the link is not built (the refusing stubs) the cases that need a live connection do not apply
        over_tcp();
    let_go();
        width_mismatch();
    }
    no_worker();
    bad_first_frame_and_port();
    if (basalt::platform::kTcpLinkBuilt) held_not_local();
    std::printf("expert_worker: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
