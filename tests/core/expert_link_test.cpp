// tests/core/expert_link_test.cpp - the remote-peer link (basalt/core/expert_link.hpp). CPU only, no GPU, no network
// beyond loopback. One suite runs against the in-process fake and against TCP on 127.0.0.1: framing, sequence numbers,
// credits, timeouts, the other side closing (also mid-frame), and the round-trip time of a Qwen4 layer's activations.
#include "basalt/core/expert_link.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/socket.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::core::link;

// The largest single request to the heap, for the test that a frame's announced length is not one. BASALT_LINK_TEST_OWN_HEAP turns the
// count off where the build brings its own operator new (the thread sanitizer).
static std::atomic<size_t> g_largest{0}, g_refuse_from{SIZE_MAX};   // requests of g_refuse_from bytes and more fail
#if !defined(BASALT_LINK_TEST_OWN_HEAP)
// Out of line: GCC warns of a mismatched pair (-Wmismatched-new-delete) when it inlines only one of the two.
[[gnu::noinline]] void* operator new(size_t n) {
    if (n >= g_refuse_from) throw std::bad_alloc();
    for (size_t seen = g_largest.load(); n > seen && !g_largest.compare_exchange_weak(seen, n);) {}
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { std::free(p); }
#endif

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("expert_link %-66s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
using Pair = std::pair<std::unique_ptr<ByteStream>, std::unique_ptr<ByteStream>>;
using MakePair = std::function<Pair()>;

template <class F> bool fails_with(Fail want, F&& f) {
    try { f(); } catch (const LinkError& e) { return e.kind == want; } catch (...) { return false; }
    return false;
}
template <class F> bool refuses_argument(F&& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
    return false;
}
long ms_since(std::chrono::steady_clock::time_point t0) {
    return (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}
std::vector<uint8_t> pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (uint8_t) (seed + i * 131 + (i >> 8));
    return v;
}
void raw_frame(ByteStream& s, uint32_t magic, uint32_t kind, uint64_t seq, const std::vector<uint8_t>& body, size_t send_body) {
    Header h; h.magic = magic; h.kind = kind; h.seq = seq; h.len = body.size();
    uint8_t b[kHeaderBytes]; encode_header(h, b);
    s.write_all(b, kHeaderBytes, 1000);
    if (send_body) s.write_all(body.data(), send_body, 1000);
}

void header_codec() {
    Header h; h.kind = 7; h.seq = 0x0102030405060708ull; h.len = 4096;
    uint8_t b[kHeaderBytes]; encode_header(h, b);
    check(b[0] == 'B' && b[1] == 'S' && b[2] == 'L' && b[3] == 'K', "header: magic is BSLK on the wire");
    check(b[8] == 0x08 && b[15] == 0x01, "header: sequence is little-endian");
    Header back; std::string why;
    check(decode_header(b, back, why) && back.kind == 7 && back.seq == h.seq && back.len == 4096, "header: round trip");
    b[0] = 'X';
    check(!decode_header(b, back, why) && !why.empty(), "header: wrong magic refused with a reason");
    Header big; big.len = kMaxPayload + 1; encode_header(big, b);
    check(!decode_header(b, back, why), "header: length over kMaxPayload refused");
}

void suite_frames(const char* name, const MakePair& make) {
    const std::string n = name;
    {   // round trip, sequences, empty payload
        auto [a, b] = make();
        Channel ca(std::move(a), 4, 2000), cb(std::move(b), 4, 2000);
        auto p1 = pattern(1000, 1), p2 = pattern(0, 0), p3 = pattern(49152, 3);
        uint64_t s0 = ca.send(1, p1.data(), p1.size());
        uint64_t s1 = ca.send(2, p2.data(), p2.size());
        uint64_t s2 = ca.send(3, p3.data(), p3.size());
        check(s0 == 0 && s1 == 1 && s2 == 2, n + ": send returns sequences 0, 1, 2");
        Frame f0 = cb.recv(), f1 = cb.recv(), f2 = cb.recv();
        check(f0.kind == 1 && f0.seq == 0 && f0.payload == p1, n + ": first frame arrives whole");
        check(f1.kind == 2 && f1.seq == 1 && f1.payload.empty(), n + ": empty payload arrives as a frame");
        check(f2.kind == 3 && f2.seq == 2 && f2.payload == p3, n + ": 48 KiB payload arrives whole");
        check(refuses_argument([&] { ca.send(kCreditKind, p1.data(), 1); }), n + ": kind 0 is the link's own and refused to callers");
    }
    {   // a payload far over the fake's buffer, read by another thread
        auto [a, b] = make();
        Channel ca(std::move(a), 2, 5000), cb(std::move(b), 2, 5000);
        auto big = pattern(8u << 20, 9);
        Frame got;
        std::thread t([&] { try { got = cb.recv(); } catch (...) {} });
        try { ca.send(5, big.data(), big.size()); } catch (...) {}
        t.join();
        check(got.payload == big, n + ": 8 MiB payload arrives whole across partial writes");
    }
    {   // credits: window 2, a third send waits and times out until the reader takes one
        auto [a, b] = make();
        Channel ca(std::move(a), 2, 150), cb(std::move(b), 2, 2000);
        auto p = pattern(64, 2);
        ca.send(1, p.data(), p.size());
        ca.send(1, p.data(), p.size());
        check(ca.credits() == 0, n + ": two sends spend the window of 2");
        auto t0 = std::chrono::steady_clock::now();
        check(fails_with(Fail::timeout, [&] { ca.send(1, p.data(), p.size()); }), n + ": third send with no credit times out");
        long ms = ms_since(t0);
        check(ms >= 100 && ms < 2000, n + ": that timeout honours the channel's 150 ms");
        bool through = false;
        try { cb.recv(); through = ca.send(1, p.data(), p.size()) == 2; } catch (...) {}
        check(through, n + ": a credit back lets the send through, next sequence");
    }
    {   // nothing arrives: recv times out, no hang
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 100);
        auto t0 = std::chrono::steady_clock::now();
        check(fails_with(Fail::timeout, [&] { cb.recv(); }), n + ": recv with nothing sent times out");
        check(ms_since(t0) < 2000, n + ": and returns within the timeout");
    }
}

void suite_errors(const char* name, const MakePair& make) {
    const std::string n = name;
    {   // a frame out of order
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 1000);
        raw_frame(*a, kMagic, 1, 5, pattern(16, 1), 16);
        check(fails_with(Fail::protocol, [&] { cb.recv(); }), n + ": sequence 5 where 0 is due is a protocol error");
        raw_frame(*a, kMagic, 1, 0, pattern(16, 1), 16);
        check(fails_with(Fail::protocol, [&] { cb.recv(); }), n + ": after it the channel stays refused, even for a good frame");
    }
    {   // a wrong magic
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 1000);
        raw_frame(*a, 0xdeadbeefu, 1, 0, pattern(16, 1), 16);
        check(fails_with(Fail::protocol, [&] { cb.recv(); }), n + ": wrong magic is a protocol error");
    }
    {   // the other side closes part way through a frame
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 3000);
        raw_frame(*a, kMagic, 1, 0, pattern(100, 1), 10);
        a->close();
        auto t0 = std::chrono::steady_clock::now();
        check(fails_with(Fail::peer_gone, [&] { cb.recv(); }), n + ": close mid-frame is 'the other node is gone'");
        check(ms_since(t0) < 2500, n + ": and is seen before the timeout, not as one");
    }
    {   // the other side closes between frames, and a send to a closed side
        auto [a, b] = make();
        Channel ca(std::move(a), 64, 1000), cb(std::move(b), 2, 1000);
        cb.close();
        check(fails_with(Fail::peer_gone, [&] { ca.recv(); }), n + ": clean close is peer_gone on recv");
        auto p = pattern(1 << 20, 1);
        auto t0 = std::chrono::steady_clock::now();
        check(fails_with(Fail::peer_gone, [&] { for (int i = 0; i < 64; ++i) ca.send(1, p.data(), p.size()); }),
              n + ": sending to a closed side is peer_gone");
        check(ms_since(t0) < 2500, n + ": and never hangs");
    }
}

void suite_latency(const char* name, const MakePair& make) {
    const std::string n = name;
    {   // round trip of one Qwen4 decode window's activations (T=6 x 2048 fp32 = 48 KiB) and back
        auto [a, b] = make();
        Channel ca(std::move(a), 8, 5000), cb(std::move(b), 8, 5000);
        const int iters = 2000;
        auto x = pattern(49152, 4);
        std::thread echo([&] {
            try { for (int i = 0; i < iters; ++i) { Frame f = cb.recv(); cb.send(2, f.payload.data(), f.payload.size()); } } catch (...) {}
        });
        std::vector<double> us;
        bool same = true;
        try {
            for (int i = 0; i < iters; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                ca.send(1, x.data(), x.size());
                Frame f = ca.recv();
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                same &= f.payload == x;
            }
        } catch (...) { same = false; }
        echo.join();
        std::sort(us.begin(), us.end());
        if (!us.empty())
            std::printf("expert_link %s: 48 KiB out and back x%zu: p50 %.1f us, p99 %.1f us, max %.1f us\n", name, us.size(),
                        us[us.size() / 2], us[us.size() * 99 / 100], us.back());
        check(same && us.size() == (size_t) iters, n + ": 2000 round trips of 48 KiB return what was sent");
    }
}

// After a timeout part way through a frame the stream is out of step: the channel must refuse further use, not misframe.
// A frame already taken stays the caller's even when the credit it returns cannot be sent.
void suite_partial(const char* name, const MakePair& make) {
    const std::string n = name;
    {   // send times out with the payload half written: the next send is refused, never a new header mid-payload
        auto [a, b] = make();
        Channel ca(std::move(a), 4, 100);
        auto big = pattern(32u << 20, 5), small = pattern(16, 1);
        check(fails_with(Fail::timeout, [&] { ca.send(1, big.data(), big.size()); }), n + ": 32 MiB send with no reader times out");
        check(fails_with(Fail::protocol, [&] { ca.send(1, small.data(), small.size()); }), n + ": the channel is broken after that, send refused");
    }
    {   // recv times out with the frame half read: the rest arriving later does not get read as a header
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 100);
        auto body = pattern(100, 1);
        raw_frame(*a, kMagic, 1, 0, body, 10);
        check(fails_with(Fail::timeout, [&] { cb.recv(); }), n + ": recv of a half-sent frame times out");
        a->write_all(body.data() + 10, 90, 1000);
        check(fails_with(Fail::protocol, [&] { cb.recv(); }), n + ": the channel is broken after that, recv refused");
    }
    {   // silence between frames may last the channel's timeout, silence inside a frame only the shorter one
        for (const size_t sent : {(size_t) 0, (size_t) 10}) {
            auto [a, b] = make();
            Channel cb(std::move(b), 2, 800, 100);
            if (sent != 0) raw_frame(*a, kMagic, 1, 0, pattern(100, 1), sent);
            const auto t0 = std::chrono::steady_clock::now();
            const bool out = fails_with(Fail::timeout, [&] { cb.recv(); });
            const long ms = ms_since(t0);
            check(out && (sent == 0 ? ms >= 700 : ms < 600), n + (sent == 0 ? ": between frames recv waits its whole timeout" : ": part way through a frame it waits less"));
        }
    }
    {   // the sender's last frame, then it closes: recv returns the frame, then reports the other node gone
        auto [a, b] = make();
        Channel ca(std::move(a), 2, 1000), cb(std::move(b), 2, 1000);
        auto p = pattern(4096, 7);
        ca.send(1, p.data(), p.size());
        ca.close();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        bool got = false;
        try { got = cb.recv().payload == p; } catch (...) {}
        check(got, n + ": a frame taken before the other side closed is returned");
        check(fails_with(Fail::peer_gone, [&] { cb.recv(); }), n + ": the next recv is peer_gone");
    }
}

// What the other side can make this one keep: no more unread frames than the window, no more memory than the bytes that came, no more credits than were spent.
void suite_limits(const char* name, const MakePair& make) {
    const std::string n = name;
    const auto p = pattern(16, 1);
    {   // this side waits for a credit that never comes, and the other keeps sending: the frame past the window is refused, not queued
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 2000);
        cb.send(1, p.data(), p.size());
        cb.send(1, p.data(), p.size());
        for (uint64_t seq = 0; seq < 2; ++seq) raw_frame(*a, kMagic, 1, seq, p, 16);
        raw_frame(*a, kMagic, 1, 2, p, 16);
        const auto t0 = std::chrono::steady_clock::now();
        check(fails_with(Fail::protocol, [&] { cb.send(1, p.data(), p.size()); }), n + ": a third unread frame on a window of 2 is a protocol error");
        check(ms_since(t0) < 1000, n + ": and is seen at once, not at the timeout");
        check(fails_with(Fail::protocol, [&] { cb.recv(); }), n + ": after it the channel stays refused");
    }
    {   // a full window is not past it, and a frame taken makes room for one more
        auto [a, b] = make();
        Channel ca(std::move(a), 2, 2000), cb(std::move(b), 2, 2000);
        bool ok = true;
        try {
            for (int round = 0; round < 50; ++round) {
                for (Channel* c : {&ca, &cb}) for (int i = 0; i < 2; ++i) c->send(1, p.data(), p.size());
                for (Channel* c : {&cb, &ca}) for (int i = 0; i < 2; ++i) ok &= c->recv().payload == p;
            }
        } catch (const LinkError&) { ok = false; }
        check(ok, n + ": both sides may fill the whole window, again and again");
    }
    {   // a frame announced as 256 MiB of which 10 bytes come
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 2000);
        Header h;
        h.kind = 1;
        h.len = kMaxPayload;
        uint8_t head[kHeaderBytes];
        encode_header(h, head);
        a->write_all(head, kHeaderBytes, 1000);
        a->write_all(p.data(), 10, 1000);
        a->close();
        g_largest = 0;
        check(fails_with(Fail::peer_gone, [&] { cb.recv(); }), n + ": a frame cut after 10 of 256 MiB is 'the other node is gone'");
        check(g_largest < (4u << 20), n + ": and its announced length was never allocated: " + std::to_string(g_largest.load()) + " bytes at most");
    }
#if !defined(BASALT_LINK_TEST_OWN_HEAP)
    {   // no memory part way through a frame: the rest of it is still on the stream, so the next read must not start there
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 2000);
        const auto big = pattern(4u << 20, 3);
        std::thread sender([&, s = a.get()] { try { raw_frame(*s, kMagic, 1, 0, big, big.size()); } catch (const LinkError&) {} });
        g_refuse_from = 2u << 20;
        const bool refused = fails_with(Fail::protocol, [&] { cb.recv(); });
        g_refuse_from = SIZE_MAX;
        check(refused, n + ": no memory for a payload is reported as the link's own error");
        check(fails_with(Fail::protocol, [&] { cb.recv(); }), n + ": and the channel stays refused, out of step as it is");
        cb.close();
        sender.join();
    }
#endif
    {   // credits for frames that were never sent
        auto [a, b] = make();
        Channel cb(std::move(b), 2, 2000);
        cb.send(1, p.data(), p.size());
        raw_frame(*a, kMagic, kCreditKind, 1, {}, 0);
        raw_frame(*a, kMagic, kCreditKind, 1, {}, 0);
        check(fails_with(Fail::protocol, [&] { cb.recv(); }) && cb.credits() <= 2, n + ": more credits back than frames sent is a protocol error");
    }
}

// Forty connections that nobody has accepted yet all wait in the listener's queue: counted by taking them without waiting, so one that the system
// left out and would let in later does not count.
void burst_waits() {
    TcpListener l("127.0.0.1", 0);
    std::vector<std::unique_ptr<ByteStream>> callers, taken;
    try {
        for (int i = 0; i < 40; ++i) callers.push_back(tcp_connect("127.0.0.1", l.port(), 2000));
    } catch (const LinkError&) {}   // a full queue may show here already
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    try {
        while (taken.size() < 40) taken.push_back(l.accept(0));
    } catch (const LinkError&) {}
    check(callers.size() == 40 && taken.size() == 40,
          "tcp: of 40 connections at once " + std::to_string(callers.size()) + " connect and " + std::to_string(taken.size()) + " wait to be accepted (fewer than 40 also when the system's own limit is that low)");
}

// Without being told otherwise a listener takes loopback addresses only, judged by the address it would listen on, not by the text.
void loopback_only() {
    enum Result { listens, not_loopback, other };   // other: no such address on this machine, or no IPv6
    const auto result = [](const char* host, bool allow_network) {
        try { TcpListener l(host, 0, allow_network); return listens; }
        catch (const NotLoopback&) { return not_loopback; }
        catch (const std::exception&) { return other; }
    };
    check(result("127.0.0.1", false) == listens, "tcp: 127.0.0.1 is loopback");
    check(result("localhost", false) == listens, "tcp: localhost is judged by what it resolves to");
    for (const char* host : {"127.1.2.3", "::1"}) check(result(host, false) != not_loopback, "tcp: '" + std::string(host) + "' is loopback");
    check(result("", false) != listens && result("", true) != listens, "tcp: an empty host is refused, never read as every address");
    for (const char* host : {"0.0.0.0", "::", "0", "::ffff:127.0.0.1", "128.0.0.1", "192.0.2.1", "::2"})
        check(result(host, false) == not_loopback, "tcp: '" + std::string(host) + "' is refused");
    check(result("0.0.0.0", true) == listens, "tcp: 0.0.0.0 is taken when the network is allowed");
}
}  // namespace

int main() {
    if constexpr (basalt::platform::kTcpLinkBuilt) {
        loopback_only();
        burst_waits();
    }
    header_codec();
    const MakePair fake = [] { return fake_pair(64 << 10); };
    const MakePair tcp = [] {
        TcpListener l("127.0.0.1", 0);
        auto c = tcp_connect("127.0.0.1", l.port(), 2000);
        auto s = l.accept(2000);
        return Pair(std::move(c), std::move(s));
    };
    std::vector<std::pair<const char*, MakePair>> backends{{"fake", fake}};
    if constexpr (basalt::platform::kTcpLinkBuilt) backends.emplace_back("tcp", tcp);  // see kTcpLinkBuilt
    for (const auto& [name, make] : backends) {
        suite_frames(name, make);
        suite_errors(name, make);
        suite_partial(name, make);
        suite_limits(name, make);
        suite_latency(name, make);
    }
    std::printf("expert_link: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
