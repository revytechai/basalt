// src/core/expert_worker.cpp - see basalt/core/expert_worker.hpp
#include "basalt/core/expert_worker.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>

namespace basalt::core {

namespace {

constexpr size_t kHelloHead = 20;   // version u32, n_embd i64, count u64

template <typename T> void put(std::vector<uint8_t>& b, size_t at, T v) { std::memcpy(b.data() + at, &v, sizeof v); }
template <typename T> T get(const std::vector<uint8_t>& b, size_t at) {
    T v;
    std::memcpy(&v, b.data() + at, sizeof v);
    return v;
}

// The hello's pairs into held; false when one is negative.
bool read_pairs(const std::vector<uint8_t>& payload, uint64_t count, ExpertSet& held) {
    held.clear();
    for (uint64_t i = 0; i < count; ++i) {
        const int32_t layer = get<int32_t>(payload, kHelloHead + 8 * i), expert = get<int32_t>(payload, kHelloHead + 8 * i + 4);
        if (layer < 0 || expert < 0) return false;
        held.insert({layer, expert});
    }
    return true;
}

}  // namespace

namespace {
// Whether the connection is a main process: it reads the hello, which gives its credit back at once. If not, `skipped` is told why.
bool takes_hello(link::Channel& ch, const std::vector<uint8_t>& hello, const std::function<void(const std::string&)>& skipped) {
    try {
        ch.send(kHello, hello.data(), hello.size());
        ch.await_taken();
        return true;
    } catch (const link::LinkError& e) {
        if (skipped) skipped(std::string("a connection did not take the worker's hello and is closed: ") + e.what());
        return false;
    }
}
}  // namespace

bool encode_hello(int64_t n_embd, const ExpertSet& held, std::vector<uint8_t>& out, std::string& err) {
    if (held.size() > kMaxHeld) { err = "worker hello: more than " + std::to_string(kMaxHeld) + " pairs"; return false; }
    out.assign(kHelloHead + 8 * held.size(), 0);
    put<uint32_t>(out, 0, kHelloVersion);
    put<int64_t>(out, 4, n_embd);
    put<uint64_t>(out, 12, (uint64_t) held.size());
    size_t at = kHelloHead;
    for (const auto& [layer, expert] : held) {
        if (layer < 0 || expert < 0 || layer > INT32_MAX || expert > INT32_MAX) { err = "worker hello: a pair outside int32"; return false; }
        put<int32_t>(out, at, (int32_t) layer);
        put<int32_t>(out, at + 4, (int32_t) expert);
        at += 8;
    }
    return true;
}

bool decode_hello(const std::vector<uint8_t>& payload, int64_t n_embd, ExpertSet& held, std::string& err) {
    if (payload.size() < kHelloHead) { err = "worker hello: shorter than its header"; return false; }
    const uint32_t version = get<uint32_t>(payload, 0);
    const int64_t width = get<int64_t>(payload, 4);
    const uint64_t count = get<uint64_t>(payload, 12);
    if (version != kHelloVersion) { err = "worker hello: version " + std::to_string(version) + ", this side speaks " + std::to_string(kHelloVersion); return false; }
    if (width != n_embd) {
        err = "worker hello: model width " + std::to_string(width) + " where this model's is " + std::to_string(n_embd);
        return false;
    }
    if (count > kMaxHeld || payload.size() != kHelloHead + 8 * count) { err = "worker hello: its pair count does not match its length"; return false; }
    if (!read_pairs(payload, count, held)) { err = "worker hello: a negative layer or expert"; return false; }
    return true;
}

std::unique_ptr<link::TcpListener> open_worker_listener(const Endpoint& ep, bool allow_network, std::string& err) {
    try {
        return std::make_unique<link::TcpListener>(ep.host, (uint16_t) ep.port, allow_network);
    } catch (const link::NotLoopback& e) {
        err = std::string("--worker-listen: ") + e.what() + ". The link has no authentication and no encryption and belongs on a private network only: "
              "add --worker-allow-network to the worker's command line to listen there";
    } catch (const std::exception& e) {
        err = std::string("--worker-listen: ") + e.what();
    }
    return nullptr;
}

std::string listening_text(const link::TcpListener& l) {
    const bool v6 = l.address().find(':') != std::string::npos;
    return "listening on " + (v6 ? "[" + l.address() + "]" : l.address()) + ":" + std::to_string(l.port()) + " (not authenticated, not encrypted)";
}

bool run_expert_worker(link::TcpListener& l, ExpertPeer& local, const ExpertSet& held, int64_t n_embd, int timeout_ms,
                       std::string& err, int hello_ms, const std::function<void(const std::string&)>& skipped) {
    for (const auto& [layer, expert] : held)
        if (!local.has(layer, expert)) {
            err = "worker: told to serve layer " + std::to_string(layer) + " expert " + std::to_string(expert) + ", which it does not hold";
            return false;
        }
    std::vector<uint8_t> hello;
    if (!encode_hello(n_embd, held, hello, err)) return false;
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);   // for the whole wait, not for each connection
    try {
        for (;;) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
            if (left <= 0) { err = "worker: no main process within " + std::to_string(timeout_ms) + " ms"; return false; }
            // the system's buffers can take the whole hello at once: only its size says how long a slow link still carries it
            const int64_t limit = hello_ms + (int64_t) hello.size() / kHelloBytesPerMs;
            link::Channel ch(l.accept((int) left), kWorkerWindow, (int) std::min<int64_t>(left, limit));
            if (!takes_hello(ch, hello, skipped)) continue;
            ch.set_timeout(timeout_ms);   // a main process may be quiet for long between its launches
            bool launched = false;
            const bool closed = serve_expert_peer(ch, local, n_embd, err, &launched);
            if (launched) return closed;
            // it took the hello and never used the worker: a start that was refused or stopped, and is made again
            if (skipped) skipped("a main process ended before its first launch" + (closed ? std::string() : ": " + err));
            err.clear();
        }
    } catch (const link::LinkError& e) {
        err = std::string("worker: ") + e.what();
        return false;
    }
}

std::unique_ptr<RemoteWorker> open_expert_worker(std::unique_ptr<link::ByteStream> stream, int64_t n_embd, int timeout_ms,
                                                 std::string& err) {
    auto rw = std::make_unique<RemoteWorker>();
    rw->channel = std::make_unique<link::Channel>(std::move(stream), kWorkerWindow, timeout_ms);
    ExpertSet held;
    try {
        const link::Frame f = rw->channel->recv();
        if (f.kind != kHello) { err = "worker: its first frame is not a hello"; return nullptr; }
        if (!decode_hello(f.payload, n_embd, held, err)) return nullptr;
    } catch (const link::LinkError& e) {
        err = std::string("worker: no hello: ") + e.what();
        return nullptr;
    }
    rw->peer = std::make_unique<RemotePeer>(*rw->channel, std::move(held), n_embd);
    return rw;
}

std::unique_ptr<RemoteWorker> connect_expert_worker(const Endpoint& ep, int64_t n_embd, int timeout_ms, std::string& err) {
    if (ep.port < 1 || ep.port > 65535) { err = "worker: port " + std::to_string(ep.port) + " is outside 1..65535"; return nullptr; }
    try {
        return open_expert_worker(link::tcp_connect(ep.host, (uint16_t) ep.port, timeout_ms), n_embd, timeout_ms, err);
    } catch (const link::LinkError& e) {
        err = "worker " + ep.host + ":" + std::to_string(ep.port) + ": " + e.what();
        return nullptr;
    }
}

}  // namespace basalt::core
