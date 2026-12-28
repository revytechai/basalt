// src/core/expert_worker.cpp - see basalt/core/expert_worker.hpp
#include "basalt/core/expert_worker.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>
#include <thread>

namespace basalt::core {

namespace {

constexpr size_t kHelloHead = 52, kHelloPack = 20;   // version u32, n_embd i64, count u64, the pack's 32 bytes

template <typename T> void put(std::vector<uint8_t>& b, size_t at, T v) { std::memcpy(b.data() + at, &v, sizeof v); }
template <typename T> T get(const std::vector<uint8_t>& b, size_t at) {
    T v;
    std::memcpy(&v, b.data() + at, sizeof v);
    return v;
}

// The first nine bytes of a pack's identity: enough to tell two packs apart in a line.
std::string pack_text(const PackId& id) {
    static const char hex[] = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < 9; ++i) { s += hex[id[i] >> 4]; s += hex[id[i] & 15]; }
    return s;
}

// Why the other side's pack cannot be used with this one; empty when both are the same.
std::string other_pack(const char* who, const PackId& theirs, const PackId& ours) {
    if (theirs == ours && ours != PackId{}) return {};
    return std::string("the ") + who + "'s experts are those of pack " + pack_text(theirs) + ", this side's of pack " + pack_text(ours) +
           ": both sides must load the same model file";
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
// Tells of the connections that were given up: the first few one by one, then only when their number reaches 10, 100, 1000 and so on.
class GivenUp {
public:
    explicit GivenUp(const std::function<void(const std::string&)>& tell) : tell_(tell) {}
    void add(const std::string& why) {
        if (++n_ == next_) next_ *= 10;
        else if (n_ > kEach) return;
        if (tell_) tell_(n_ > kEach ? std::to_string(n_) + " connections given up so far, the last one: " + why : why);
    }

private:
    static constexpr uint64_t kEach = 5;
    const std::function<void(const std::string&)>& tell_;
    uint64_t n_ = 0, next_ = 10;
};
}  // namespace

bool encode_hello(const WorkerModel& model, const ExpertSet& held, std::vector<uint8_t>& out, std::string& err) {
    if (model.pack == PackId{}) { err = "worker hello: the pack's experts have no identity"; return false; }
    if (held.size() > kMaxHeld) { err = "worker hello: more than " + std::to_string(kMaxHeld) + " pairs"; return false; }
    out.assign(kHelloHead + 8 * held.size(), 0);
    put<uint32_t>(out, 0, kHelloVersion);
    put<int64_t>(out, 4, model.n_embd);
    put<uint64_t>(out, 12, (uint64_t) held.size());
    put(out, kHelloPack, model.pack);
    size_t at = kHelloHead;
    for (const auto& [layer, expert] : held) {
        if (layer < 0 || expert < 0 || layer > INT32_MAX || expert > INT32_MAX) { err = "worker hello: a pair outside int32"; return false; }
        put<int32_t>(out, at, (int32_t) layer);
        put<int32_t>(out, at + 4, (int32_t) expert);
        at += 8;
    }
    return true;
}

bool decode_hello(const std::vector<uint8_t>& payload, const WorkerModel& model, ExpertSet& held, std::string& err) {
    const uint32_t version = payload.size() < sizeof(uint32_t) ? kHelloVersion : get<uint32_t>(payload, 0);   // before the size, which versions differ in
    if (version != kHelloVersion) { err = "worker hello: version " + std::to_string(version) + ", this side speaks " + std::to_string(kHelloVersion); return false; }
    if (payload.size() < kHelloHead) { err = "worker hello: shorter than its header"; return false; }
    const int64_t width = get<int64_t>(payload, 4);
    const uint64_t count = get<uint64_t>(payload, 12);
    if (width != model.n_embd) {
        err = "worker hello: model width " + std::to_string(width) + " where this model's is " + std::to_string(model.n_embd);
        return false;
    }
    if (const std::string why = other_pack("worker", get<PackId>(payload, kHelloPack), model.pack); !why.empty()) { err = "worker hello: " + why; return false; }
    if (count > kMaxHeld || payload.size() != kHelloHead + 8 * count) { err = "worker hello: its pair count does not match its length"; return false; }
    if (!read_pairs(payload, count, held)) { err = "worker hello: a negative layer or expert"; return false; }
    return true;
}

std::vector<uint8_t> encode_main(const WorkerModel& model) {
    std::vector<uint8_t> out(sizeof(uint32_t) + sizeof(PackId));
    put<uint32_t>(out, 0, kHelloVersion);
    put(out, sizeof(uint32_t), model.pack);
    return out;
}

std::string check_main(const link::Frame& f, const WorkerModel& model) {
    if (f.kind != kMainModel || f.payload.size() != sizeof(uint32_t) + sizeof(PackId)) return "its first frame does not name its pack";
    if (const uint32_t version = get<uint32_t>(f.payload, 0); version != kHelloVersion)
        return "the main process speaks version " + std::to_string(version) + ", this side " + std::to_string(kHelloVersion);
    return other_pack("main process", get<PackId>(f.payload, sizeof(uint32_t)), model.pack);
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

std::string short_queue_text(int queue, int asked) {
    if (queue <= 0 || queue >= asked) return {};
    return "the system lets " + std::to_string(queue) + " connections wait here, not the " + std::to_string(asked) + " asked for. In a burst of more, a main process "
           "can be turned away and has to connect again. kern.ipc.soacceptqueue (FreeBSD) or net.core.somaxconn (Linux) is the limit";
}

bool run_expert_worker(link::TcpListener& l, ExpertPeer& local, const ExpertSet& held, const WorkerModel& model, int timeout_ms,
                       std::string& err, int hello_ms, const std::function<void(const std::string&)>& skipped) {
    for (const auto& [layer, expert] : held)
        if (!local.has(layer, expert)) {
            err = "worker: told to serve layer " + std::to_string(layer) + " expert " + std::to_string(expert) + ", which it does not hold";
            return false;
        }
    std::vector<uint8_t> hello;
    if (!encode_hello(model, held, hello, err)) return false;
    // the system's buffers can take the whole hello at once: only its size says how long a slow link still carries it
    const int take_ms = (int) std::min<int64_t>(INT_MAX, hello_ms + (int64_t) hello.size() / kHelloBytesPerMs);
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);   // for the whole wait, not for each connection
    GivenUp given_up(skipped);
    try {
        for (;;) {
            // the first to launch is the main process; the others may load beside each other until then. Each names its pack first.
            const link::Greeting greeting{kHello, hello, RemotePeer::kLaunch, RemotePeer::kClose, RemotePeer::kError,
                                          [&](const link::Frame& f) { return check_main(f, model); }};
            const auto ch = l.accept_starter(greeting, kWorkerWindow, timeout_ms, take_ms, until, [&](const std::string& why) { given_up.add(why); });
            if (!ch) { err = "worker: no main process within " + std::to_string(timeout_ms) + " ms"; return false; }
            bool launched = false;
            const bool closed = serve_expert_peer(*ch, local, model.n_embd, err, &launched);
            if (launched) return closed;
            // its first launch did not arrive whole
            given_up.add("a main process ended before its first launch" + (closed ? std::string() : ": " + err));
            err.clear();
        }
    } catch (const link::LinkError& e) {
        err = std::string("worker: ") + e.what();
        return false;
    }
}

namespace {
// `lost`: the connection ended before the hello was here, so another one may get it.
std::unique_ptr<RemoteWorker> open_once(std::unique_ptr<link::ByteStream> stream, const WorkerModel& model, int timeout_ms, std::string& err, bool& lost) {
    auto rw = std::make_unique<RemoteWorker>();
    link::ByteStream& watched = *stream;
    watched.watch(true);
    rw->channel = std::make_unique<link::Channel>(std::move(stream), kWorkerWindow, timeout_ms);
    ExpertSet held;
    try {
        lost = true;
        const link::Frame f = rw->channel->recv();
        lost = false;
        watched.watch(false);   // from here on a silent worker is one that computes
        if (f.kind != kHello) { err = "worker: its first frame is not a hello"; return nullptr; }
        if (!decode_hello(f.payload, model, held, err)) return nullptr;
        const std::vector<uint8_t> mine = encode_main(model);
        rw->channel->send(kMainModel, mine.data(), mine.size());
    } catch (const link::LinkError& e) {
        err = std::string("worker: no hello: ") + e.what();
        lost = lost && e.kind == link::Fail::peer_gone;
        return nullptr;
    }
    rw->peer = std::make_unique<RemotePeer>(*rw->channel, std::move(held), model.n_embd);
    return rw;
}
}  // namespace

std::unique_ptr<RemoteWorker> open_expert_worker(std::unique_ptr<link::ByteStream> stream, const WorkerModel& model, int timeout_ms,
                                                 std::string& err) {
    bool lost = false;
    return open_once(std::move(stream), model, timeout_ms, err, lost);
}

std::unique_ptr<RemoteWorker> connect_expert_worker(const Endpoint& ep, const WorkerModel& model, int timeout_ms, std::string& err,
                                                    const std::function<void(const std::string&)>& again) {
    if (ep.port < 1 || ep.port > 65535) { err = "worker: port " + std::to_string(ep.port) + " is outside 1..65535"; return nullptr; }
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);   // for all tries together
    const auto left = [&] { return (int) std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count(); };
    try {
        for (int n = 1, pause_ms = 1000;; ++n, pause_ms *= 2) {
            bool lost = false;
            const int ms = std::max(left(), 1);
            auto rw = open_once(link::tcp_connect(ep.host, (uint16_t) ep.port, ms), model, ms, err, lost);
            if (rw) err.clear();   // of the tries before
            if (rw || !lost) return rw;
            if (n == kConnectTries || left() <= pause_ms) {
                err += "; connections lost this way: " + std::to_string(n);
                return nullptr;
            }
            if (again) again("the connection was lost before the worker's hello came; connecting again in " + std::to_string(pause_ms / 1000) + " s, try " +
                             std::to_string(n + 1) + " of " + std::to_string(kConnectTries));
            std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
        }
    } catch (const link::LinkError& e) {
        err = "worker " + ep.host + ":" + std::to_string(ep.port) + ": " + e.what();
        return nullptr;
    }
}

}  // namespace basalt::core
