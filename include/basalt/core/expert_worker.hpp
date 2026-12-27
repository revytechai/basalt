// basalt/core/expert_worker.hpp - a basalt expert worker and the main side's connection to it (2816). The worker
// listens (worker-listen), takes one main process, tells it which (layer, expert) pairs it holds in a hello frame, then
// serves its local ExpertPeer with serve_expert_peer. The main side connects, reads the hello, checks the model width
// and gets a RemotePeer over the held set. CUDA-free: the worker's local peer is a PeerExperts in the engine, a
// reference peer in the tests.
#pragma once

#include "basalt/core/expert_link.hpp"
#include "basalt/core/remote_peer.hpp"
#include "basalt/core/worker_options.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

inline constexpr uint32_t kHello = 5;                 ///< worker to main, once, before any launch
inline constexpr uint32_t kHelloVersion = 1;
inline constexpr uint64_t kMaxHeld = 1ull << 20;      ///< pairs one hello may name
inline constexpr uint32_t kWorkerWindow = 4;          ///< frames in flight each way on a worker link

/// The hello's payload: version u32, n_embd i64, count u64, then count pairs of (layer i32, expert i32), little-endian
/// (remote_peer.hpp asserts a little-endian host). False when held names more than kMaxHeld pairs or one past int32.
bool encode_hello(int64_t n_embd, const ExpertSet& held, std::vector<uint8_t>& out, std::string& err);
/// Reads a hello; false with the reason when it is short, long, of another version or width, or names a negative pair.
bool decode_hello(const std::vector<uint8_t>& payload, int64_t n_embd, ExpertSet& held, std::string& err);

/// The worker's listener on worker-listen's address; null with the reason on any failure. An address that is not a loopback one is refused
/// unless allow_network (--worker-allow-network).
std::unique_ptr<link::TcpListener> open_worker_listener(const Endpoint& ep, bool allow_network, std::string& err);
/// What the worker's start line says of it: the address it took, and that the link is neither authenticated nor encrypted.
std::string listening_text(const link::TcpListener& l);

/// How long a new connection may leave the worker's hello unread, or its bytes unmoved, before the worker takes the next one.
inline constexpr int kHelloTakenMs = 30 * 1000;
/// The slowest link a hello is waited for on top of that: 100 bytes a ms (100 KB/s), 84 s more for the largest hello.
inline constexpr int64_t kHelloBytesPerMs = 100;

/// The worker: checks that local holds every pair of held, waits up to timeout_ms on l for a main process, serves local
/// until the main side closes (true) or the link fails (false, err says why). The main process is the first connection that sends
/// a launch. One that ends before that, cleanly or not, or leaves the hello unread for hello_ms and the time its size takes, is
/// closed, `skipped` is told why, and the next one is taken.
bool run_expert_worker(link::TcpListener& l, ExpertPeer& local, const ExpertSet& held, int64_t n_embd, int timeout_ms,
                       std::string& err, int hello_ms = kHelloTakenMs, const std::function<void(const std::string&)>& skipped = {});

/// The main side's link to one worker: the channel and the RemotePeer over it (the peer refers to the channel).
struct RemoteWorker {
    std::unique_ptr<link::Channel> channel;
    std::unique_ptr<RemotePeer> peer;
};

/// Connects to a worker and reads its hello; null with the reason on any failure.
std::unique_ptr<RemoteWorker> connect_expert_worker(const Endpoint& ep, int64_t n_embd, int timeout_ms, std::string& err);
/// The same over a stream already open (the tests' fake link).
std::unique_ptr<RemoteWorker> open_expert_worker(std::unique_ptr<link::ByteStream> stream, int64_t n_embd, int timeout_ms,
                                                 std::string& err);

}  // namespace basalt::core
