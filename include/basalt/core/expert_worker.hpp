// basalt/core/expert_worker.hpp - a basalt expert worker and the main side's connection to it. The worker
// listens (worker-listen), takes one main process, tells it which (layer, expert) pairs it holds in a hello frame, then
// serves its local ExpertPeer with serve_expert_peer. The main side connects, reads the hello, checks the model width
// and gets a RemotePeer over the held set. CUDA-free: the worker's local peer is a PeerExperts in the engine, a
// reference peer in the tests.
#pragma once

#include "basalt/core/expert_link.hpp"
#include "basalt/core/remote_peer.hpp"
#include "basalt/core/worker_options.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

inline constexpr uint32_t kHello = 5;                 ///< worker to main, once, before any launch
inline constexpr uint32_t kMainModel = 6;             ///< main to worker, once, in answer to the hello
inline constexpr uint32_t kHelloVersion = 2;          ///< 2: both sides name their pack
inline constexpr uint64_t kMaxHeld = 1ull << 20;      ///< pairs one hello may name
inline constexpr uint32_t kWorkerWindow = 4;          ///< frames in flight each way on a worker link

/// What a pack's experts are, as its section table records them: the same on both sides, or the rows would be another model's. All zero: not
/// known. basalt::moe::expert_identity() makes it.
using PackId = std::array<uint8_t, 32>;
struct WorkerModel {
    int64_t n_embd = 0;
    PackId pack{};
};

/// The hello's payload: version u32, n_embd i64, count u64, the pack's 32 bytes, then count pairs of (layer i32, expert i32), little-endian
/// (remote_peer.hpp asserts a little-endian host). False when held names more than kMaxHeld pairs or one past int32.
bool encode_hello(const WorkerModel& model, const ExpertSet& held, std::vector<uint8_t>& out, std::string& err);
/// Reads a hello; false with the reason when it is short, long, of another version, width or pack, or names a negative pair.
bool decode_hello(const std::vector<uint8_t>& payload, const WorkerModel& model, ExpertSet& held, std::string& err);

/// The worker's listener on worker-listen's address; null with the reason on any failure. An address that is not a loopback one is refused
/// unless allow_network (--worker-allow-network).
std::unique_ptr<link::TcpListener> open_worker_listener(const Endpoint& ep, bool allow_network, std::string& err);
/// What the worker's start line says of it: the address it took, and that the link is neither authenticated nor encrypted.
std::string listening_text(const link::TcpListener& l);
/// What it says when the system lets fewer than `asked` connections wait (`queue`, 0: not known); empty when there is nothing to say.
std::string short_queue_text(int queue, int asked);

/// The main process's answer to the hello: version u32 and its pack's 32 bytes; and the worker's check of it, empty when it is the same pack.
std::vector<uint8_t> encode_main(const WorkerModel& model);
std::string check_main(const link::Frame& f, const WorkerModel& model);

/// How long a connection has to take the worker's hello. Others are taken meanwhile, so one that never does holds nobody up.
inline constexpr int kHelloTakenMs = 30 * 1000;
/// The slowest link a hello is waited for on top of that: 100 bytes a ms (100 KB/s), 84 s more for the largest hello.
inline constexpr int64_t kHelloBytesPerMs = 100;

/// The worker: checks that local holds every pair of held, waits up to timeout_ms on l for a main process, serves local
/// until the main side closes (true) or the link fails (false, err says why). The main process is the first connection that sends
/// a launch; several can be connected until then. One that ends before that, cleanly or not, that has not taken the hello after hello_ms and the
/// time its size takes, or that is still there when another has launched, is closed, and `skipped` is told why.
bool run_expert_worker(link::TcpListener& l, ExpertPeer& local, const ExpertSet& held, const WorkerModel& model, int timeout_ms,
                       std::string& err, int hello_ms = kHelloTakenMs, const std::function<void(const std::string&)>& skipped = {});

/// The main side's link to one worker: the channel and the RemotePeer over it (the peer refers to the channel).
struct RemoteWorker {
    std::unique_ptr<link::Channel> channel;
    std::unique_ptr<RemotePeer> peer;

    RemoteWorker() = default;
    RemoteWorker(const RemoteWorker&) = delete;
    RemoteWorker& operator=(const RemoteWorker&) = delete;
    /// Tells the worker that this side is done, so that it ends cleanly and does not take the end for a lost link.
    ~RemoteWorker() {
        if (peer) peer->close();
    }
};

/// Connects to a worker and reads its hello, timeout_ms at most; null with the reason on any failure. A connection that is lost before the hello
/// (a worker's full queue turns one away, and the system may not say so) is made again, kConnectTries in all, and `again` is told each time.
std::unique_ptr<RemoteWorker> connect_expert_worker(const Endpoint& ep, const WorkerModel& model, int timeout_ms, std::string& err,
                                                    const std::function<void(const std::string&)>& again = {});
inline constexpr int kConnectTries = 6;   ///< with pauses of 1, 2, 4, 8 and 16 s between them
/// The same over a stream already open (the tests' fake link).
std::unique_ptr<RemoteWorker> open_expert_worker(std::unique_ptr<link::ByteStream> stream, const WorkerModel& model, int timeout_ms,
                                                 std::string& err);

}  // namespace basalt::core
