// basalt/core/expert_link.hpp - the byte link a remote expert peer talks over: framing, sequence numbers, credits.
//
// A Channel carries frames over a ByteStream. Each frame is a 24-byte little-endian header (magic, kind, sequence,
// payload length) and its payload. Kind 0 is the link's own credit frame; callers use kinds from 1. Data frames carry
// one sequence each, counted from 0 per direction, and a frame out of order is a protocol error. Flow control is by
// credits: a sender holds 'window' credits, spends one per data frame and gets one back each time the other side
// takes a frame with recv(), so at most 'window' frames wait unread. The receiver holds the other side to it: both use
// the same window, a data frame beyond it or a credit nobody spent is a protocol error, and a payload takes memory only
// as its bytes arrive, whatever length its header announces. Every wait has the channel's timeout. A stream
// that closes, also part way through a frame, ends in LinkError with Fail::peer_gone ("the other node is gone"),
// never a hang. A timeout part way through a frame, or a protocol error, leaves the stream out of step, so the channel
// then refuses every call with Fail::protocol; a timeout before any byte of a frame moved (waiting for a credit or for a frame) does not.
//
// Two ByteStreams exist: fake_pair() (in-process, bounded, for tests) and TCP (platform/socket.hpp underneath).
#pragma once

#include "basalt/platform/clock.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core::link {

enum class Fail { timeout, peer_gone, protocol };

struct LinkError : std::runtime_error {
    Fail kind;
    LinkError(Fail k, const std::string& what) : std::runtime_error(what), kind(k) {}
};

constexpr uint32_t kMagic = 0x4b4c5342u;          // "BSLK" read as little-endian bytes
constexpr uint64_t kMaxPayload = 256ull << 20;    // a 16,384-token prompt chunk of bf16 rows fits with room
constexpr size_t kHeaderBytes = 24;
constexpr uint32_t kCreditKind = 0;
constexpr int kFrameSilenceMs = 60 * 1000;        // a sender writes a frame in one go: a minute without a byte of it is a dead link

struct Header {
    uint32_t magic = kMagic;
    uint32_t kind = 0;
    uint64_t seq = 0;
    uint64_t len = 0;
};

void encode_header(const Header& h, uint8_t out[kHeaderBytes]);
/// Reads a header; false with the reason when the magic is wrong or the length is over kMaxPayload.
bool decode_header(const uint8_t in[kHeaderBytes], Header& h, std::string& why);

/// A reliable ordered byte stream. read_some returns 0 once the other side has closed and everything sent is read.
/// Both throw LinkError(timeout) when nothing moves within timeout_ms, and write_all LinkError(peer_gone) when the
/// other side has closed.
class ByteStream {
public:
    virtual ~ByteStream() = default;
    virtual void write_all(const void* data, size_t n, int timeout_ms) = 0;
    virtual size_t read_some(void* data, size_t n, int timeout_ms) = 0;
    virtual void close() = 0;
    /// While on, a connection the other side no longer knows shows as closed within seconds instead of never (TcpSocket::watch). Of no use to a
    /// stream that is no connection.
    virtual void watch(bool) {}
};

/// Two connected in-process streams; each direction holds at most capacity bytes, so a large write waits for the reader.
std::pair<std::unique_ptr<ByteStream>, std::unique_ptr<ByteStream>> fake_pair(size_t capacity);

/// The TCP stream (TCP_NODELAY). tcp_connect waits up to timeout_ms for the connection.
std::unique_ptr<ByteStream> tcp_connect(const std::string& host, uint16_t port, int timeout_ms);

/// What TcpListener throws for an address outside this machine that was not allowed.
struct NotLoopback : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Channel;
struct Frame;
/// What a listener offers each connection, and what may come back before one of them starts.
struct Greeting {
    uint32_t kind = 0;                      ///< the frame it sends first
    const std::vector<uint8_t>& payload;
    uint32_t start = 0, close = 0, refusal = 0;   ///< the frame that starts, the one that takes leave, and the one that carries a reason to it
    /// Judges a frame of at most kEarlyBytes that must come before the start frame: empty, or why the connection is refused. None: the start
    /// frame is the first.
    std::function<std::string(const Frame&)> early;
};
inline constexpr uint64_t kEarlyBytes = 256;
/// The connections held at once until one of them starts: enough that a scan does not push out a real one, few descriptors.
inline constexpr size_t kGreetedCallers = 32;

class TcpListener {
public:
    /// Listens on host:port; port 0 takes a free one (port() tells which). Only a loopback address, judged by what host resolves to, unless
    /// allow_network: the link has no authentication and no encryption.
    TcpListener(const std::string& host, uint16_t port, bool allow_network = false);
    ~TcpListener();
    TcpListener(const TcpListener&) = delete;
    TcpListener& operator=(const TcpListener&) = delete;
    uint16_t port() const;
    /// How many connections the system lets wait to be accepted (0: not known), where platform::kListenQueue were asked for.
    int queue() const;
    /// The address host resolved to, as numbers.
    const std::string& address() const;
    /// The next connection; LinkError(timeout) when none comes within timeout_ms.
    std::unique_ptr<ByteStream> accept(int timeout_ms);
    /// Takes connections, offers each the same greeting and returns a channel to the first one that sends a start frame, which is then the first
    /// one it receives. Before that a connection has to take the greeting within take_ms (its credit must be the first thing it sends); then it
    /// may take its time. One that sends what it may not is closed, and so are the others once one has started: `given_up` is told why, and so is
    /// the connection if it has taken the greeting. At most kGreetedCallers are held at once: one more closes the oldest that has not taken the
    /// greeting, or the oldest of all. Null when none has started by `until`.
    std::unique_ptr<Channel> accept_starter(const Greeting& greeting, uint32_t window, int timeout_ms, int take_ms,
                                            std::chrono::steady_clock::time_point until, const std::function<void(const std::string&)>& given_up);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct Frame {
    uint32_t kind = 0;
    uint64_t seq = 0;
    std::vector<uint8_t> payload;
};

class Channel {
public:
    /// `timeout_ms` is the longest wait for a frame, a credit or room to write; once a frame has begun to arrive its next bytes must come
    /// within the shorter of it and `frame_ms`.
    Channel(std::unique_ptr<ByteStream> stream, uint32_t window, int timeout_ms, int frame_ms = kFrameSilenceMs);
    void set_timeout(int timeout_ms) { timeout_ms_ = timeout_ms; }
    /// Goes on where others left off: the frames sent (all taken) and received so far, and the header of the next one, already read.
    void resume(uint64_t sent, uint64_t received, const uint8_t header[kHeaderBytes]);
    /// Sends one data frame (kind >= 1) and returns its sequence; waits for a credit when none is left.
    uint64_t send(uint32_t kind, const void* data, size_t n);
    /// The next data frame, in order; returns one credit to the sender.
    Frame recv();
    uint32_t credits() const { return credits_; }
    void close() { stream_->close(); }

private:
    void read_exact(uint8_t* p, size_t n, bool in_frame);
    void usable() const;
    void write_frame(const Header& h, const void* data, size_t n);
    void take_one();   // reads one frame: a credit adds to credits_, a data frame is checked and queued

    std::unique_ptr<ByteStream> stream_;
    uint32_t window_;       // both sides are given the same one
    uint32_t credits_;
    int timeout_ms_;
    int frame_ms_;
    std::vector<uint8_t> header_;   // of the next frame, when it is read already
    uint64_t send_seq_ = 0;
    uint64_t recv_seq_ = 0;
    std::deque<Frame> pending_;
    bool broken_ = false;   // a frame was cut by a timeout or error; the stream is out of step
};

}  // namespace basalt::core::link
