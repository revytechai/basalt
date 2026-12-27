// basalt/platform/socket.hpp - TCP sockets for the remote expert peer's link (core/expert_link.hpp). Non-blocking
// underneath; every wait is a poll with the caller's timeout. Linux and FreeBSD; on Windows every call reports that the
// link is not built there yet.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::platform {

/// Whether the TCP link is built on this platform. Callers branch on this instead of on OS macros; on Windows every
/// socket call reports that the link is not built there yet.
// BASALT_TCP_LINK_BUILT is the one switch: platform/socket.cpp picks its real or refusing implementation from it.
#if defined(_WIN32)
#define BASALT_TCP_LINK_BUILT 0
#else
#define BASALT_TCP_LINK_BUILT 1
#endif
inline constexpr bool kTcpLinkBuilt = BASALT_TCP_LINK_BUILT != 0;

enum class SocketIo { ok, timeout, closed, error };

class TcpSocket {
public:
    TcpSocket() = default;
    explicit TcpSocket(intptr_t fd) : fd_(fd) {}
    ~TcpSocket();
    TcpSocket(TcpSocket&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
    TcpSocket& operator=(TcpSocket&& o) noexcept;
    TcpSocket(const TcpSocket&) = delete;
    TcpSocket& operator=(const TcpSocket&) = delete;

    bool valid() const { return fd_ >= 0; }
    /// Connects with TCP_NODELAY; an invalid socket and the reason in err when it fails or times out.
    static TcpSocket connect(const std::string& host, uint16_t port, int timeout_ms, std::string& err);
    /// closed: the other side reset or closed. timeout: no room for timeout_ms.
    SocketIo write_all(const void* data, size_t n, int timeout_ms);
    /// The same for as much as there is room for, `put` bytes of it.
    SocketIo write_some(const void* data, size_t n, int timeout_ms, size_t& put);
    /// got = 0 with closed: the other side closed (orderly or reset).
    SocketIo read_some(void* data, size_t n, int timeout_ms, size_t& got);
    /// While on, asks the other side now and then whether it still knows the connection: one that is lost shows as closed or error after
    /// kWatchIdleS seconds without a byte, or kWatchCount probes later when nothing answers. The system answers for a program that is busy.
    /// Off: the system's usual two hours; it still asks.
    void watch(bool on);
    void close();
    intptr_t fd() const { return fd_; }

private:
    intptr_t fd_ = -1;
};

inline constexpr int kWatchIdleS = 5, kWatchEveryS = 2, kWatchCount = 4;
/// A system's usual keepalive: two hours of quiet, then a probe every 75 s, eight of them (FreeBSD's defaults; Linux sends nine).
inline constexpr int kUsualKeepIdleS = 7200, kUsualKeepEveryS = 75, kUsualKeepCount = 8;

/// The connections a listener asks the system to let wait until they are accepted, enough for a burst with a main process at its end.
inline constexpr int kListenQueue = 512;
/// Whether this system tells how many it lets wait (TcpListenSocket::queue).
#if defined(__FreeBSD__) || defined(__linux__)
inline constexpr bool kListenQueueKnown = true;
#else
inline constexpr bool kListenQueueKnown = false;
#endif

/// Which addresses a listener may take: only this machine's own (127.0.0.0/8 and ::1), or any.
enum class ListenOn { loopback, any };

class TcpListenSocket {
public:
    TcpListenSocket() = default;
    ~TcpListenSocket();
    TcpListenSocket(const TcpListenSocket&) = delete;
    TcpListenSocket& operator=(const TcpListenSocket&) = delete;
    /// Listens on the first address `host` resolves to. With ListenOn::loopback that address, not the text, must be a loopback one (an empty
    /// host or a wildcard is not); otherwise nothing is opened and not_loopback() is true.
    bool open(const std::string& host, uint16_t port, ListenOn on, std::string& err);
    uint16_t port() const { return port_; }
    /// The address `host` resolved to, as numbers.
    const std::string& address() const { return address_; }
    bool not_loopback() const { return not_loopback_; }
    /// How many the system lets wait: it cuts kListenQueue down to its own limit. 0: not known here.
    int queue() const;
    SocketIo accept(int timeout_ms, TcpSocket& out, std::string& err);
    intptr_t fd() const { return fd_; }

private:
    intptr_t fd_ = -1;
    uint16_t port_ = 0;
    std::string address_;
    bool not_loopback_ = false;
};

/// One of several sockets to wait for: ready when it can be read (a connection waits, for a listener) or has closed, and with `write` when there is
/// room to write too.
struct SocketWait {
    intptr_t fd = -1;
    bool write = false;
    bool ready = false;
};
/// Waits until one of them is ready, timeout_ms at most, and marks those that are.
void wait_any(std::vector<SocketWait>& sockets, int timeout_ms);

}  // namespace basalt::platform
