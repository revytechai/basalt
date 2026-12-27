// basalt/platform/socket.hpp - TCP sockets for the remote expert peer's link (core/expert_link.hpp). Non-blocking
// underneath; every wait is a poll with the caller's timeout. Linux and FreeBSD; on Windows every call reports that the
// link is not built there yet.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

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
    /// got = 0 with closed: the other side closed (orderly or reset).
    SocketIo read_some(void* data, size_t n, int timeout_ms, size_t& got);
    void close();

private:
    intptr_t fd_ = -1;
};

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
    SocketIo accept(int timeout_ms, TcpSocket& out, std::string& err);

private:
    intptr_t fd_ = -1;
    uint16_t port_ = 0;
    std::string address_;
    bool not_loopback_ = false;
};

}  // namespace basalt::platform
