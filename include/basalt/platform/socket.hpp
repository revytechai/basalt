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

class TcpListenSocket {
public:
    TcpListenSocket() = default;
    ~TcpListenSocket();
    TcpListenSocket(const TcpListenSocket&) = delete;
    TcpListenSocket& operator=(const TcpListenSocket&) = delete;
    bool open(const std::string& host, uint16_t port, std::string& err);
    uint16_t port() const { return port_; }
    SocketIo accept(int timeout_ms, TcpSocket& out, std::string& err);

private:
    intptr_t fd_ = -1;
    uint16_t port_ = 0;
};

}  // namespace basalt::platform
