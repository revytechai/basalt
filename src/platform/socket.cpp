// src/platform/socket.cpp - TCP sockets (basalt/platform/socket.hpp): the raw socket calls of the expert link.
#include "basalt/platform/socket.hpp"

#if !BASALT_TCP_LINK_BUILT  // the header decides; kTcpLinkBuilt reads the same switch

namespace basalt::platform {
TcpSocket::~TcpSocket() = default;
TcpSocket& TcpSocket::operator=(TcpSocket&& o) noexcept { fd_ = o.fd_; o.fd_ = -1; return *this; }
TcpSocket TcpSocket::connect(const std::string&, uint16_t, int, std::string& err) {
    err = "the expert link's TCP backend is not built on Windows yet";
    return {};
}
SocketIo TcpSocket::write_all(const void*, size_t, int) { return SocketIo::error; }
SocketIo TcpSocket::read_some(void*, size_t, int, size_t& got) { got = 0; return SocketIo::error; }
void TcpSocket::close() {}
TcpListenSocket::~TcpListenSocket() = default;
bool TcpListenSocket::open(const std::string&, uint16_t, ListenOn, std::string& err) {
    err = "the expert link's TCP backend is not built on Windows yet";
    return false;
}
SocketIo TcpListenSocket::accept(int, TcpSocket&, std::string& err) {
    err = "the expert link's TCP backend is not built on Windows yet";
    return SocketIo::error;
}
}  // namespace basalt::platform

#else

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace basalt::platform {
namespace {
bool nonblocking_nodelay(int fd) {
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0) return false;
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) return false;   // a program this process starts does not get the link
    int one = 1;
    return setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one) == 0;
}
// 1 ready, 0 timeout, -1 error
int wait_for(int fd, short events, int timeout_ms) {
    pollfd p{fd, events, 0};
    for (;;) {
        int r = poll(&p, 1, timeout_ms);
        if (r < 0 && errno == EINTR) continue;
        return r < 0 ? -1 : (r == 0 ? 0 : 1);
    }
}
// The connections that may wait to be accepted, enough for a burst with a main process at its end. The system cuts it down to its own limit
// (128 by default on FreeBSD). A caller that finds the queue full may believe it is connected without being in it.
constexpr int kListenQueue = 512;

bool gone(int e) { return e == EPIPE || e == ECONNRESET || e == ENOTCONN || e == ECONNABORTED || e == EBADF; }

// 127.0.0.0/8 or ::1. An IPv4 address written as an IPv6 one (::ffff:127.0.0.1) counts as not: the caller names the IPv4 one.
bool is_loopback(const sockaddr* a) {
    if (a->sa_family == AF_INET) {
        sockaddr_in in;
        std::memcpy(&in, a, sizeof in);
        return (ntohl(in.sin_addr.s_addr) >> 24) == 127;
    }
    if (a->sa_family != AF_INET6) return false;
    sockaddr_in6 in6;
    std::memcpy(&in6, a, sizeof in6);
    return IN6_IS_ADDR_LOOPBACK(&in6.sin6_addr);
}
std::string numeric_address(const addrinfo* a) {
    char text[NI_MAXHOST];
    return getnameinfo(a->ai_addr, a->ai_addrlen, text, sizeof text, nullptr, 0, NI_NUMERICHOST) == 0 ? text : "?";
}
}  // namespace

TcpSocket::~TcpSocket() { close(); }
TcpSocket& TcpSocket::operator=(TcpSocket&& o) noexcept {
    if (this != &o) { close(); fd_ = o.fd_; o.fd_ = -1; }
    return *this;
}

TcpSocket TcpSocket::connect(const std::string& host, uint16_t port, int timeout_ms, std::string& err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string service = std::to_string(port);
    if (int r = getaddrinfo(host.c_str(), service.c_str(), &hints, &res); r != 0) {
        err = "cannot resolve " + host + ": " + gai_strerror(r);
        return {};
    }
    err = "no address for " + host;
    for (addrinfo* a = res; a; a = a->ai_next) {
        int fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) { err = std::strerror(errno); continue; }
        if (!nonblocking_nodelay(fd)) { err = std::strerror(errno); ::close(fd); continue; }
        int r = ::connect(fd, a->ai_addr, a->ai_addrlen);
        if (r != 0 && errno == EINPROGRESS) {
            int w = wait_for(fd, POLLOUT, timeout_ms);
            int soerr = 0;
            socklen_t len = sizeof soerr;
            if (w == 1 && getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &len) == 0 && soerr == 0) r = 0;
            else err = w == 0 ? "connect to " + host + " timed out" : std::string(std::strerror(soerr ? soerr : errno));
        } else if (r != 0) {
            err = std::strerror(errno);
        }
        if (r == 0) { freeaddrinfo(res); err.clear(); return TcpSocket(fd); }
        ::close(fd);
    }
    freeaddrinfo(res);
    return {};
}

SocketIo TcpSocket::write_all(const void* data, size_t n, int timeout_ms) {
    if (fd_ < 0) return SocketIo::closed;
    const char* p = static_cast<const char*>(data);
    while (n) {
        ssize_t w = ::send((int) fd_, p, n, MSG_NOSIGNAL);
        if (w > 0) { p += w; n -= (size_t) w; continue; }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            int r = wait_for((int) fd_, POLLOUT, timeout_ms);
            if (r == 0) return SocketIo::timeout;
            if (r < 0) return SocketIo::error;
            continue;
        }
        return (w < 0 && gone(errno)) ? SocketIo::closed : SocketIo::error;
    }
    return SocketIo::ok;
}

SocketIo TcpSocket::read_some(void* data, size_t n, int timeout_ms, size_t& got) {
    got = 0;
    if (fd_ < 0) return SocketIo::closed;
    for (;;) {
        ssize_t r = ::recv((int) fd_, data, n, 0);
        if (r > 0) { got = (size_t) r; return SocketIo::ok; }
        if (r == 0) return SocketIo::closed;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            int w = wait_for((int) fd_, POLLIN, timeout_ms);
            if (w == 0) return SocketIo::timeout;
            if (w < 0) return SocketIo::error;
            continue;
        }
        return gone(errno) ? SocketIo::closed : SocketIo::error;
    }
}

void TcpSocket::close() {
    if (fd_ >= 0) { ::close((int) fd_); fd_ = -1; }
}

TcpListenSocket::~TcpListenSocket() {
    if (fd_ >= 0) ::close((int) fd_);
}

bool TcpListenSocket::open(const std::string& host, uint16_t port, ListenOn on, std::string& err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string service = std::to_string(port);
    if (int r = getaddrinfo(host.c_str(), service.c_str(), &hints, &res); r != 0) {
        err = "cannot resolve " + host + ": " + gai_strerror(r);
        return false;
    }
    address_ = numeric_address(res);
    not_loopback_ = on == ListenOn::loopback && !is_loopback(res->ai_addr);
    if (not_loopback_) {
        err = "'" + host + "' (" + address_ + ") is not a loopback address";
        freeaddrinfo(res);
        return false;
    }
    int fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    int one = 1;
    bool ok = fd >= 0 && setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) == 0 &&
              ::bind(fd, res->ai_addr, res->ai_addrlen) == 0 && ::listen(fd, kListenQueue) == 0;
    if (ok) {
        int fl = fcntl(fd, F_GETFL, 0);
        ok = fl >= 0 && fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0 && fcntl(fd, F_SETFD, FD_CLOEXEC) == 0;
    }
    sockaddr_storage ss{};
    socklen_t len = sizeof ss;
    if (ok) ok = getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &len) == 0;
    freeaddrinfo(res);
    if (!ok) {
        err = "cannot listen on " + host + ":" + service + ": " + std::strerror(errno);
        if (fd >= 0) ::close(fd);
        return false;
    }
    port_ = ntohs(ss.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port
                                            : reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
    fd_ = fd;
    return true;
}

SocketIo TcpListenSocket::accept(int timeout_ms, TcpSocket& out, std::string& err) {
    for (;;) {
        int c = ::accept((int) fd_, nullptr, nullptr);
        if (c >= 0) {
            if (!nonblocking_nodelay(c)) { ::close(c); continue; }   // reset since accept(): this connection's fault, not the listener's
            out = TcpSocket(c);
            return SocketIo::ok;
        }
        if (errno == EINTR || errno == ECONNABORTED) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) { err = std::strerror(errno); return SocketIo::error; }
        int w = wait_for((int) fd_, POLLIN, timeout_ms);
        if (w == 0) return SocketIo::timeout;
        if (w < 0) { err = std::strerror(errno); return SocketIo::error; }
    }
}

}  // namespace basalt::platform

#endif
