// tests/platform/socket_link_built_test.cpp - basalt::platform::kTcpLinkBuilt must agree with what platform/socket.cpp
// actually does: where it is true a loopback listen, connect, accept and one byte each way work; where it is false the
// same calls refuse with a reason. Shared tests branch on the flag, so a flag that lies would skip or break them.
#include "basalt/platform/socket.hpp"

#include <cstdio>
#include <string>
#if BASALT_TCP_LINK_BUILT
#include <fcntl.h>
#include <sys/stat.h>
#endif

using namespace basalt::platform;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %-60s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) ++failures;
}

#if BASALT_TCP_LINK_BUILT
void link_works() {
    std::string err;
    TcpListenSocket l;
    check(l.open("127.0.0.1", 0, ListenOn::loopback, err), "listen on 127.0.0.1:0");
    TcpSocket c = TcpSocket::connect("127.0.0.1", l.port(), 2000, err);
    check(c.valid(), "connect to the listener");
    TcpSocket s;
    check(l.accept(2000, s, err) == SocketIo::ok && s.valid(), "accept the connection");
    const char out = 'x';
    char in = 0;
    size_t got = 0;
    check(c.write_all(&out, 1, 2000) == SocketIo::ok, "write one byte");
    check(s.read_some(&in, 1, 2000, got) == SocketIo::ok && got == 1 && in == 'x', "read the same byte back");
    // the listener and both ends of the connection close in a program this process starts
    int sockets = 0, kept = 0;
    for (int fd = 3; fd < 256; ++fd) {
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISSOCK(st.st_mode)) continue;
        ++sockets;
        kept += (fcntl(fd, F_GETFD) & FD_CLOEXEC) == 0;
    }
    check(sockets >= 3 && kept == 0, "a child process gets none of the open sockets");
}
#else
// Runs only where BASALT_TCP_LINK_BUILT is 0 (Windows today), so no Linux or macOS build exercises it. The refusing
// stubs in platform/socket.cpp set err on every call. Port 1 and 100 ms only bound the call if a stub ever tried.
void link_refuses() {
    std::string err;
    TcpListenSocket l;
    check(!l.open("127.0.0.1", 0, ListenOn::loopback, err) && !err.empty(), "listen refuses with a reason");
    err.clear();
    TcpSocket c = TcpSocket::connect("127.0.0.1", 1, 100, err);
    check(!c.valid() && !err.empty(), "connect refuses with a reason");
}
#endif
}  // namespace

int main() {
    // the one switch the flag and socket.cpp both read: each build holds the one function that applies to it
    static_assert(kTcpLinkBuilt == (BASALT_TCP_LINK_BUILT != 0), "kTcpLinkBuilt reads BASALT_TCP_LINK_BUILT");
#if BASALT_TCP_LINK_BUILT
    link_works();
#else
    link_refuses();
#endif
    std::printf("socket_link_built: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
