// tests/platform/socket_link_built_test.cpp - basalt::platform::kTcpLinkBuilt must agree with what platform/socket.cpp
// actually does: where it is true a loopback listen, connect, accept and one byte each way work; where it is false the
// same calls refuse with a reason. Shared tests branch on the flag, so a flag that lies would skip or break them.
#include "basalt/platform/socket.hpp"

#include <cstdio>
#include <string>

using namespace basalt::platform;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %-60s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) ++failures;
}

void link_works() {
    std::string err;
    TcpListenSocket l;
    check(l.open("127.0.0.1", 0, err), "listen on 127.0.0.1:0");
    TcpSocket c = TcpSocket::connect("127.0.0.1", l.port(), 2000, err);
    check(c.valid(), "connect to the listener");
    TcpSocket s;
    check(l.accept(2000, s, err) == SocketIo::ok && s.valid(), "accept the connection");
    const char out = 'x';
    char in = 0;
    size_t got = 0;
    check(c.write_all(&out, 1, 2000) == SocketIo::ok, "write one byte");
    check(s.read_some(&in, 1, 2000, got) == SocketIo::ok && got == 1 && in == 'x', "read the same byte back");
}

// Runs only where BASALT_TCP_LINK_BUILT is 0 (Windows today), so no Linux or macOS build exercises it. The refusing
// stubs in platform/socket.cpp set err on every call. Port 1 and 100 ms only bound the call if a stub ever tried.
void link_refuses() {
    std::string err;
    TcpListenSocket l;
    check(!l.open("127.0.0.1", 0, err) && !err.empty(), "listen refuses with a reason");
    err.clear();
    TcpSocket c = TcpSocket::connect("127.0.0.1", 1, 100, err);
    check(!c.valid() && !err.empty(), "connect refuses with a reason");
}
}  // namespace

int main() {
    if constexpr (kTcpLinkBuilt) link_works();
    else link_refuses();
    std::printf("socket_link_built: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
