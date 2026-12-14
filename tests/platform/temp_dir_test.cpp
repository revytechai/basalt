// tests/platform/temp_dir_test.cpp - platform::temp_dir() on POSIX honours TMPDIR when it names an absolute path, so a
// host whose rules keep scratch off /tmp (or a sandbox) gets the engine's scratch files where it said. CPU only.
#include "basalt/platform/file.hpp"

#include <cstdio>
#include <filesystem>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <cstdlib>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("temp_dir %-56s -> %s\n", what.c_str(), ok ? "ok" : "FAILED");
    failures |= !ok;
}
}  // namespace

int main() {
#if !defined(_WIN32)
    using basalt::platform::temp_dir;
    const std::string own = std::filesystem::current_path().string() + "/temp_dir_test_scratch";
    std::filesystem::create_directories(own);
    ::setenv("TMPDIR", own.c_str(), 1);
    check(temp_dir() == own, "an absolute, writable TMPDIR is used: " + temp_dir());
    ::setenv("TMPDIR", (own + "//").c_str(), 1);
    check(temp_dir() == own, "its trailing separators are dropped: " + temp_dir());
    ::setenv("TMPDIR", (own + "/missing").c_str(), 1);
    check(temp_dir() == "/tmp", "a TMPDIR that does not exist is ignored: " + temp_dir());
    ::chmod(own.c_str(), 0500);
    ::setenv("TMPDIR", own.c_str(), 1);
    check(::geteuid() == 0 || temp_dir() == "/tmp", "a TMPDIR this user cannot write is ignored: " + temp_dir());
    ::chmod(own.c_str(), 0700);
    std::filesystem::remove_all(own);
    ::setenv("TMPDIR", "/", 1);
    check(::geteuid() == 0 ? temp_dir() == "/" : temp_dir() == "/tmp", "the root: kept as the root when writable: " + temp_dir());
    ::setenv("TMPDIR", "relative/dir", 1);
    check(temp_dir() == "/tmp", "a relative TMPDIR is ignored: " + temp_dir());
    ::setenv("TMPDIR", "", 1);
    check(temp_dir() == "/tmp", "an empty TMPDIR is ignored: " + temp_dir());
    ::unsetenv("TMPDIR");
    check(temp_dir() == "/tmp", "no TMPDIR gives /tmp: " + temp_dir());
#endif
    std::printf("temp_dir: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
