// tests/platform/direct_file_backing_test.cpp - DirectFile::open with a descriptor of the file: it reads past the file cache where an open by path does, and it stays on that file when the path goes to
// another one or to none.
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::platform;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++g_fail;
}

constexpr size_t kBytes = 3 * DirectFile::alignment();

bool write_file(const std::string& path, unsigned char value) {
    std::FILE* f = open_file_utf8(path, "wb");
    if (f == nullptr) return false;
    const std::vector<unsigned char> bytes(kBytes, value);
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

/// Opens the file of `fd`, and says whether its bytes are all `value`; `direct`: whether it reads past the cache.
bool reads(const std::string& path, int fd, unsigned char value, bool& direct) {
    DirectFile file;
    std::string err;
    if (!file.open(path, err, 1, FileCache::Bypass, fd)) {
        std::printf("open: %s\n", err.c_str());
        return false;
    }
    direct = file.bypasses_cache();
    void* memory = DirectFile::alloc_aligned(kBytes);
    if (memory == nullptr) return false;
    std::memset(memory, 0, kBytes);
    const bool ok = file.size() == kBytes && file.read_all(0, memory, kBytes, err);
    const auto* bytes = static_cast<const unsigned char*>(memory);
    bool same = ok;
    for (size_t i = 0; i < kBytes; ++i) same = same && bytes[i] == value;
    DirectFile::free_aligned(memory);
    return same;
}

}  // namespace

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/direct_backing_" + std::to_string((long long) process_id()), moved = path + ".moved";
    if (!write_file(path, 0x5A)) {
        std::printf("FAIL: cannot write %s\n", path.c_str());
        return 1;
    }
    const int fd = open_fd_utf8(path);
    check(fd >= 0, "a descriptor of the file");
    bool by_path = false, by_fd = false, replaced = false, deleted = false;
    check(reads(path, -1, 0x5A, by_path), "by path: the file's bytes");
    check(reads(path, fd, 0x5A, by_fd), "by descriptor: the file's bytes");
    const int probe = open_unbuffered(path);   // whether this file system reads past the cache at all
    check(by_path == (probe >= 0) && by_fd == by_path, "past the cache by path and by descriptor, where the file system can");
    close_fd(probe);
#if !defined(_WIN32)
    check(std::rename(path.c_str(), moved.c_str()) == 0 && write_file(path, 0x11), "another file at the path");
    check(reads(path, fd, 0x5A, replaced), "the path goes to another file: the first file's bytes");
    check(replaced == by_path, "the path goes to another file: still past the cache");
    check(std::remove(moved.c_str()) == 0, "the file deleted");
    check(reads(path, fd, 0x5A, deleted), "the file deleted: its bytes all the same");   // through the cache where the system can name it no more
#endif
    close_fd(fd);
    std::remove(path.c_str());
    std::remove(moved.c_str());
    std::printf("direct_file_backing_test: %s (past the cache by path %d, by descriptor %d, after a rename %d, after the deletion %d)\n", g_fail == 0 ? "ok" : "FAILED", by_path, by_fd, replaced, deleted);
    return g_fail == 0 ? 0 : 1;
}
