// tests/offload/file_reads_link_test.cpp - the offload layer links core::FileReads exactly once and reads through it: a blob of a
// scratch file lands byte for byte in a place. Built twice, once as an ordinary link and once with the whole `offload` archive
// pulled in (a link that reports a second definition of any symbol), so a build that held two copies of file_reads.cpp fails here.
#include "basalt/core/file_reads.hpp"
#include "basalt/offload/expert_homes.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/offload_file_reads_link_test.bin";
    std::vector<uint8_t> data(3u << 20);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 31 + (i >> 9));
    if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(data.data(), 1, data.size(), f);
        std::fclose(f);
    } else {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 1;
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    basalt::core::FileReads reads;
    std::string err;
    if (fd < 0 || !reads.open(path, fd, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> place(1u << 20, 0);
    reads.start({{12345, place.size(), place.data()}});
    if (!reads.wait(err) || std::memcmp(place.data(), data.data() + 12345, place.size()) != 0) {
        std::fprintf(stderr, "the blob is not the file's bytes: %s\n", err.c_str());
        return 1;
    }
    basalt::offload::Spec spec;   // and the layer's own code is in the same program
    spec.n_layers = 1;
    spec.n_expert = 4;
    spec.card_slots = 1;
    basalt::offload::ExpertHomes homes(spec);
    if (homes.where(0, 0).where != basalt::offload::Where::Card) return 1;
    std::printf("file_reads_link_test: ok\n");
    return 0;
}
