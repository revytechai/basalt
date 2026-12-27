// tests/backend/kvqsa_shared.hpp - what the KV-cache, QSA and GDN tests of the Vulkan backend share: the bytes of a span, the attend over a selection, and
// the program that runs one mode of a test. Each of the tests keeps its own fixtures, references and cases.
#pragma once

#include "vulkan_test_util.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace vkt {

/// The bytes of a span's buffer at `byte_offset`, once the device is idle; a download that fails is reported.
inline std::vector<uint8_t> read_bytes(Device& d, const Span& s, uint64_t byte_offset, uint64_t bytes) {
    std::vector<uint8_t> v(bytes);
    Outcome o = d.sync();
    if (o.ok) o = d.download(s.buf, byte_offset, v.data(), bytes, d.queue());
    if (!o.ok) { std::printf("FAIL: download: %s\n", o.why.c_str()); ++g_fail; }
    return v;
}

/// The span's buffer, freed; a span of no bytes is not freed.
inline void release(Device& d, const Span& s) {
    Buffer b = s.buf;
    if (b.bytes != 0) d.free(b);
}

/// The geometry of an attend over a selection: the queries, the query heads and the key/value heads, the head's width, the cells a page holds, the width of
/// a selection, the chunk the partials are summed in, the scale of the scores and whether the pool holds int8 codes.
struct AttendShape {
    int n_q, n_head, n_head_kv, head_dim, page_size, cap, chunk;
    float scale;
    bool int8;
};

/// The attend over a selection: the geometry on the args, the split-k attend, and the merge that joins its partials.
inline Outcome attend_splitk_merge(Device& dev, QsaAttendArgs& a, const AttendShape& shape) {
    a.n_q = shape.n_q;
    a.n_head = shape.n_head;
    a.n_head_kv = shape.n_head_kv;
    a.head_dim = shape.head_dim;
    a.page_size = shape.page_size;
    a.cap = shape.cap;
    a.chunk = shape.chunk;
    a.scale = shape.scale;
    a.int8 = shape.int8;
    Outcome o = dev.ops().qsa_attend_splitk(dev, dev.queue(), a);
    if (o.ok) o = dev.ops().qsa_merge(dev, dev.queue(), a);
    return o;
}

/// A mode of a test program: its name and what it runs on the device.
struct Mode {
    const char* name;
    int (*run)(Device&);
};

/// A test program with modes: the mode is the first argument, the device is opened and announced, the mode's function runs and the program finishes with its
/// name; another mode prints the usage and gives 2.
template <size_t N>
int run_modes(int argc, char** argv, const char* name, const char* usage, const Mode (&modes)[N]) {
    const std::string mode = argc > 1 ? argv[1] : "";
    Env e;
    VulkanDevice& dev = open_and_announce(e);
    for (const Mode& m : modes) {
        if (mode != m.name) continue;
        m.run(dev);
        return finish(name);
    }
    std::printf("%s", usage);
    return 2;
}

}  // namespace vkt
