// tests/backend/microbench_shared.hpp - the step the microbench and the kernel choices test share: the arguments of one decode attention call, built from the geometry and the buffers.
//
// Its own header, not vulkan_test.hpp's: only these two tests need it, and a test that still has its own function of one of these names would find two of it if every test saw them.
#pragma once

#include "vulkan_test.hpp"

namespace vkt {

/// The geometry of one decode attention call: the query heads, the key/value heads, the head's width, the page size, the split-K's capacity and its chunk.
struct AttendGeometry {
    int heads = 0, kv_heads = 0, head_dim = 0, page_size = 0, cap = 0, chunk = 64;
};

/// The arguments of one attention call: the buffers it reads and writes, and the geometry it runs on.
inline QsaAttendArgs attend_args(const AttendGeometry& g, const Span& q, const Span& k, const Span& v, const Span& page_table, const Span& sel,
                                 const Span& partials, const Span& out) {
    QsaAttendArgs a;
    a.q = q; a.k = k; a.v = v; a.page_table = page_table; a.sel = sel; a.partials = partials; a.out = out;
    a.n_q = 1; a.n_head = g.heads; a.n_head_kv = g.kv_heads; a.head_dim = g.head_dim;
    a.page_size = g.page_size; a.cap = g.cap; a.chunk = g.chunk;
    a.scale = 1.0f / 16.0f; a.int8 = false;
    return a;
}

}  // namespace vkt
