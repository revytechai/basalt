// src/spec/verify_rows.hpp - the rows of a k-token verify window through one attention branch (2823), CPU reference,
// header-only.
//
// A verify window is the anchor row (the last committed token) plus up to k draft rows. Every row of the window goes
// through each layer; the attention of row r is causal (it sees the committed rows and the window rows up to r), so
// the rows of a window can be computed together, and the MoE branch of every row can be routed first so the union of
// their experts is read once (expert_union in generic_spec.hpp).
//
// This reference computes the rows in order with the decode-step op ref::attention_branch. It is the definition a
// batched kernel is held to, not a batched kernel itself. The test checks it against properties that do not depend on
// how it loops: causality (a row's output does not change when later rows change), the cache rows it writes, and its
// refusals.
#pragma once

#include "models/ergo/ref_ops.hpp"

#include <cstdint>
#include <string>

namespace basalt::spec {

/// One layer's K and V caches, cap_rows rows each.
struct KvRows {
    float* k = nullptr;
    float* v = nullptr;
    int cap_rows = 0;
};

/// Runs n rows x [n, hidden] (each row BF16-rounded, as attention_branch takes its input) through one attention
/// branch at positions pos .. pos + n - 1: every row's k and v land in its cache row, and row r attends causally over
/// rows 0 .. pos + r. out gets [n, hidden]. kv.k and kv.v hold kv.cap_rows rows each. The caches keep every row written (a
/// rejected draft's rows are overwritten by the next write, see KvWindow).
/// False, with err set and nothing written, for n <= 0, pos < 0, cap_rows <= 0, pos + n > cap_rows, or a null pointer.
inline bool attention_rows(const basalt::models::ergo::ref::AttnWeights& a, const float* x, int n, const KvRows& kv,
                           int pos, float* out, std::string& err) {
    float* const k_cache = kv.k;
    float* const v_cache = kv.v;
    const int cap_rows = kv.cap_rows;
    if (n <= 0) { err = "attention rows: no rows"; return false; }
    if (pos < 0) { err = "attention rows: negative position"; return false; }
    if (cap_rows <= 0) { err = "attention rows: empty cache"; return false; }
    if (!x || !out || !k_cache || !v_cache) { err = "attention rows: null pointer"; return false; }
    if ((int64_t) pos + n > cap_rows) { err = "attention rows: the window runs past the cache"; return false; }
    for (int r = 0; r < n; ++r)
        basalt::models::ergo::ref::attention_branch(a, x + (size_t) r * (size_t) a.hidden, k_cache, v_cache, pos + r,
                                                   out + (size_t) r * (size_t) a.hidden);
    return true;
}

}  // namespace basalt::spec
