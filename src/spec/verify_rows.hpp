// src/spec/verify_rows.hpp - the rows of a k-token verify window through one attention branch (2823), CPU reference,
// header-only.
//
// A verify window is the anchor row (the last committed token) plus up to k draft rows. Every row of the window goes
// through each layer; the attention of row r is causal (it sees the committed rows and the window rows up to r), so
// the rows of a window can be computed together, and the MoE branch of every row can be routed first so the union of
// their experts is read once (expert_union in generic_spec.hpp).
//
// This reference computes the rows in order with the model's own decode-step attention, given as `step`. It is the definition a
// batched kernel is held to, not a batched kernel itself. The test checks it against properties that do not depend on
// how it loops: causality (a row's output does not change when later rows change), the cache rows it writes, and its
// refusals.
#pragma once


#include <cstdint>
#include <string>

namespace basalt::spec {

/// One layer's K and V caches, cap_rows rows each.
struct KvRows {
    float* k = nullptr;
    float* v = nullptr;
    int cap_rows = 0;
};

/// `step(x_row, pos, kv, out_row)` runs one decode step of one attention branch at `pos` on the input row x_row [hidden],
/// writing that position's k and v into kv's caches and out_row [hidden]. The caches it writes are the ones checked. Any model's decode-step attention
/// can be passed, so the verify window is model-neutral.
///
/// Runs n rows x [n, hidden] through `step` at positions pos .. pos + n - 1, in order: row r's k and v land in its
/// cache row, and row r attends causally over rows 0 .. pos + r (the step's own rule). out gets [n, hidden]. The caches
/// keep every row written (a rejected draft's rows are overwritten by the next write, see KvWindow).
/// False, with err set and nothing written, for n <= 0, pos < 0, hidden <= 0, kv.cap_rows <= 0,
/// pos + n > kv.cap_rows, or a null pointer.
template <class Step>
inline bool attention_rows(Step&& step, int hidden, const float* x, int n, const KvRows& kv, int pos, float* out,
                           std::string& err) {
    if (n <= 0) { err = "attention rows: no rows"; return false; }
    if (pos < 0) { err = "attention rows: negative position"; return false; }
    if (hidden <= 0) { err = "attention rows: hidden is not positive"; return false; }
    if (kv.cap_rows <= 0) { err = "attention rows: empty cache"; return false; }
    if (!x || !out || !kv.k || !kv.v) { err = "attention rows: null pointer"; return false; }
    if ((int64_t) pos + n > kv.cap_rows) { err = "attention rows: the window runs past the cache"; return false; }
    for (int r = 0; r < n; ++r)
        step(x + (size_t) r * (size_t) hidden, pos + r, kv, out + (size_t) r * (size_t) hidden);
    return true;
}

}  // namespace basalt::spec
