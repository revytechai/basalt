// src/backend/ops.cpp - how much of an op table a backend fills.
#include "basalt/backend/backend.hpp"

#include <cstddef>
#include <iterator>

namespace basalt::backend {

namespace {

// The one list of the table's fields, in table order. The summary counts the fields and the names are the vocabulary a workload
// names its ops in, so both uses below read this list and a field is named once.
#define BASALT_OP_FIELDS(X) \
    X(scale) \
    X(add) \
    X(mul) \
    X(silu) \
    X(rms_norm_rows) \
    X(softmax_rows) \
    X(matmul) \
    X(matvec) \
    X(rope) \
    X(kv_write) \
    X(attention) \
    X(matvec_q8_0) \
    X(embed_gather) \
    X(add_rms_norm) \
    X(swiglu) \
    X(argmax) \
    X(sample) \
    X(moe_route) \
    X(moe_gate_up_fp4) \
    X(moe_down_fp4) \
    X(moe_combine) \
    X(quantize_q8_0) \
    X(matvec_i8_rows) \
    X(matvec_fp8_rows) \
    X(matvec_bf16) \
    X(matvec_tokens) \
    X(head_i8_w8a8) \
    X(iq4nl_dequant_rows) \
    X(moe_gate_up_banked) \
    X(moe_down_banked) \
    X(hc_read) \
    X(hc_write) \
    X(ple_block) \
    X(stq_prep) \
    X(stq_rows) \
    X(stq_finish) \
    X(stq_swiglu) \
    X(gdn_conv_silu_l2) \
    X(gdn_alpha_beta) \
    X(gdn_step_norm) \
    X(qsa_attend_splitk) \
    X(qsa_merge) \
    X(qsa_gate_apply) \
    X(kv_append) \
    X(idx_key_append_pool) \
    X(qsa_block_scores) \
    X(qsa_block_topk) \
    X(qsa_topk_sel) \
    X(stq_experts) \
    X(moe_plan) \
    X(moe_code) \
    X(moe_experts) \
    X(dyn_conv2) \
    X(row_topk) \
    X(copy_rows) \
    X(shared_write)

struct Row {
    const char* name;
    bool present;
};

// the fields of the table, in table order, and whether the backend has each of them
std::vector<Row> rows_of(const OpTable& t) {
    return {
#define BASALT_OP_ROW(name) {#name, t.name != nullptr},
        BASALT_OP_FIELDS(BASALT_OP_ROW)
#undef BASALT_OP_ROW
    };
}

// the same names as string literals, so a pointer to one stays valid
constexpr const char* kNames[] = {
#define BASALT_OP_NAME(name) #name,
    BASALT_OP_FIELDS(BASALT_OP_NAME)
#undef BASALT_OP_NAME
};

// the list holds every field of the table, in the table's order: checked by the compiler
constexpr size_t kOffsets[] = {
#define BASALT_OP_OFFSET(name) offsetof(OpTable, name),
    BASALT_OP_FIELDS(BASALT_OP_OFFSET)
#undef BASALT_OP_OFFSET
};
constexpr bool in_table_order() {
    for (size_t i = 0; i < std::size(kOffsets); ++i)
        if (kOffsets[i] != i * sizeof(OpTable::scale)) return false;
    return sizeof(OpTable) == std::size(kOffsets) * sizeof(OpTable::scale);
}
static_assert(in_table_order(), "BASALT_OP_FIELDS names every field of OpTable, in its order");

}  // namespace

size_t row_topk_scratch_floats(int rows, int n, int top) {
    constexpr int kChunk = 4096;   // the elements one first-stage workgroup scans (a backend's kernel for it scans as many)
    if (rows <= 0 || n <= 0 || top <= 0) return 0;
    const size_t chunks = ((size_t) n + kChunk - 1) / kChunk;
    return (size_t) rows * chunks * (size_t) top * 2;   // a score and an id each
}

OpsSummary summarize_ops(const OpTable& t) {
    OpsSummary s;
    for (const Row& r : rows_of(t)) {
        ++s.total;
        if (r.present) ++s.implemented;
        else s.missing.push_back(r.name);
    }
    return s;
}

const std::vector<std::string>& op_table_names() {
    static const std::vector<std::string> names(std::begin(kNames), std::end(kNames));
    return names;
}

int ops_implemented(const OpTable& t) { return summarize_ops(t).implemented; }

std::vector<const char*> ops_missing(const OpTable& t) {
    const OpsSummary s = summarize_ops(t);
    std::vector<const char*> out;
    for (const std::string& m : s.missing)
        for (const char* n : kNames)
            if (m == n) out.push_back(n);
    return out;
}

}  // namespace basalt::backend
