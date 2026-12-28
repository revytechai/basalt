// tests/backend/ops_account.hpp - what an op table fills, counted against the table's own vocabulary (op_table_names), for a test
// that must not hardcode how many ops a backend lacks: the table grows with every pass.
#pragma once
#include "basalt/backend/backend.hpp"

#include <string>
#include <vector>

namespace basalt::backend {

struct OpsAccount {
    int total = 0;                     ///< the ops of the table: every name of op_table_names()
    int filled = 0;                    ///< the ops the table has a function for
    std::vector<std::string> missing;  ///< the names of the ops it has none for, in table order
    std::string problem;               ///< empty when the two lists of the table (summarize_ops, ops_missing) and the vocabulary agree
};

/// The count as `basalt --list-backends` says it: "<filled>/<total>", then ", missing: a, b" when the table lacks any.
inline std::string ops_text(const OpsAccount& a) {
    std::string s = std::to_string(a.filled) + "/" + std::to_string(a.total);
    for (size_t i = 0; i < a.missing.size(); ++i) s += (i == 0 ? ", missing: " : ", ") + a.missing[i];
    return s;
}
/// The same without the names: "<filled>/<total>", as the refusal of a model says it.
inline std::string ops_count(const OpsAccount& a) { return std::to_string(a.filled) + "/" + std::to_string(a.total); }

/// Counted from two lists the library keeps apart (the names of the vocabulary, and the fields the summary reads), which must agree:
/// a field added to one and not the other is a `problem`.
inline OpsAccount account_ops(const OpTable& t) {
    OpsAccount a;
    const std::vector<std::string>& vocabulary = op_table_names();
    for (const char* name : ops_missing(t)) a.missing.push_back(name);
    a.total = (int) vocabulary.size();
    a.filled = a.total - (int) a.missing.size();
    const OpsSummary s = summarize_ops(t);
    if (s.total != a.total)
        a.problem = "the summary counts " + std::to_string(s.total) + " ops, the vocabulary names " + std::to_string(a.total);
    else if (s.implemented != a.filled || s.missing != a.missing)
        a.problem = "the summary and the vocabulary disagree on which ops the table fills";
    return a;
}

}  // namespace basalt::backend
