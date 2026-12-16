// src/spec/spec_run.cpp - the speculative decoding loop and the runner call (2823). See spec_run.hpp.
//
// Red stub: every call refuses; the implementation follows in the next commit.
#include "spec/spec_run.hpp"

namespace basalt::spec {

bool generate_greedy(Verifier&, Drafter*, const GenerateRequest&, GenerateResult&, std::string& err) {
    err = "spec run: not implemented";
    return false;
}

bool run_with_spec(Verifier&, const SpecRunConfig&, const GenerateRequest&, SpecRunResult&, std::string& err) {
    err = "spec run: not implemented";
    return false;
}

std::string result_header(const std::string&) { return std::string(); }

std::string result_row(const std::string&, const SpecStats&) { return std::string(); }

}  // namespace basalt::spec
