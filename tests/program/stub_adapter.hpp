// tests/program/stub_adapter.hpp - a model adapter that describes nothing: the tests that need an adapter only for its architecture name and a pre-tokenizer
// that makes a piece of the whole text.
#pragma once

#include "basalt/model/adapter.hpp"

namespace stub {

struct StubAdapter final : basalt::model::ModelAdapter {
    const char* arch_name;
    const char* pretokenizer_name;
    StubAdapter(const char* arch, const char* pretokenizer) : arch_name(arch), pretokenizer_name(pretokenizer) {}
    const char* arch() const override { return arch_name; }
    std::string validate(const basalt::GgufFile&) const override { return ""; }
    basalt::model::ModelDesc describe(const basalt::GgufFile&) const override { return {}; }
    basalt::model::TokenizerSpec tokenizer_spec() const override { return {}; }
    int max_slots() const override { return 1; }
    basalt::program::GpuModes gpu_modes() const override { return {}; }
    basalt::model::TokenNames token_names() const override { return {}; }
    static void whole(const char*, size_t n, std::vector<size_t>& ends) { if (n != 0) ends.push_back(n); }
    PreTokenizer pretokenizer() const override { return {pretokenizer_name, whole}; }
    basalt::program::grammar::ToolForm tool_form() const override { return {}; }
};

}  // namespace stub
