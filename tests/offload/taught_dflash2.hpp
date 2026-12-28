// tests/offload/taught_dflash2.hpp - the small DFlash 2 drafter of dflash2_pack.hpp made to know a text, for the tests that need drafts of the real drafter which are right.
//
// Its layers add nothing, so a draft row stays its token's embedding, normed (the norm's weights are ones). The selector's projection reads the row's first value alone, which must be positive
// for every token, so it is a positive number, the same for every rank; a token's codebook rows spell in signs the token that follows it and the token itself. A draft is then right where the
// next token is among the head's candidates, and wrong elsewhere. The hidden states it reads change nothing: that they are the right ones is dflash2_pass_vulkan_test's and hidden_rows_test's.
#pragma once

#include "dflash2_pack.hpp"
#include "watched_model.hpp"

#include <algorithm>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

struct Taught {
    using Ids = std::vector<int32_t>;
    dflash2_pack::Drafter pack;
    Ids listed;   // the tokens its head scores: `reply` of them, 16 at least

    void write(const std::string& name, const std::function<float(int64_t row, int64_t col)>& f) {
        const dflash2_pack::Tensor& t = pack.tensors.at(name);
        for (int64_t i = 0; i < t.rows * t.cols; ++i) {
            const uint16_t v = basalt::kernels::bf16_from_f32(f(i / t.cols, i % t.cols));
            std::memcpy(pack.section.data() + t.offset + i * 2, &v, 2);
        }
    }
    /// `text`, whose last `reply` tokens are the ones to draft. A text the fixture cannot teach is refused before it is read out of bounds: a reply that is not one or more, a text
    /// shorter than the reply, and a token outside the ones the codebooks know.
    Taught(const Ids& text, int reply, int64_t n = dflash2_pack::N, int64_t vocab = dflash2_pack::VOCAB) : pack(n, vocab) {
        constexpr int32_t kKnown = 1 << dflash2_pack::RANK;   // the signs of a codebook row spell the tokens below it
        if (reply < 1) throw std::invalid_argument("Taught: the number of tokens to draft must be at least 1");
        if ((size_t) reply > text.size()) throw std::invalid_argument("Taught: the text holds fewer tokens than the reply asks for");
        for (const int32_t id : text)
            if (id < 0 || id >= kKnown) throw std::invalid_argument("Taught: a token of the text is outside the ones the codebooks know");
        for (int l = 0; l < dflash2_pack::LAYERS; ++l)
            for (const char* name : {".self_attn.o_proj.weight", ".mlp.down_proj.weight"}) {
                const dflash2_pack::Tensor& t = pack.tensors.at("layers." + std::to_string(l) + name);
                std::fill_n(pack.section.begin() + (std::ptrdiff_t) t.offset, t.bytes, (uint8_t) 0);
            }
        Ids next((size_t) kKnown, 0);
        for (size_t i = text.size() - 1; i-- > 0;) next[(size_t) text[i]] = text[i + 1];
        const auto sign = [](int32_t id, int64_t r) { return (id >> r & 1) != 0 ? 1.0f : -1.0f; };
        write("norm.weight", [](int64_t, int64_t) { return 1.0f; });
        write("candidate_selector.hidden_projection.weight", [](int64_t, int64_t col) { return col == 0 ? 8.0f : 0.0f; });
        write("candidate_selector.predecessor_codebook", [&](int64_t id, int64_t r) { return id < kKnown ? sign(next[(size_t) id], r) : 0.0f; });
        write("candidate_selector.successor_codebook", [&](int64_t id, int64_t r) { return id < kKnown ? sign((int32_t) id, r) : 0.0f; });
        std::set<int32_t> known(text.end() - reply, text.end());
        for (int32_t id = 0; known.size() < 16; ++id) known.insert(id);
        listed.assign(known.begin(), known.end());
    }
};

/// The small model whose embeddings begin with a large positive value, which Taught's selector reads.
inline void raise_embeddings(tiny::Weights& w) {
    for (int id = 0; id < tiny::VOCAB; ++id) w.embed[(size_t) (id * tiny::N)] = vkt::to_half(12.0f);
}

/// `d`, a drafter of the small model's size, as it lies in the model's pack; `instead` replaces settings of its record.
inline modelpack::Beside in_the_pack(const dflash2_pack::Drafter& d, const std::vector<int32_t>& listed, std::map<std::string, std::string> instead = {}) {
    instead.insert({{"mask_token_id", std::to_string(tiny::VOCAB - 1)}, {"target_layers", "[2, 0, 1]"}});
    const std::string record = d.meta(instead);   // {"dflash2": {...}}
    modelpack::Beside b{record.substr(1, record.size() - 2) + ",", {{"dflash2", std::string(d.section.begin(), d.section.end())}}};
    if (!listed.empty()) b.sections.push_back({"mtp/draft_vocab", std::string((const char*) listed.data(), listed.size() * 4)});
    return b;
}
