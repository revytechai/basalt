// tests/offload/dflash2_weights_test.cpp - the DFlash 2 drafter of a pack, read for a backend (models/qwen4a3b/dflash2_weights.hpp). Host only.
//
// A small drafter is written as the converter writes one (dflash2_pack.hpp). Every matrix must come back value for value, whole and in pieces, and a record that states something else is
// refused in words, before a wrong byte is read as a weight.
#include "dflash2_pack.hpp"

#include "basalt/models/qwen4a3b/dflash2_weights.hpp"

#include <array>
#include <cstdio>
#include <functional>

namespace q4 = basalt::models::qwen4a3b;
namespace core = basalt::core;
using namespace dflash2_pack;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL %s\n", what.c_str());
    ++g_fail;
}

const q4::Dflash2Target kTarget{N, LAYERS_OF_TARGET, VOCAB};

bool open(q4::Dflash2Weights& w, const std::string& meta, const core::FileRange& section, const core::FileRange& vocab, std::string& err) {
    core::Json j;
    if (!core::parse_json(meta.data(), meta.size(), j, err)) { check(false, "the test's own record: " + err); return false; }
    return w.open(j, section, vocab, kTarget, err);
}

void reads_every_matrix(const Drafter& d, const core::FileRange& section) {
    q4::Dflash2Weights w;
    std::string err;
    if (!open(w, d.meta(), section, {}, err)) return check(false, "a good drafter is refused: " + err);
    check(w.shape.block == 8 && w.shape.mask_id == 299 && w.shape.causal && w.shape.theta == 1e7f && w.shape.targets == std::vector<int>({2, 5, 9}) && w.listed.empty(), "the settings");
    std::vector<const q4::Dflash2Matrix*> all = w.matrices();
    check(all.size() == 2 + 9 * LAYERS, "the matrices");
    all.insert(all.end(), {&w.predecessor, &w.successor});
    uint64_t values = 0;
    for (const q4::Dflash2Matrix* m : all) {
        const Tensor& t = d.tensors.at(m->name);
        std::vector<uint16_t> got;
        check(m->rows == t.rows && m->cols == t.cols && w.rows(*m, 0, m->rows, got, err) && got == t.want, m->name + ": whole");
        check(m->scale == (t.type == "NVFP4_PLANES" ? t.scale : 1.0f), m->name + ": its scale");
        std::vector<uint16_t> joined;   // pieces that begin and end inside a tile of 128 rows, and cross one
        for (int64_t at = 0, n = 1; at < m->rows; at += n, n = n * 3 + 1) {
            n = std::min(n, m->rows - at);
            check(w.rows(*m, at, n, got, err), m->name + ": a piece: " + err);
            joined.insert(joined.end(), got.begin(), got.end());
        }
        check(joined == t.want, m->name + ": in pieces");
        check(!w.rows(*m, m->rows - 1, 2, got, err) && err.find(m->name) != std::string::npos, m->name + ": a row past its end");
        if (m != &w.predecessor && m != &w.successor) values += (uint64_t) (m->rows * m->cols);
    }
    check(w.bf16_bytes() == values * 2, "bf16_bytes");
    const auto same = [&](const std::vector<float>& got, const std::string& name) {
        const std::vector<uint16_t>& want = d.tensors.at(name).want;
        bool ok = got.size() == want.size();
        for (size_t i = 0; ok && i < got.size(); ++i) ok = got[i] == basalt::kernels::f32_from_bf16(want[i]);
        check(ok, name);
    };
    same(w.context_norm, "hidden_norm.weight");
    same(w.norm, "norm.weight");
    same(w.layers[1].attn_norm, "layers.1.input_layernorm.weight");
    same(w.layers[1].mlp_norm, "layers.1.post_attention_layernorm.weight");
    same(w.layers[0].q_norm, "layers.0.self_attn.q_norm.weight");
    same(w.layers[0].k_norm, "layers.0.self_attn.k_norm.weight");
    same(w.layers[1].base_attn, "layers.1.attention_conv.base_kernel");
    same(w.layers[1].base_mlp, "layers.1.mlp_conv.base_kernel");
}

void refuses(const Drafter& good, const core::FileRange& section, const Files& files) {
    int asked = 0;
    const auto no = [&](const std::string& meta, const core::FileRange& s, const core::FileRange& vocab, const char* word) {
        q4::Dflash2Weights w;
        std::string err;
        check(!open(w, meta, s, vocab, err) && err.rfind("dflash2: ", 0) == 0 && err.find(word) != std::string::npos, std::string("refused with \"") + word + "\", it says: " + err);
        ++asked;
    };
    const auto changed = [&](const std::string& name, const std::function<void(Tensor&)>& change) {
        Drafter d = good;
        change(d.tensors.at(name));
        return d.meta();
    };
    // the settings
    for (const auto& [key, value, word] : std::vector<std::array<const char*, 3>>{
             {"layers", "", "layers"}, {"layers", "-2", "layers"}, {"block", "17", "shape"}, {"block", "1", "shape"}, {"head_dim", "64", "shape"}, {"kv_heads", "0", "shape"}, {"kv_heads", "3", "shape"},
             {"conv_group", "33", "shape"}, {"top_k", "0", "shape"}, {"mask_token_id", "300", "shape"}, {"ff", "99999999", "shape"}, {"ff", "100000", "do not fit"}, {"rope_theta", "0.0", "shape"},
             {"causal", "1", "causal"}, {"target_layers", "[]", "shape"}, {"target_layers", "[2, 11]", "target layer"}, {"target_layers", "[-1]", "target layer"}, {"eps", "", "eps"}})
        no(good.meta({{key, value}}), section, {}, word);
    no("{\"other\": 1}", section, {}, "no meta.dflash2");
    no(good.meta(), {}, {}, "no dflash2 section");
    // a tensor's record
    const std::string q = "layers.0.self_attn.q_proj.weight", q8 = "layers.1.self_attn.q_proj.weight", norm = "norm.weight", book = "candidate_selector.successor_codebook";
    no(changed(q, [](Tensor& t) { t.type = "Q4_K"; }), section, {}, "type");
    no(changed(q, [](Tensor& t) { t.bytes -= 36; }), section, {}, "missing, or not");
    no(changed(q, [](Tensor& t) { t.type = "BF16"; }), section, {}, "missing, or not");
    no(changed(q, [](Tensor& t) { t.scale = 0; }), section, {}, "lacks its scale");
    no(changed(q8, [&](Tensor& t) { t.offset = good.section.size() - t.bytes + 2; }), section, {}, "inside its section");
    no(changed(q8, [](Tensor& t) { t.offset += 1; }), section, {}, "inside its section");
    no(changed(q8, [](Tensor& t) { t.offset = UINT64_MAX - 1; }), section, {}, "inside its section");
    no(changed(norm, [](Tensor& t) { t.type = "Q8_0"; t.bytes = N / 32 * 34; }), section, {}, "not BF16");
    no(changed(norm, [](Tensor& t) { t.type = "NVFP4_PLANES"; t.bytes = N / 64 * 36; t.scale = 1; }), section, {}, "a shape its type cannot hold");
    no(changed(book, [](Tensor& t) { t.type = "Q8_0"; t.bytes = VOCAB * RANK / 32 * 34; }), section, {}, "a shape its type cannot hold");
    no(changed(book, [](Tensor& t) { t.bytes -= 2 * RANK; }), section, {}, "missing, or not");
    Drafter lacking = good;
    lacking.tensors.erase("layers.1.mlp.down_proj.weight");
    no(lacking.meta(), section, {}, "layers.1.mlp.down_proj.weight is missing");
    core::FileRange cut = section;
    cut.bytes -= 700;
    no(good.meta(), cut, {}, "inside its section");
    // the draft vocabulary
    const auto list = [&](const char* name, const std::vector<int32_t>& ids) { return files.section(name, ids.data(), ids.size() * 4); };
    std::vector<int32_t> ids;
    for (int32_t i = 0; i < 40; ++i) ids.push_back(i * 7);
    q4::Dflash2Weights w;
    std::string err;
    check(open(w, good.meta(), section, list("listed", ids), err) && w.listed == ids, "a draft vocabulary: " + err);
    std::vector<int32_t> twice = ids, outside = ids;
    twice[5] = twice[4];
    outside.back() = VOCAB;
    no(good.meta(), section, list("twice", twice), "repeats");
    no(good.meta(), section, list("outside", outside), "outside the vocabulary");
    no(good.meta(), section, list("few", {1, 2, 3}), "fewer tokens");
    std::printf("%d drafters refused, each in words\n", asked);
}

}  // namespace

int main() {
    const Files files;
    const Drafter d;
    const core::FileRange section = files.section("section", d.section.data(), d.section.size());
    reads_every_matrix(d, section);
    refuses(d, section, files);
    std::printf(g_fail == 0 ? "dflash2_weights_test: ok\n" : "dflash2_weights_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
