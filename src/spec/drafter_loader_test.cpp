// drafter_loader_test.cpp - the DSpark drafter loader and its tie to the target pack.
#include "spec/drafter_loader.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;
static int fails = 0;
static void expect(bool ok, const std::string& what) {
    if (!ok) { ++fails; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
}

static std::string g_real;  // a real drafter directory, optional

static void put(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    f << s;
}

// a safetensors file whose header lists the tensors; data is zeros
static void write_st(const fs::path& p, const std::vector<std::pair<std::string, std::vector<int64_t>>>& ts,
                    const std::string& dtype = "BF16") {
    std::string h = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        uint64_t n = 2;
        std::string sh = "[";
        for (size_t j = 0; j < ts[i].second.size(); ++j) {
            n *= (uint64_t) ts[i].second[j];
            sh += (j ? "," : "") + std::to_string(ts[i].second[j]);
        }
        sh += "]";
        h += (i ? "," : "") + std::string("\"") + ts[i].first + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + sh +
             ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + n) + "]}";
        off += n;
    }
    h += "}";
    std::ofstream f(p, std::ios::binary);
    uint64_t n = h.size();
    f.write((const char*) &n, 8);
    f << h << std::string(off, '\0');
}

static const char* kCfg = R"({"architectures":["DSparkDraftModel"],"block_size":4,"head_dim":8,"hidden_size":16,
"intermediate_size":32,"layer_types":["sliding_attention","sliding_attention"],"markov_rank":4,"num_attention_heads":2,
"num_hidden_layers":2,"num_key_value_heads":1,"rms_norm_eps":1e-6,"rope_theta":10000,"sliding_window":64,
"vocab_size":32,"enable_confidence_head":true,"confidence_head_with_markov":true,"markov_head_type":"vanilla",
"dflash_config":{"mask_token_id":3,"target_layer_ids":[1,2]}})";

static std::vector<std::pair<std::string, std::vector<int64_t>>> tensors(bool drop_fc = false) {
    std::vector<std::pair<std::string, std::vector<int64_t>>> t;
    if (!drop_fc) t.push_back({"fc.weight", {16, 32}});
    t.push_back({"hidden_norm.weight", {16}});
    t.push_back({"norm.weight", {16}});
    for (int l = 0; l < 2; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        t.push_back({p + "input_layernorm.weight", {16}});
        t.push_back({p + "post_attention_layernorm.weight", {16}});
        t.push_back({p + "self_attn.q_proj.weight", {16, 16}});
        t.push_back({p + "self_attn.k_proj.weight", {8, 16}});
        t.push_back({p + "self_attn.v_proj.weight", {8, 16}});
        t.push_back({p + "self_attn.o_proj.weight", {16, 16}});
        t.push_back({p + "self_attn.q_norm.weight", {8}});
        t.push_back({p + "self_attn.k_norm.weight", {8}});
        t.push_back({p + "mlp.gate_proj.weight", {32, 16}});
        t.push_back({p + "mlp.up_proj.weight", {32, 16}});
        t.push_back({p + "mlp.down_proj.weight", {16, 32}});
    }
    t.push_back({"markov_head.markov_w1.weight", {32, 4}});
    t.push_back({"markov_head.markov_w2.weight", {32, 4}});
    t.push_back({"confidence_head.proj.weight", {1, 20}});
    t.push_back({"confidence_head.proj.bias", {1}});
    return t;
}

static const char* kHex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

// sliding_window: null and a negative value mean full attention (0, as before); a value that does not fit an int, or is not a number, is refused
static void sliding_window_cases(const fs::path& root) {
    struct Window { const char* name; const char* text; bool loads; };
    for (const Window& w : {Window{"win_null", "null", true}, Window{"win_neg", "-1", true}, Window{"win_zero", "0", true}, Window{"win_big", "1e300", false},
                            Window{"win_over", "3000000000", false}, Window{"win_nan", "nan", false}, Window{"win_str", "\"abc\"", true}}) {
        const fs::path wd = root.parent_path() / "drafter-loader-window-work" / w.name;   // apart from root: the listing test counts the drafters under it
        fs::create_directories(wd);
        std::string cfg = kCfg;
        const size_t at = cfg.find("\"sliding_window\":64");
        expect(at != std::string::npos, "the config has a sliding_window to change");
        if (at != std::string::npos) cfg.replace(at, std::strlen("\"sliding_window\":64"), std::string("\"sliding_window\":") + w.text);
        put(wd / "config.json", cfg);
        write_st(wd / "model.safetensors", tensors());
        basalt::spec::DSparkDrafter dw;
        std::string werr;
        const bool ok = basalt::spec::load_dspark_drafter(wd.string(), dw, werr);
        expect(ok == w.loads, std::string("sliding_window ") + w.text + (w.loads ? " loads: " : " is refused: ") + werr);
        if (ok && w.loads) expect(dw.shape.sliding_window == 0, std::string("sliding_window ") + w.text + " is full attention (0)");
    }
}

int main(int argc, char** argv) {
    fs::path root = fs::path(argc > 1 ? argv[1] : ".") / "drafter-loader-test-work";
    fs::remove_all(root);
    fs::create_directories(root / "tied");
    fs::create_directories(root / "untied");
    fs::create_directories(root / "broken");
    for (const char* d : {"tied", "untied"}) {
        put(root / d / "config.json", kCfg);
        write_st(root / d / "model.safetensors", tensors());
    }
    put(root / "tied" / "basalt-drafter.json", std::string("{\"target_identity\": \"") + kHex + "\"}");
    put(root / "broken" / "config.json", kCfg);
    write_st(root / "broken" / "model.safetensors", tensors(true));

    basalt::spec::DSparkDrafter d;
    std::string err;
    expect(basalt::spec::load_dspark_drafter((root / "tied").string(), d, err), "loads a tied drafter: " + err);
    expect(d.cfg.decl.method == "dspark" && d.cfg.decl.block_size == 4, "declaration read");
    expect(d.cfg.decl.tap_layers == std::vector<int>({1, 2}), "tap layers read");
    expect(basalt::moe::identity_hex(d.cfg.decl.target) == kHex, "tie read from the sidecar");
    expect(d.shape.intermediate == 32 && d.shape.sliding_window == 64 && d.shape.causal, "shape read; sliding layers are causal");
    expect(d.find("fc.weight") && d.find("fc.weight")->shape == std::vector<int64_t>({16, 32}), "tensor table read");

    sliding_window_cases(root);
    basalt::moe::PackIdentity pack = d.cfg.decl.target, other = d.cfg.decl.target;
    other[0] ^= 1;
    expect(basalt::spec::drafter_tied_to(d.cfg.decl.target, pack), "tied to its own pack");
    expect(!basalt::spec::drafter_tied_to(d.cfg.decl.target, other), "not tied to another pack");

    basalt::spec::DSparkDrafter u;
    expect(basalt::spec::load_dspark_drafter((root / "untied").string(), u, err), "loads an untied drafter: " + err);
    expect(basalt::moe::is_unset(u.cfg.decl.target), "no sidecar: untied");
    expect(!basalt::spec::drafter_tied_to(u.cfg.decl.target, pack), "untied is never compatible");

    basalt::spec::DSparkDrafter b;
    expect(!basalt::spec::load_dspark_drafter((root / "broken").string(), b, err) && err.find("fc.weight") != std::string::npos,
           "a missing tensor is refused by name: " + err);
    std::vector<std::string> notes;
    auto decls = basalt::spec::find_drafters(root.string(), notes);
    expect(decls.size() == 2, "finds the two readable drafters, got " + std::to_string(decls.size()));
    basalt::spec::SpecChoice c = basalt::spec::select_drafter(basalt::spec::parse_spec_request("auto"), pack, decls);
    expect(c.enabled && c.drafter == "tied", "auto picks the drafter tied to the loaded pack: " + c.log);
    c = basalt::spec::select_drafter(basalt::spec::parse_spec_request("auto"), other, decls);
    expect(!c.enabled && c.method == "none", "auto with a pack no drafter is tied to runs plain (spec: none): " + c.log);
    c = basalt::spec::select_drafter(basalt::spec::parse_spec_request("off"), pack, decls);
    expect(!c.enabled, "off runs plain even with a compatible drafter");

    put(root / "tied" / "basalt-drafter.json", "{\"target_identity\": \"xyz\"}");
    expect(!basalt::spec::load_dspark_drafter((root / "tied").string(), d, err), "a malformed tie is refused");

    if (argc > 2) {
        basalt::spec::DSparkDrafter r;
        expect(basalt::spec::load_dspark_drafter(argv[2], r, err), "loads the real drafter: " + err);
        expect(r.cfg.hidden == 8192 && r.cfg.layers == 5 && r.cfg.decl.block_size == 8, "real drafter config");
        expect(r.tensors.size() == 62, "real drafter has 62 tensors, got " + std::to_string(r.tensors.size()));
    }

    // tensor byte range must match dtype and shape
    fs::create_directories(root / "short");
    put(root / "short" / "config.json", kCfg);
    write_st(root / "short" / "model.safetensors", tensors());
    {
        std::ifstream in(root / "short" / "model.safetensors", std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        size_t k = all.find("\"fc.weight\"");
        std::string key = "\"data_offsets\":[0,1024]";
        size_t o = all.find(key, k);
        if (o != std::string::npos) all.replace(o, key.size(), "\"data_offsets\":[0,4]   ");
        std::ofstream out(root / "short" / "model.safetensors", std::ios::binary);
        out << all;
    }
    basalt::spec::DSparkDrafter sh_;
    expect(!basalt::spec::load_dspark_drafter((root / "short").string(), sh_, err) && err.find("byte range") != std::string::npos,
           "a tensor whose bytes do not match its shape is refused: " + err);
    // CRLF config
    {
        std::string out2;
        for (char ch : std::string(kCfg)) { if (ch == '\n') out2 += '\r'; out2 += ch; }
        fs::create_directories(root / "crlf");
        put(root / "crlf" / "config.json", out2);
        write_st(root / "crlf" / "model.safetensors", tensors());
        basalt::spec::DSparkDrafter cd;
        expect(basalt::spec::load_dspark_drafter((root / "crlf").string(), cd, err) && cd.shape.causal, "CRLF config reads causal: " + err);
    }
    {
        std::vector<std::string> n2;
        basalt::spec::find_drafters((root / "does-not-exist").string(), n2);
        expect(!n2.empty(), "an unlistable drafter root is noted");
    }
    fs::remove_all(root);
    if (fails) return 1;
    std::printf("drafter_loader_test: all ok\n");
    return 0;
}
