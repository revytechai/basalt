// src/spec/drafter_loader.cpp - see drafter_loader.hpp.
#include "spec/drafter_loader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace fs = std::filesystem;
namespace basalt::spec {

const TensorRef* DSparkDrafter::find(const std::string& name) const {
    for (const auto& t : tensors)
        if (t.name == name) return &t;
    return nullptr;
}

namespace {

bool slurp(const fs::path& p, std::string& s) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream o;
    o << f.rdbuf();
    s = o.str();
    return true;
}

// a minimal reader over a JSON object whose values are strings, numbers, arrays of numbers/strings, or objects
struct Scan {
    const std::string& s;
    size_t i = 0;
    explicit Scan(const std::string& t) : s(t) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i; }
    bool str(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') return false;  // escapes are not needed in these files
            out += s[i++];
        }
        if (i >= s.size()) return false;
        ++i;
        return true;
    }
        // skips a balanced {..} or [..], strings included; false if it never closes
    bool container() {
        int depth = 0;
        bool in_str = false;
        do {
            char c = s[i];
            if (in_str && c == '\\') ++i;
            else if (in_str) in_str = c != '"';
            else if (c == '"') in_str = true;
            else if (c == '{' || c == '[') ++depth;
            else if (c == '}' || c == ']') --depth;
            ++i;
        } while (i < s.size() && depth > 0);
        return depth == 0;
    }
    bool value(std::string& raw) {
        ws();
        size_t b = i;
        if (i >= s.size()) return false;
        if (s[i] == '"') {
            std::string t;
            if (!str(t)) return false;
        } else if (s[i] == '{' || s[i] == '[') {
            if (!container()) return false;
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' &&
                   s[i] != '\t' && s[i] != '\r')
                ++i;
        }
        raw = s.substr(b, i - b);
        return true;
    }
};

bool object(const std::string& s, std::map<std::string, std::string>& out) {
    Scan sc(s);
    sc.ws();
    if (sc.i >= s.size() || s[sc.i] != '{') return false;
    ++sc.i;
    sc.ws();
    if (sc.i < s.size() && s[sc.i] == '}') return true;
    while (true) {
        std::string k, v;
        if (!sc.str(k)) return false;
        sc.ws();
        if (sc.i >= s.size() || s[sc.i] != ':') return false;
        ++sc.i;
        if (!sc.value(v)) return false;
        if (out.count(k)) return false;
        out[k] = v;
        sc.ws();
        if (sc.i < s.size() && s[sc.i] == ',') { ++sc.i; continue; }
        return sc.i < s.size() && s[sc.i] == '}';
    }
}

std::string unquote(const std::string& v) {
    if (v.size() >= 2 && v.front() == '"' && v.back() == '"') return v.substr(1, v.size() - 2);
    return v;
}

std::string shape_text(const std::vector<int64_t>& v) {
    std::string t = "[";
    for (size_t i = 0; i < v.size(); ++i) t += (i ? "," : "") + std::to_string(v[i]);
    return t + "]";
}

std::vector<int64_t> int_list(std::string t) {
    for (char& c : t)
        if (c == '[' || c == ']' || c == ',') c = ' ';
    std::istringstream is(t);
    std::vector<int64_t> v;
    int64_t d;
    while (is >> d) v.push_back(d);
    return v;
}

bool tensor_entry(const std::string& name, const std::string& raw, uint64_t limit, TensorRef& r, std::string& err) {
    std::map<std::string, std::string> t;
    if (!object(raw, t) || !t.count("dtype") || !t.count("shape") || !t.count("data_offsets")) {
        err = "drafter: bad tensor entry " + name;
        return false;
    }
    r.name = name;
    r.dtype = unquote(t["dtype"]);
    r.shape = int_list(t["shape"]);
    std::vector<int64_t> of = int_list(t["data_offsets"]);
    uint64_t elems = 1;
    for (int64_t d : r.shape) {
        if (d < 0 || (d != 0 && elems > (UINT64_MAX / 2) / (uint64_t) d)) { elems = UINT64_MAX; break; }
        elems *= (uint64_t) d;
    }
    uint64_t width = r.dtype == "BF16" || r.dtype == "F16" ? 2 : r.dtype == "F32" ? 4 : 0;
    if (of.size() != 2 || of[0] < 0 || of[1] < of[0] || (uint64_t) of[1] > limit) {
        err = "drafter: tensor " + name + " runs past the file";
        return false;
    }
    r.begin = (uint64_t) of[0];
    r.end = (uint64_t) of[1];
    if (width != 0 && (elems == UINT64_MAX || r.end - r.begin != elems * width)) {
        err = "drafter: tensor " + name + " byte range does not match its dtype and shape";
        return false;
    }
    return true;
}

bool read_safetensors(const fs::path& p, uint64_t& data_offset, std::vector<TensorRef>& out, std::string& err) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { err = "drafter: cannot open " + p.string(); return false; }
    std::error_code fec;
    uint64_t n = 0, size = (uint64_t) fs::file_size(p, fec);
    if (fec || !fs::is_regular_file(p, fec)) { err = "drafter: " + p.string() + " is not a readable file"; return false; }
    f.read((char*) &n, 8);
    if (!f || n == 0 || n > (64u << 20) || 8 + n > size) { err = "drafter: bad safetensors header length"; return false; }
    std::string h(n, '\0');
    f.read(h.data(), (std::streamsize) n);
    std::map<std::string, std::string> m;
    if (!object(h, m)) { err = "drafter: bad safetensors header"; return false; }
    data_offset = 8 + n;
    for (auto& [name, raw] : m) {
        if (name == "__metadata__") continue;
        TensorRef r;
        if (!tensor_entry(name, raw, size - data_offset, r, err)) return false;
        out.push_back(std::move(r));
    }
    return true;
}

bool need(const DSparkDrafter& d, const std::string& name, std::vector<int64_t> shape, std::string& err) {
    const TensorRef* t = d.find(name);
    if (!t) { err = "drafter: missing tensor " + name; return false; }
    if (t->dtype != "BF16") { err = "drafter: tensor " + name + " is " + t->dtype + ", expected BF16"; return false; }
    if (t->shape != shape) { err = "drafter: tensor " + name + " has shape " + shape_text(t->shape) + ", expected " + shape_text(shape);
        return false; }
    return true;
}


double num(const std::map<std::string, std::string>& m, const char* k, double dflt) {
    auto it = m.find(k);
    return it == m.end() ? dflt : std::strtod(it->second.c_str(), nullptr);
}

bool read_shape(const std::map<std::string, std::string>& m, DSparkShape& sh, std::string& err) {
    // a double outside int's range, or not a number, turned into an int is undefined: both sizes are checked first
    const double intermediate = num(m, "intermediate_size", 0), window = num(m, "sliding_window", 0);
    const auto in_int = [](double v) { return v >= -2147483648.0 && v <= 2147483647.0; };   // false for NaN too
    if (!in_int(intermediate) || !in_int(window)) { err = "drafter: intermediate_size or sliding_window is not a number that fits an int"; return false; }
    sh.intermediate = (int) intermediate;
    sh.sliding_window = window > 0 ? (int) window : 0;   // null (not a number: 0) and a negative value both mean full attention, as before
    sh.rope_theta = num(m, "rope_theta", 1e6);
    sh.rms_eps = num(m, "rms_norm_eps", 1e-6);
    // causality: is_causal, else dflash_config.causal, else sliding-attention layers (vLLM's rule)
    bool causal = m.count("layer_types") && m.at("layer_types").find("sliding_attention") != std::string::npos;
    if (m.count("dflash_config")) {
        std::map<std::string, std::string> df;
        if (object(m.at("dflash_config"), df) && df.count("causal")) causal = df["causal"] == "true";
    }
    if (m.count("is_causal")) causal = m.at("is_causal") == "true";
    sh.causal = causal;
    sh.sample_from_anchor = m.count("sample_from_anchor") && m.at("sample_from_anchor") == "true";
    if (sh.intermediate <= 0) { err = "drafter: intermediate_size missing"; return false; }
    return true;
}

bool check_heads(const DSparkDrafter& out, std::string& err) {
    const DSparkConfig& c = out.cfg;
    const int64_t H = c.hidden;
    bool ok = true;
    if (ok && c.markov_rank > 0)
        ok = need(out, "markov_head.markov_w1.weight", {c.vocab, c.markov_rank}, err) &&
             need(out, "markov_head.markov_w2.weight", {c.vocab, c.markov_rank}, err);
    if (ok && c.confidence_head) {
        ok = need(out, "confidence_head.proj.weight", {1, H + (c.confidence_with_markov ? c.markov_rank : 0)}, err) &&
             need(out, "confidence_head.proj.bias", {1}, err);
    }
    return ok;
}

bool check_tensors(const DSparkDrafter& out, std::string& err) {
    const DSparkConfig& c = out.cfg;
    const int64_t H = c.hidden, Q = (int64_t) c.heads * c.head_dim, KV = (int64_t) c.kv_heads * c.head_dim;
    const int64_t I = out.shape.intermediate, taps = (int64_t) c.decl.tap_layers.size();
    bool ok = need(out, "fc.weight", {H, taps * H}, err) && need(out, "hidden_norm.weight", {H}, err) &&
              need(out, "norm.weight", {H}, err);
    for (int l = 0; ok && l < c.layers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        ok = need(out, p + "input_layernorm.weight", {H}, err) && need(out, p + "post_attention_layernorm.weight", {H}, err) &&
             need(out, p + "self_attn.q_proj.weight", {Q, H}, err) && need(out, p + "self_attn.k_proj.weight", {KV, H}, err) &&
             need(out, p + "self_attn.v_proj.weight", {KV, H}, err) && need(out, p + "self_attn.o_proj.weight", {H, Q}, err) &&
             need(out, p + "self_attn.q_norm.weight", {c.head_dim}, err) &&
             need(out, p + "self_attn.k_norm.weight", {c.head_dim}, err) &&
             need(out, p + "mlp.gate_proj.weight", {I, H}, err) && need(out, p + "mlp.up_proj.weight", {I, H}, err) &&
             need(out, p + "mlp.down_proj.weight", {H, I}, err);
    }
    return ok && check_heads(out, err);
}


}  // namespace

bool read_drafter_tie(const std::string& path, basalt::moe::PackIdentity& out, std::string& err) {
    out = {};
    std::string s;
    std::error_code ec;
    if (!fs::exists(path, ec)) return true;  // no sidecar: untied
    if (!slurp(path, s)) { err = "drafter tie: cannot read " + path; return false; }
    std::map<std::string, std::string> m;
    if (!object(s, m) || !m.count("target_identity")) { err = "drafter tie: no target_identity in " + path; return false; }
    std::string hex = unquote(m["target_identity"]);
    if (hex.size() != 64) { err = "drafter tie: target_identity must be 64 hex digits"; return false; }
    for (size_t j = 0; j < 64; ++j) {
        char c = hex[j];
        int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (v < 0) { err = "drafter tie: target_identity must be 64 lowercase hex digits, the target pack's identity"; return false; }
        out[j / 2] = (uint8_t) ((out[j / 2] << 4) | v);
    }
    if (basalt::moe::is_unset(out)) { err = "drafter tie: target_identity is all zero"; return false; }
    return true;
}

bool load_dspark_drafter(const std::string& dir, DSparkDrafter& out, std::string& err) {
    out = DSparkDrafter{};
    fs::path d(dir);
    std::string cfg;
    if (!slurp(d / "config.json", cfg)) { err = "drafter: cannot read " + (d / "config.json").string(); return false; }
    if (!parse_dspark_config(cfg, out.cfg, err)) return false;
    std::map<std::string, std::string> m;
    if (!object(cfg, m)) { err = "drafter: bad config.json"; return false; }
    if (!read_shape(m, out.shape, err)) return false;
    if (!read_drafter_tie((d / "basalt-drafter.json").string(), out.cfg.decl.target, err)) return false;
    out.weights_path = (d / "model.safetensors").string();
    if (!read_safetensors(out.weights_path, out.data_offset, out.tensors, err)) return false;

    if (!check_tensors(out, err)) return false;
    out.cfg.decl.name = d.lexically_normal().filename().string();
    if (out.cfg.decl.name.empty() || out.cfg.decl.name == ".") out.cfg.decl.name = d.lexically_normal().parent_path().filename().string();  // the directory names the drafter, so a pick maps back to its path
    return true;
}

std::vector<DrafterDecl> find_drafters(const std::string& root, std::vector<std::string>& notes) {
    std::vector<DrafterDecl> out;
    std::error_code ec;
    std::vector<fs::path> dirs;
    fs::directory_iterator it(root, ec);
    if (ec) { notes.push_back(root + ": cannot list drafters: " + ec.message()); return out; }
    for (auto& e : it) {
        if (e.is_directory()) dirs.push_back(e.path());
    }
    std::sort(dirs.begin(), dirs.end());
    for (auto& p : dirs) {
        DSparkDrafter d;
        std::string err;
        if (load_dspark_drafter(p.string(), d, err)) {
            out.push_back(d.cfg.decl);
            if (basalt::moe::is_unset(d.cfg.decl.target))
                notes.push_back(p.string() + ": no basalt-drafter.json, so the drafter is untied and not auto-selected");
        }
        else notes.push_back(p.string() + ": " + err);
    }
    return out;
}

}  // namespace basalt::spec
