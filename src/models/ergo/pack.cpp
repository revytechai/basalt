// src/models/ergo/pack.cpp - Amazon Ergo (2823): see pack.hpp.
#include "models/ergo/pack.hpp"

#include <algorithm>
#include <set>
#include <sstream>

namespace basalt::models::ergo {
namespace {

using core::Json;

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBF16 = 30, kTypeMxfp4 = 39;   // ggml type ids
constexpr uint64_t kQ8Block = 32, kQ8BlockBytes = 34;                          // Q8_0: 32 int8 and an F16 scale

// The converter's names (checkpoint_ergo.py's LAYER, LAYER_DENSE, LAYER_MOE and GLOBAL tables).
const char* const kLayer[] = {"attn_qkv.weight",      "attn_output.weight",        "attn_q_norm.weight",
                              "attn_k_norm.weight",   "attn_norm.weight",          "attn_post_norm.weight",
                              "attn_residual_gate.weight", "ffn_norm.weight",      "ffn_post_norm.weight",
                              "ffn_residual_gate.weight"};
const char* const kDense[] = {"ffn_up.weight", "ffn_down.weight"};
const char* const kMoe[] = {"ffn_gate_inp.weight",   "exp_probs_b.bias",      "exp_out_norm.weight",
                            "ffn_up_shexp.weight",   "ffn_down_shexp.weight", "ffn_shexp_norm.weight"};
const char* const kGlobal[] = {"token_embd.weight", "output.weight", "output_norm.weight"};

/// gguf_kv as the MetaLookup hparams.hpp reads: a JSON integer is an integer key, a JSON float a float key.
class KvLookup {
public:
    explicit KvLookup(const Json& kv) : kv_(kv) {}
    const MetaValue* operator()(const std::string& key) {
        const Json* j = kv_.get(key);
        if (!j) return nullptr;
        MetaValue v;
        if (j->is_string()) {
            v.type = MetaType::STRING;
            v.s = j->s;
        } else if (j->is_number()) {
            const bool integral = j->type == Json::Type::Int;   // the JSON's own 64 vs 64.0
            v.type = integral ? MetaType::I64 : MetaType::F64;
            v.u = integral ? (uint64_t) j->i64() : 0;
            v.f = j->num();
        } else {
            return nullptr;
        }
        return &(held_[key] = v);
    }

private:
    const Json& kv_;
    std::map<std::string, MetaValue> held_;
};

/// The bytes a tensor of this type and shape takes; 0 for a type an ergo core tensor never has, or a size that
/// overflows 64 bits (a forged shape cannot wrap around to the bytes it claims).
uint64_t tensor_bytes(uint64_t type, const std::vector<uint64_t>& shape) {
    uint64_t n = 1;
    for (uint64_t d : shape)
        if (__builtin_mul_overflow(n, d, &n)) return 0;
    if (shape.empty() || n == 0) return 0;
    uint64_t out = 0;
    switch (type) {
    case kTypeF32: return __builtin_mul_overflow(n, (uint64_t) 4, &out) ? 0 : out;
    case kTypeBF16: return __builtin_mul_overflow(n, (uint64_t) 2, &out) ? 0 : out;
    case kTypeQ8_0: return shape[0] % kQ8Block || __builtin_mul_overflow(n / kQ8Block, kQ8BlockBytes, &out) ? 0 : out;
    default: return 0;
    }
}

/// A non-negative JSON integer, exactly (no trip through double).
bool as_u64(const Json& j, uint64_t& out) {
    if (j.type != Json::Type::Int || j.neg) return false;
    out = j.u64();
    return true;
}

bool read_u64s(const Json& obj, const char* key, std::vector<uint64_t>& out) {
    const Json* a = obj.get(key);
    if (!a || !a->is_array() || a->count != a->items.size()) return false;
    out.clear();
    for (const Json& d : a->items) {
        uint64_t v = 0;
        if (!as_u64(d, v) || v == 0) return false;
        out.push_back(v);
    }
    return true;
}

bool read_u64(const Json& obj, const char* key, uint64_t& out) {
    const Json* j = obj.get(key);
    return j && as_u64(*j, out);
}

/// Refuses two tensors that share bytes (each tensor is already inside the section).
bool check_overlap(const Pack& p, const std::string& path, std::string& err) {
    std::vector<const TensorRef*> by_off;
    for (const auto& kv : p.tensors) by_off.push_back(&kv.second);
    std::sort(by_off.begin(), by_off.end(), [](const TensorRef* a, const TensorRef* b) { return a->offset < b->offset; });
    for (size_t i = 1; i < by_off.size(); ++i)
        if (by_off[i - 1]->offset + by_off[i - 1]->bytes > by_off[i]->offset) {
            err = path + ": tensor " + by_off[i]->name + " overlaps " + by_off[i - 1]->name;
            return false;
        }
    return true;
}

/// A core tensor's expected form for hp, from its name (GGUF order, innermost first, as the converter writes it):
/// projections, the router, the embedding and the output are BF16 (Q8_0 with --core-q8); the rest is F32.
struct Form {
    bool proj = false;
    std::vector<uint64_t> shape;
};

Form expected_form(const HParams& h, const std::string& name) {
    const uint64_t hid = (uint64_t) h.hidden, hd = (uint64_t) h.head_dim, ne = (uint64_t) h.n_expert;
    const std::string suffix = name.rfind("blk.", 0) == 0 ? name.substr(name.find('.', 4) + 1) : name;
    const std::map<std::string, Form> forms = {
        {"attn_qkv.weight", {true, {hid, ((uint64_t) h.n_heads + 2 * (uint64_t) h.n_kv) * hd}}},
        {"attn_output.weight", {true, {(uint64_t) h.n_heads * hd, hid}}},
        {"ffn_up.weight", {true, {hid, (uint64_t) h.dense_ff}}},
        {"ffn_down.weight", {true, {(uint64_t) h.dense_ff, hid}}},
        {"ffn_gate_inp.weight", {true, {hid, ne}}},
        {"ffn_up_shexp.weight", {true, {hid, (uint64_t) h.shared_ff}}},
        {"ffn_down_shexp.weight", {true, {(uint64_t) h.shared_ff, hid}}},
        {"token_embd.weight", {true, {hid, (uint64_t) h.vocab}}},
        {"output.weight", {true, {hid, (uint64_t) h.vocab}}},
        {"attn_q_norm.weight", {false, {hd}}},
        {"attn_k_norm.weight", {false, {hd}}},
        {"exp_probs_b.bias", {false, {ne}}},
        {"exp_out_norm.weight", {false, {hid, ne}}},
    };
    static const char* const hidden_wide[] = {"attn_norm.weight", "attn_post_norm.weight", "attn_residual_gate.weight",
                                              "ffn_norm.weight", "ffn_post_norm.weight", "ffn_residual_gate.weight",
                                              "ffn_shexp_norm.weight", "output_norm.weight"};
    if (const auto it = forms.find(suffix); it != forms.end()) return it->second;
    for (const char* n : hidden_wide)
        if (suffix == n) return {false, {hid}};
    return {};   // no form: the caller refuses the tensor rather than guess one
}

std::string dims_text(const std::vector<uint64_t>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); ++i) s += (i ? "," : "") + std::to_string(d[i]);
    return s + "]";
}

bool load_tensors(const Json& tj, const core::ModelFile::Section& gguf, Pack& p, const std::string& path,
                  std::string& err) {
    const std::vector<std::string> want = expected_tensors(p.hp);
    const std::set<std::string> wanted(want.begin(), want.end());
    p.tensors.clear();
    for (const auto& [name, val] : tj.members) {
        if (!wanted.count(name)) {
            err = path + ": tensor " + name + " is not one an ergo pack holds";
            return false;
        }
        TensorRef t;
        t.name = name;
        uint64_t rel = 0, type = 0;
        if (!val.is_object() || !read_u64(val, "type_id", type) || !read_u64s(val, "shape", t.shape) ||
            !read_u64(val, "offset", rel) || !read_u64(val, "bytes", t.bytes)) {
            err = path + ": tensor " + name + " has a malformed entry";
            return false;
        }
        const uint64_t need = tensor_bytes(type, t.shape);   // checked before the type id is narrowed
        if (need == 0 || need != t.bytes) {
            err = path + ": tensor " + name + " has " + std::to_string(t.bytes) + " bytes, its type and shape need " +
                  std::to_string(need);
            return false;
        }
        const Form f = expected_form(p.hp, name);
        if (f.shape.empty()) {
            err = path + ": tensor " + name + " has no expected form in the loader's table";
            return false;
        }
        if (t.shape != f.shape) {
            err = path + ": tensor " + name + " has shape " + dims_text(t.shape) + ", the hyperparameters give " +
                  dims_text(f.shape);
            return false;
        }
        if (f.proj ? (type != kTypeBF16 && type != kTypeQ8_0) : type != kTypeF32) {
            err = path + ": tensor " + name + " has type " + std::to_string(type) + ", expected " +
                  (f.proj ? "BF16 or Q8_0" : "F32");
            return false;
        }
        if (rel > gguf.bytes || t.bytes > gguf.bytes - rel) {
            err = path + ": tensor " + name + " runs past the gguf section";
            return false;
        }
        t.type = (int) type;
        t.offset = gguf.offset + rel;
        p.tensors.emplace(name, std::move(t));
    }
    for (const std::string& n : want)
        if (!p.tensors.count(n)) {
            err = path + ": missing tensor " + n;
            return false;
        }
    return check_overlap(p, path, err);
}

bool load_expert_line(const std::string& line, Pack& p, const std::string& path, std::string& err) {
    const HParams& h = p.hp;
    int64_t l = -1;
    int gu = 0, dn = 0;
    uint64_t off = 0, blob = 0;
    std::istringstream ls(line);
    std::string extra;
    if (!(ls >> l >> gu >> dn >> off >> blob) || (ls >> extra)) {
        err = path + ": malformed experts.layout line: " + line;
        return false;
    }
    const std::string at = " at layer " + std::to_string(l);
    if (l < 0 || l >= h.n_layers || h.is_dense(l)) {
        err = path + ": experts.layout names a layer with no routed experts" + at;
        return false;
    }
    if (p.experts[(size_t) l].present) {
        err = path + ": experts.layout lists a layer twice" + at;
        return false;
    }
    if (gu != kTypeMxfp4 || dn != kTypeMxfp4) {
        err = path + ": experts are not MXFP4 (type 39)" + at;
        return false;
    }
    if (blob != h.expert_blob_bytes()) {
        err = path + ": expert blob of " + std::to_string(blob) + " bytes, the hyperparameters give " +
              std::to_string(h.expert_blob_bytes()) + at;
        return false;
    }
    if (off % kExpertAlign) {
        err = path + ": expert offset is not " + std::to_string(kExpertAlign) + "-aligned" + at;
        return false;
    }
    uint64_t span = 0;
    if (__builtin_mul_overflow(blob, (uint64_t) h.n_expert, &span)) {
        err = path + ": the experts span overflows 64 bits" + at;
        return false;
    }
    if (off > p.experts_range.bytes || span > p.experts_range.bytes - off) {
        err = path + ": experts run past the experts section" + at;
        return false;
    }
    p.experts[(size_t) l] = {true, off, blob};
    return true;
}

bool load_experts(Pack& p, const std::string& path, std::string& err) {
    p.experts.assign((size_t) p.hp.n_layers, ExpertLayer{});
    std::vector<uint8_t> raw;
    if (!p.file.read("experts.layout", raw, err)) return false;
    std::istringstream iss(std::string(raw.begin(), raw.end()));
    std::string line;
    while (std::getline(iss, line))
        if (!line.empty() && line[0] != '#' && !load_expert_line(line, p, path, err)) return false;
    for (int64_t l = p.hp.n_dense; l < p.hp.n_layers; ++l)
        if (!p.experts[(size_t) l].present) {
            err = path + ": experts.layout misses MoE layer " + std::to_string(l);
            return false;
        }
    return true;
}

}  // namespace

std::vector<std::string> expected_tensors(const HParams& hp) {
    std::vector<std::string> out(std::begin(kGlobal), std::end(kGlobal));
    for (int64_t l = 0; l < hp.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* n : kLayer) out.push_back(b + n);
        if (hp.is_dense(l))
            for (const char* n : kDense) out.push_back(b + n);
        else
            for (const char* n : kMoe) out.push_back(b + n);
    }
    return out;
}

// Reads the pack's expert cache block size into out (0 when the pack states none).  The block size key is
// model-neutral (moe.cache_block_bytes); the ergo-era name is still read for packs written before the rename.
static bool read_cache_block_bytes(const Json& kv, const std::string& path, uint64_t& out, std::string& err) {
    out = 0;
    // Both present must agree: a pack states one block size.
    const Json* cb = kv.get(kCacheBlockBytesKey);
    const Json* legacy = kv.get(kLegacyCacheBlockBytesKey);
    uint64_t cb_bytes = 0, legacy_bytes = 0;
    if (cb && legacy) {
        if (!as_u64(*cb, cb_bytes) || !as_u64(*legacy, legacy_bytes)) {
            err = path + ": " + kCacheBlockBytesKey + " and " + kLegacyCacheBlockBytesKey +
                  " must both be positive integers (re-pack the experts with this build's converter)";
            return false;
        }
        if (cb_bytes != legacy_bytes) {
            err = path + ": " + kCacheBlockBytesKey + " (" + std::to_string(cb_bytes) + ") and " +
                  kLegacyCacheBlockBytesKey + " (" + std::to_string(legacy_bytes) + ") disagree (this build uses " + std::to_string(kCacheBlockBytes) + "; re-pack the experts with this build's converter)";
            return false;
        }
    }
    const Json* key = cb ? cb : legacy;
    if (key) {
        const char* name = cb ? kCacheBlockBytesKey : kLegacyCacheBlockBytesKey;
        uint64_t v = 0;
        if (!as_u64(*key, v) || v != kCacheBlockBytes) {
            err = path + ": " + std::string(name) + " is not " + std::to_string(kCacheBlockBytes) +
                  ", this build's fixed cache block size (re-pack the experts for it)";
            return false;
        }
        out = v;
    }
    return true;
}

// Reads the pack's warm-tier format: absent gives no value; present must be a string naming a format (none included).
static bool read_warm_format(const Json& kv, const std::string& path, std::optional<moe::WarmFormat>& out, std::string& err) {
    out.reset();
    const Json* v = kv.get(moe::kWarmFormatKey);
    if (!v) return true;
    if (!v->is_string()) {
        err = path + ": " + moe::kWarmFormatKey + " must be a string naming a warm format (" + moe::warm_format_choices() +
              "); remove the key for no warm tier";
        return false;
    }
    moe::WarmFormat f{};
    if (v->s.find('\0') != std::string::npos || !moe::parse_warm_format(v->s.c_str(), f)) {   // no NUL-cut names
        err = path + ": " + moe::kWarmFormatKey + ": " + moe::warm_format_refusal(v->s) + "; remove the key for no warm tier";
        return false;
    }
    out = f;
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    p.cache_block_bytes = 0;   // first: a Pack opened again and refused anywhere keeps no previous block size
    p.warm_format.reset();   // nor a previous warm format
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "ergo") {
        err = path + ": not an ergo pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    KvLookup lookup(*kv);
    if (std::string e = parse([&](const std::string& k) { return lookup(k); }, p.hp); !e.empty()) {
        err = path + ": " + e;
        return false;
    }
    uint64_t cache_block_bytes = 0;   // recorded only once the whole pack has opened
    if (!read_cache_block_bytes(*kv, path, cache_block_bytes, err)) return false;
    std::optional<moe::WarmFormat> warm_format;
    if (!read_warm_format(*kv, path, warm_format, err)) return false;
    const core::ModelFile::Section* gguf = p.file.find("gguf");
    if (!gguf || !p.file.find("experts")) {
        err = path + ": pack misses gguf / experts";
        return false;
    }
    p.experts_range = p.file.range("experts");
    // the expert layout needs only the hyperparameters, so it goes first: its checks (the span) then hold for any
    // geometry the hyperparameters allow, before the tensors are held to that geometry
    if (!load_experts(p, path, err) || !load_tensors(*tj, *gguf, p, path, err)) return false;
    p.cache_block_bytes = cache_block_bytes;
    p.warm_format = warm_format;
    return true;
}

}  // namespace basalt::models::ergo
