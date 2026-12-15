// src/models/ergo/pack_test.cpp - Amazon Ergo (2823): open_pack on a tiny synthetic ergo pack: the tensor table, the
// expert layout and offsets, the expert blob read back through the pack against ref::expert_forward, and every refusal.
#include "basalt/core/model_format.hpp"
#include "basalt/platform/file.hpp"
#include "models/ergo/pack.hpp"
#include "models/ergo/warm_pack.hpp"
#include "moe/pack_identity.hpp"
#include "models/ergo/ref_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace moe = basalt::moe;
namespace ergo = basalt::models::ergo;

namespace {

int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void expect_refused(bool ok, const std::string& err, const std::string& needle, const std::string& what) {
    expect(!ok && err.find(needle) != std::string::npos, what + " (err '" + err + "', wanted '" + needle + "')");
}

// The tiny geometry: 2 layers (1 dense, 1 MoE), 4 experts, hidden 64 and expert ff 96, the shape of the golden
// expert blob in testdata/ref_ops_blob.bin, so expert 0 of layer 1 can carry it.
constexpr int kHidden = 64, kFf = 96, kExperts = 4, kLayers = 2;
constexpr uint64_t kBlob = 8192;               // 6528 bytes of [up | down] rounded up to 4096
constexpr int kBlobBytes = 6528;               // testdata/ref_ops_blob.bin
constexpr float kNormEps = 1e-6f;

struct Spec {
    std::map<std::string, std::string> kv;      // gguf_kv entries as JSON literals
    std::vector<std::string> tensors;           // the tensor names written
    std::map<std::string, std::string> entry;   // per tensor, a replacement JSON entry
    std::string layout;                         // experts.layout text
    uint64_t gguf_bytes = 0, experts_bytes = 0;
};

/// A core tensor's type and shape in the tiny geometry, written out here rather than taken from the loader: hidden
/// 64, 4 heads and 2 KV heads of 16 (qkv width 128), dense ff 64, 4 experts, shared ff 64, vocab 32.  The
/// projections, router, embedding and output are BF16 (type 30), the norms, gates and bias F32 (type 0).
struct Shape {
    int type;
    std::vector<uint64_t> dims;
};

Shape tiny_shape(const std::string& name) {
    const std::map<std::string, Shape> by_suffix = {
        {"attn_qkv.weight", {30, {64, 128}}},   {"attn_output.weight", {30, {64, 64}}},
        {"ffn_up.weight", {30, {64, 64}}},      {"ffn_down.weight", {30, {64, 64}}},
        {"ffn_gate_inp.weight", {30, {64, 4}}}, {"ffn_up_shexp.weight", {30, {64, 64}}},
        {"ffn_down_shexp.weight", {30, {64, 64}}}, {"token_embd.weight", {30, {64, 32}}},
        {"output.weight", {30, {64, 32}}},      {"attn_q_norm.weight", {0, {16}}},
        {"attn_k_norm.weight", {0, {16}}},      {"exp_probs_b.bias", {0, {4}}},
        {"exp_out_norm.weight", {0, {64, 4}}},
    };
    const std::string suffix = name.rfind("blk.", 0) == 0 ? name.substr(name.find('.', 4) + 1) : name;
    const auto it = by_suffix.find(suffix);
    return it != by_suffix.end() ? it->second : Shape{0, {64}};   // the hidden-width norms and residual gates
}

uint64_t shape_bytes(const Shape& sh) {
    uint64_t n = sh.type == 30 ? 2 : 4;
    for (uint64_t d : sh.dims) n *= d;
    return n;
}

Spec base_spec() {
    Spec s;
    s.kv = {{"general.architecture", "\"ergo\""}, {"ergo.block_count", "2"}, {"ergo.context_length", "4096"},
            {"ergo.embedding_length", "64"}, {"ergo.vocab_size", "32"},
            {"ergo.attention.layer_norm_rms_epsilon", "1e-06"}, {"ergo.attention.head_count", "4"},
            {"ergo.attention.head_count_kv", "2"}, {"ergo.attention.key_length", "16"},
            {"ergo.attention.value_length", "16"}, {"ergo.attention.sliding_window", "8"},
            {"ergo.attention.global_every_n_layers", "2"}, {"ergo.rope.dimension_count", "16"},
            {"ergo.rope.freq_base", "10000.0"}, {"ergo.first_dense_blocks", "1"}, {"ergo.feed_forward_length", "64"},
            {"ergo.expert_count", "4"}, {"ergo.expert_used_count", "2"}, {"ergo.expert_shared_count", "1"},
            {"ergo.expert_feed_forward_length", "96"}, {"ergo.expert_shared_feed_forward_length", "64"},
            {"ergo.expert_routed_scaling_factor", "1.4142135623730951"}};
    ergo::HParams hp;
    hp.n_layers = kLayers;
    hp.n_dense = 1;
    s.tensors = ergo::expected_tensors(hp);
    s.layout = "# experts v6: layer gu_type d_type offset blob_bytes\n1 39 39 0 8192\n";
    for (const std::string& t : s.tensors) s.gguf_bytes += shape_bytes(tiny_shape(t));
    s.experts_bytes = kBlob * kExperts;
    return s;
}

std::string meta_json(const Spec& s) {
    std::string m = "{\"arch\":\"ergo\",\"gguf_kv\":{";
    const char* sep = "";
    for (const auto& [k, v] : s.kv) {
        m += sep + std::string("\"") + k + "\":" + v;
        sep = ",";
    }
    m += "},\"tensors\":{";
    sep = "";
    uint64_t off = 0;
    for (const std::string& t : s.tensors) {
        const auto it = s.entry.find(t);
        const Shape sh = tiny_shape(t);
        std::string dims;
        for (uint64_t d : sh.dims) dims += (dims.empty() ? "" : ",") + std::to_string(d);
        const std::string e = it != s.entry.end() ? it->second
                              : "{\"type_id\":" + std::to_string(sh.type) + ",\"shape\":[" + dims + "],\"offset\":" +
                                    std::to_string(off) + ",\"bytes\":" + std::to_string(shape_bytes(sh)) + "}";
        m += sep + std::string("\"") + t + "\":" + e;
        sep = ",";
        off += shape_bytes(sh);
    }
    return m + "}}";
}

/// Whether write_pack records each section's SHA-256 in the table, as the converter does (off: an old pack).
bool g_record_digests = true;

/// The .basalt container (core/model_format.hpp): a header naming each section, each section on its own alignment.
bool write_pack(const std::string& path, const Spec& s, const std::vector<uint8_t>& experts) {
    using namespace basalt::core;
    const std::string meta = meta_json(s);
    const std::vector<std::pair<std::string, std::vector<uint8_t>>> body = {
        {"meta", {meta.begin(), meta.end()}},
        {"gguf", std::vector<uint8_t>((size_t) s.gguf_bytes, 0)},
        {"experts", experts},
        {"experts.layout", {s.layout.begin(), s.layout.end()}},
    };
    std::vector<uint8_t> file((size_t) kHeaderBytes, 0);
    FileHeader fh{};
    std::memcpy(fh.magic, kModelMagic, sizeof(kModelMagic));
    fh.version = kModelVersion;
    fh.n_sections = (uint32_t) body.size();
    for (size_t i = 0; i < body.size(); ++i) {
        const uint64_t at = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        file.resize((size_t) at, 0);
        SectionEntry se{};
        std::strncpy(se.name, body[i].first.c_str(), sizeof(se.name) - 1);
        se.offset = at;
        se.bytes = body[i].second.size();
        if (g_record_digests) {   // the converter records every section's SHA-256; a pack written before that has none
            const basalt::moe::PackIdentity d = basalt::moe::sha256(body[i].second.data(), body[i].second.size());
            std::memcpy(se.sha256, d.data(), sizeof se.sha256);
        }
        std::memcpy(file.data() + sizeof(FileHeader) + i * sizeof(SectionEntry), &se, sizeof(se));
        file.insert(file.end(), body[i].second.begin(), body[i].second.end());
    }
    file.resize((size_t) ((file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign), 0);
    fh.file_bytes = file.size();
    std::memcpy(file.data(), &fh, sizeof(fh));
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(file.data()), (std::streamsize) file.size());
    return (bool) out;
}

std::vector<uint8_t> golden_blob() {
    std::ifstream f(ERGO_TESTDATA_DIR "/ref_ops_blob.bin", std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() != (size_t) kBlobBytes) b.clear();
    return b;
}

std::string pack_path() { return (std::filesystem::path(basalt::platform::temp_dir()) / "ergo_pack_test.basalt").string(); }

/// Writes s and opens it.
bool open_spec(const Spec& s, ergo::Pack& p, std::string& err, const std::vector<uint8_t>* experts = nullptr) {
    const std::vector<uint8_t> zero((size_t) s.experts_bytes, 0);
    if (!write_pack(pack_path(), s, experts ? *experts : zero)) {
        err = "could not write the synthetic pack";
        return false;
    }
    return ergo::open_pack(pack_path(), p, err);
}

void test_valid_pack() {
    const std::vector<uint8_t> blob = golden_blob();
    expect(!blob.empty(), "testdata/ref_ops_blob.bin reads back at 6528 bytes");
    if (blob.empty()) return;
    const Spec s = base_spec();
    std::vector<uint8_t> experts((size_t) s.experts_bytes, 0);
    std::copy(blob.begin(), blob.end(), experts.begin());   // layer 1, expert 0
    ergo::Pack p;
    std::string err;
    const bool opened = open_spec(s, p, err, &experts);
    expect(opened, "the valid pack opens: " + err);
    if (!opened) return;
    expect(p.hp.n_layers == kLayers && p.hp.hidden == kHidden && p.hp.expert_ff == kFf && p.hp.n_expert == kExperts,
           "hyperparameters from gguf_kv");
    expect(p.tensors.size() == s.tensors.size() && p.find("blk.1.ffn_gate_inp.weight") != nullptr,
           "every tensor is found");
    expect(!p.experts[0].present && p.experts[1].present && p.experts[1].blob_bytes == kBlob, "the expert layout");
    expect(p.expert_offset(1, 3) == p.experts_range.offset + 3 * kBlob, "expert 3's offset");
    // expert 0 read back through the pack's offsets equals the golden blob, so ref::expert_forward on it does too
    std::vector<uint8_t> got((size_t) kBlobBytes);
    std::ifstream f(pack_path(), std::ios::binary);
    f.seekg((std::streamoff) p.expert_offset(1, 0));
    f.read(reinterpret_cast<char*>(got.data()), (std::streamsize) got.size());
    expect(got == blob, "expert 0 reads back byte for byte");
    std::vector<float> x((size_t) kHidden), norm((size_t) kHidden, 1.0f), a((size_t) kHidden), b((size_t) kHidden);
    for (int i = 0; i < kHidden; ++i) x[(size_t) i] = 0.03125f * (float) (i - kHidden / 2);
    ergo::ref::expert_forward(got.data(), kHidden, kFf, x.data(), norm.data(), kNormEps, a.data());
    ergo::ref::expert_forward(blob.data(), kHidden, kFf, x.data(), norm.data(), kNormEps, b.data());
    expect(a == b, "ref::expert_forward on the loaded expert");
}

/// One refused variant of the valid pack.
void refused(const std::function<void(Spec&)>& edit, const std::string& needle, const std::string& what) {
    Spec s = base_spec();
    edit(s);
    ergo::Pack p;
    std::string err;
    expect_refused(open_spec(s, p, err), err, needle, what);
}

void test_refusals() {
    refused([](Spec& s) { s.kv["general.architecture"] = "\"qwen4\""; }, "'ergo'", "another architecture");
    refused([](Spec& s) { s.kv.erase("ergo.expert_count"); }, "ergo.expert_count", "a missing hyperparameter");
    refused([](Spec& s) { s.tensors.erase(s.tensors.begin() + 5); }, "missing tensor", "a missing tensor");
    // shapes and types against the hyperparameters: each entry is byte-consistent and placed in fresh space past the
    // other tensors, so only the shape or type check can refuse it
    const struct { const char* name; const char* type_shape_bytes; const char* needle; const char* what; } reshaped[] = {
        {"output.weight", R"("type_id":30,"shape":[64,16],"bytes":2048)", "has shape", "an output narrower than the vocabulary"},
        {"output.weight", R"("type_id":30,"shape":[32,64],"bytes":4096)", "has shape", "an output with its dims swapped"},
        {"output.weight", R"("type_id":0,"shape":[64,32],"bytes":8192)", "has type", "an F32 projection"},
        {"blk.1.attn_qkv.weight", R"("type_id":30,"shape":[64,64],"bytes":8192)", "has shape", "a qkv without the KV heads"},
        {"blk.0.attn_norm.weight", R"("type_id":30,"shape":[64],"bytes":128)", "has type", "a BF16 norm"},
    };
    constexpr uint64_t kFresh = 16384;   // room past the tensors for one reshaped entry
    for (const auto& r : reshaped)
        refused([&r](Spec& s) {
            s.entry[r.name] = std::string("{") + r.type_shape_bytes + ",\"offset\":" + std::to_string(s.gguf_bytes) + "}";
            s.gguf_bytes += kFresh;
        }, std::string(r.name) + " " + r.needle, r.what);
    refused([](Spec& s) {
        s.entry["blk.0.attn_norm.weight"] = R"({"type_id":8,"shape":[64],"bytes":68,"offset":)" + std::to_string(s.gguf_bytes) + "}";
        s.gguf_bytes += kFresh;
    }, "blk.0.attn_norm.weight has type", "a Q8_0 norm");
    {   // a Q8_0 projection (the converter's --core-q8) is a core tensor's other allowed type
        Spec s = base_spec();
        s.entry["output.weight"] = R"({"type_id":8,"shape":[64,32],"bytes":2176,"offset":)" + std::to_string(s.gguf_bytes) + "}";
        s.gguf_bytes += kFresh;
        ergo::Pack p;
        std::string err;
        expect(open_spec(s, p, err), "a Q8_0 output opens (err '" + err + "')");
    }
    refused([](Spec& s) { s.tensors.push_back("blk.1.ffn_up.weight"); }, "blk.1.ffn_up.weight",
            "a tensor of a dense layer in a MoE one");
    // forged output.weight entries (type id, shape, offset, bytes), each refused naming the tensor or the clash
    const struct { const char* entry; const char* needle; const char* what; } forged[] = {
        {R"({"type_id":0,"shape":[64],"offset":0,"bytes":128})", "output.weight", "bytes that do not match the shape"},
        {R"({"type_id":39,"shape":[64],"offset":0,"bytes":34})", "output.weight", "a type a core tensor never has"},
        {R"({"type_id":30,"shape":[64,32],"offset":99999999,"bytes":4096})", "past the gguf section", "a tensor past its section"},
        {R"({"type_id":0,"shape":[4294967296,4294967296,16],"offset":0,"bytes":256})", "output.weight",
         "a shape whose size overflows"},
        {R"({"type_id":4294967296,"shape":[64],"offset":0,"bytes":256})", "output.weight", "a type id past 255"},
        {R"({"type_id":30,"shape":[64,32],"offset":0,"bytes":4096})", "overlaps", "two tensors on the same bytes"},
    };
    for (const auto& f : forged) refused([&f](Spec& s) { s.entry["output.weight"] = f.entry; }, f.needle, f.what);
    // experts.layout variants
    const struct { const char* layout; const char* needle; const char* what; } layouts[] = {
        {"1 39 39 100 8192\n", "4096-aligned", "a misaligned expert offset"},
        {"1 39 39 0 4096\n", "expert blob", "a blob size the hyperparameters do not give"},
        {"1 30 39 0 8192\n", "MXFP4", "non-MXFP4 experts"},
        {"# none\n", "misses MoE layer 1", "a MoE layer with no experts"},
        {"0 39 39 0 8192\n1 39 39 0 8192\n", "no routed experts", "experts on the dense layer"},
        {"1 39 39 0 8192\n1 39 39 0 8192\n", "twice", "a layer listed twice in the layout"},
        {"1 39 39 0 8192 junk\n", "malformed", "trailing junk on a layout line"},
    };
    for (const auto& l : layouts) refused([&l](Spec& s) { s.layout = l.layout; }, l.needle, l.what);
    refused([](Spec& s) { s.experts_bytes = kBlob * 2; }, "past the experts section", "a short experts section");
    // the largest geometry the hyperparameters allow: one blob of 17 * 2^44 bytes times 2^24 experts is 17 * 2^68,
    // which wraps to 0 in 64 bits; the span must be refused, not wrapped into range
    refused([](Spec& s) {
        for (const char* k : {"ergo.embedding_length", "ergo.expert_feed_forward_length", "ergo.expert_count"})
            s.kv[k] = "16777216";
        s.layout = "1 39 39 0 299067162755072\n";
    }, "overflows", "an experts span that overflows 64 bits");
}

/// The cache block size is a format constant: absent means a whole-expert pack, equal opens as cache-capable, and
/// anything else (another size, 0, a string, a negative) is refused naming the key.  The key is model-neutral
/// (moe.cache_block_bytes); the Ergo-era name (ergo.cache_block_bytes) is still read, and both present with
/// different values are refused.
void test_cache_block_key() {
    ergo::Pack plain;
    std::string err;
    expect(open_spec(base_spec(), plain, err) && plain.cache_block_bytes == 0, "a pack without the key opens, whole experts only");
    Spec s = base_spec();
    s.kv["ergo.cache_block_bytes"] = std::to_string(ergo::kCacheBlockBytes);
    ergo::Pack cached;
    expect(open_spec(s, cached, err) && cached.cache_block_bytes == ergo::kCacheBlockBytes,
           "a pack with this build's block size opens cache-capable (err '" + err + "')");
    Spec neu = base_spec();
    neu.kv["moe.cache_block_bytes"] = std::to_string(ergo::kCacheBlockBytes);
    expect(open_spec(neu, cached, err) && cached.cache_block_bytes == ergo::kCacheBlockBytes,
           "the model-neutral key opens cache-capable too (err '" + err + "')");
    Spec both = neu;
    both.kv["ergo.cache_block_bytes"] = std::to_string(ergo::kCacheBlockBytes);
    expect(open_spec(both, cached, err) && cached.cache_block_bytes == ergo::kCacheBlockBytes,
           "both keys with the same value open cache-capable (err '" + err + "')");
    Spec conflict = neu;
    conflict.kv["ergo.cache_block_bytes"] = std::to_string(2 * ergo::kCacheBlockBytes);
    expect(!open_spec(conflict, cached, err) && err.find("moe.cache_block_bytes") != std::string::npos &&
               err.find("ergo.cache_block_bytes") != std::string::npos && err.find("re-pack") != std::string::npos &&
               cached.cache_block_bytes == 0,
           "both keys with different values are refused (err '" + err + "')");
    expect(open_spec(base_spec(), cached, err) && cached.cache_block_bytes == 0,
           "the same Pack reopened on a pack without the key drops the old block size");
    Spec early = base_spec();
    early.kv.erase("ergo.expert_count");   // refused at the hyperparameters, before the key is read
    expect(open_spec(s, cached, err) && !open_spec(early, cached, err) && cached.cache_block_bytes == 0,
           "a reopen refused early drops the old block size too");
    Spec late = s;   // has the key, refused afterwards at the expert layout
    late.layout = "# experts v6: layer gu_type d_type offset blob_bytes\n1 39 39 100 8192\n";
    expect(open_spec(s, cached, err) && cached.cache_block_bytes == ergo::kCacheBlockBytes, "reopened cache-capable");
    expect(!open_spec(late, cached, err) && err.find("4096-aligned") != std::string::npos && cached.cache_block_bytes == 0,
           "a reopen refused at the expert layout, after the key check, keeps no block size (err '" + err + "')");
    Spec late_tensor = s;   // has the key and a good layout, refused last, at a tensor placed past its section
    late_tensor.entry["output.weight"] = R"({"type_id":30,"shape":[64,32],"offset":99999999,"bytes":4096})";
    expect(open_spec(s, cached, err) && cached.cache_block_bytes == ergo::kCacheBlockBytes, "reopened cache-capable again");
    expect(!open_spec(late_tensor, cached, err) && err.find("past the gguf section") != std::string::npos &&
               cached.cache_block_bytes == 0,
           "a reopen refused at the tensors keeps no block size either (err '" + err + "')");
    const std::string other[] = {std::to_string(2 * ergo::kCacheBlockBytes), std::to_string(ergo::kCacheBlockBytes / 17), "0",
                                 std::string(1, '"') + std::to_string(ergo::kCacheBlockBytes) + '"',
                                 "-" + std::to_string(ergo::kCacheBlockBytes), std::to_string(ergo::kCacheBlockBytes) + ".0"};
    for (const std::string& v : other)
        refused([&v](Spec& sp) { sp.kv["ergo.cache_block_bytes"] = v; }, "ergo.cache_block_bytes",
                "cache_block_bytes " + v + " refused");
    for (const std::string& v : other)
        refused([&v](Spec& sp) { sp.kv["moe.cache_block_bytes"] = v; }, "moe.cache_block_bytes",
                "cache_block_bytes " + v + " refused under the model-neutral key");
}

std::vector<uint8_t> file_of(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {(std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()};
}

/// The synthetic pack's experts for the copy pass: expert e is the golden blob with every block's scale raised by
/// e, so each slot's content is distinct (a swapped or aliased slot fails).
std::vector<uint8_t> distinct_experts(const std::vector<uint8_t>& blob, uint64_t bytes) {
    std::vector<uint8_t> experts((size_t) bytes, 0);
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* dst = experts.data() + (size_t) e * kBlob;
        std::copy(blob.begin(), blob.end(), dst);
        for (int b = 0; b < kBlobBytes / (int) ergo::kMxfp4BlockBytes; ++b) dst[b * ergo::kMxfp4BlockBytes] += (uint8_t) e;
    }
    return experts;
}

/// The warm copy expected for one expert: every MXFP4 row dequantized and quantized into format f, zero padded to
/// the slot (the oracle: moe::warm_quantize_row, itself held to a reference in moe_warm_format_test).
std::vector<uint8_t> expected_slot(const uint8_t* src, moe::WarmFormat f, const ergo::WarmCopyLayout& c) {
    std::vector<uint8_t> slot((size_t) c.slot_bytes, 0);
    std::vector<float> row((size_t) (kHidden > kFf ? kHidden : kFf));
    const size_t up_mx = (size_t) kHidden / 32 * 17, dn_mx = (size_t) kFf / 32 * 17;
    for (int r = 0; r < kFf; ++r) {
        ergo::ref::mxfp4_dequant_row(src + (size_t) r * up_mx, kHidden, row.data());
        moe::warm_quantize_row(f, row.data(), kHidden, slot.data() + (size_t) r * c.up_row_bytes);
    }
    for (int r = 0; r < kHidden; ++r) {
        ergo::ref::mxfp4_dequant_row(src + (size_t) kFf * up_mx + (size_t) r * dn_mx, kFf, row.data());
        moe::warm_quantize_row(f, row.data(), kFf, slot.data() + (size_t) kFf * c.up_row_bytes + (size_t) r * c.down_row_bytes);
    }
    return slot;
}

/// The moe.warm_format refusal text: q2 named as retired, a non-string named as such, the value echoed, and every
/// format listed (from moe::kAllWarmFormats, so a new format cannot be left out).
void test_warm_format_messages() {
    ergo::Pack p;
    std::string err;
    Spec retired = base_spec(), number = base_spec(), typo = base_spec();
    retired.kv["moe.warm_format"] = "\"q2\"";
    number.kv["moe.warm_format"] = "5";
    typo.kv["moe.warm_format"] = "\"q2a\"";
    expect(!open_spec(retired, p, err) && err.find("retired") != std::string::npos, "the q2 refusal says q2 is retired (err '" + err + "')");
    expect(!open_spec(number, p, err) && err.find("must be a string") != std::string::npos, "a non-string moe.warm_format is refused as not a string (err '" + err + "')");
    Spec nul = base_spec();
    nul.kv["moe.warm_format"] = "\"q2a-g32-fp8\\u0000x\"";
    expect(!open_spec(nul, p, err) && err.find("'q2a-g32-fp8\\x00x'") != std::string::npos && err.find('\0') == std::string::npos,
           "a NUL in the value is refused and shown escaped, never raw");
    expect(!open_spec(typo, p, err) && err.find("'q2a'") != std::string::npos, "the refusal echoes the bad value (err '" + err + "')");
    expect(err.find("one of: 'none', 'q2a-g32-fp8', ") != std::string::npos, "the formats are quoted and comma separated (err '" + err + "')");
    for (moe::WarmFormat wf : moe::kAllWarmFormats)
        expect(err.find(std::string("'") + moe::warm_format_name(wf) + "'") != std::string::npos,
               std::string("the refusal lists every warm format, ") + moe::warm_format_name(wf) + " included");
}

/// The pack key moe.warm_format: absent gives None (not set); each format name opens; anything else is refused,
/// the retired "q2" and a non-string included, and a refused reopen keeps no previous format.
void test_warm_format_key() {
    ergo::Pack p;
    std::string err;
    expect(open_spec(base_spec(), p, err) && !p.warm_format.has_value(),
           "a pack without moe.warm_format opens with no warm format (no value: no warm tier)");
    for (const char* n : {"none", "q2a-g32-fp8", "q2a-g32-fp8-o0.5", "q3a-g32-fp8"}) {
        Spec s = base_spec();
        s.kv["moe.warm_format"] = std::string("\"") + n + "\"";
        moe::WarmFormat want{};
        moe::parse_warm_format(n, want);
        expect(open_spec(s, p, err) && p.warm_format == want, std::string("moe.warm_format ") + n + " opens: " + err);
    }
    for (const char* bad : {"\"q2\"", "\"Q2A-G32-FP8\"", "\"\"", "5", "true", "\"q2a-g32-fp8\\u0000x\""}) {
        refused([bad](Spec& sp) { sp.kv["moe.warm_format"] = bad; }, "moe.warm_format", std::string("moe.warm_format ") + bad + " refused");
    }
    test_warm_format_messages();
    Spec good = base_spec();
    good.kv["moe.warm_format"] = "\"q3a-g32-fp8\"";
    Spec bad = base_spec();
    bad.kv["moe.warm_format"] = "\"q2\"";
    expect(open_spec(good, p, err) && !open_spec(bad, p, err) && !p.warm_format.has_value(),
           "a refused reopen keeps no previous warm format");
    // resolve_warm_format: the pack's key wins and a disagreeing request is refused; no key takes the request
    moe::WarmFormat f{};
    expect(open_spec(good, p, err) && ergo::resolve_warm_format(p, nullptr, f, err) && f == moe::WarmFormat::Q3aG32Fp8 &&
               ergo::resolve_warm_format(p, "q3a-g32-fp8", f, err) && !ergo::resolve_warm_format(p, "q2a-g32-fp8", f, err) &&
               err.find("moe.warm_format") != std::string::npos && err.find("request q3a-g32-fp8 or no format") != std::string::npos,
           "resolve: the pack's key wins, a disagreeing request is refused (err '" + err + "')");
    expect(open_spec(base_spec(), p, err) && ergo::resolve_warm_format(p, nullptr, f, err) && f == moe::WarmFormat::None &&
               ergo::resolve_warm_format(p, "q2a-g32-fp8", f, err) && f == moe::WarmFormat::Q2aG32Fp8 &&
               !ergo::resolve_warm_format(p, "q2", f, err),
           "resolve: no key gives None or the request; the retired q2 is refused");
}

/// The copy pass against the pack's moe.warm_format: a pack keyed none, and a pack keyed another format.
void warm_copy_key_refusals(const Spec& s, const std::string& out) {
    const moe::WarmFormat f = moe::WarmFormat::Q2aG32Fp8;
    std::string err;
    Spec nokey = s;
    nokey.kv["moe.warm_format"] = "\"none\"";
    ergo::Pack np;
    expect(open_spec(nokey, np, err) && !ergo::write_warm_copy(np, out, f, err) && err.find("is none (no warm tier)") != std::string::npos &&
               err.find("write none") == std::string::npos,
           "warm copy: a pack keyed none is refused, saying to set or remove the key, never to write none (err '" + err + "')");
    moe::WarmFormat rf{};
    expect(!ergo::write_warm_copy(np, out, moe::WarmFormat::None, err) && err.find("moe.warm_format") != std::string::npos &&
               err.find("name a format") == std::string::npos,
           "warm copy: asking for none on a pack keyed none gives the key advice (err '" + err + "')");
    expect(!ergo::resolve_warm_format(np, "q2a-g32-fp8", rf, err) && err.find("is none (no warm tier)") != std::string::npos &&
               err.find("ask for none") == std::string::npos,
           "resolve: a request on a pack keyed none gives the key advice, not 'ask for none' (err '" + err + "')");
    Spec keyed = s;
    keyed.kv["moe.warm_format"] = "\"q3a-g32-fp8\"";
    ergo::Pack kp;
    expect(open_spec(keyed, kp, err) && !ergo::write_warm_copy(kp, out, f, err) && err.find("the pack fixes the format at q3a-g32-fp8 (moe.warm_format)") != std::string::npos && err.find("warm copy: warm format") == std::string::npos &&
               err.find("or no format") == std::string::npos &&
               err.find("request q3a-g32-fp8") != std::string::npos,
           "warm copy: a format that disagrees with the pack's moe.warm_format is refused (err '" + err + "')");
}

/// The warm copy pass's refusals on the pack p already copied to out (whose bytes are good).
void warm_copy_refusals(const Spec& s, ergo::Pack& p, std::vector<uint8_t> experts, const std::string& out,
                        const std::vector<uint8_t>& good) {
    const moe::WarmFormat f = moe::WarmFormat::Q2aG32Fp8;
    std::string err;
    expect(!ergo::write_warm_copy(p, out, moe::WarmFormat::None, err) && err.find("none") != std::string::npos,
           "warm copy: format none is refused (err '" + err + "')");
    const std::vector<uint8_t> pack_before = file_of(pack_path());
    expect(!ergo::write_warm_copy(p, pack_path(), f, err) && err.find("pack itself") != std::string::npos &&
               file_of(pack_path()) == pack_before,
           "warm copy: the pack as the output is refused and the pack is untouched (err '" + err + "')");
    const std::string alias = out + ".alias";   // alias.tmp is a hard link to the pack
    std::filesystem::create_hard_link(pack_path(), alias + ".tmp");
    expect(!ergo::write_warm_copy(p, alias, f, err) && err.find("pack itself") != std::string::npos &&
               file_of(pack_path()) == pack_before && !std::filesystem::exists(alias),
           "warm copy: an output whose .tmp is the pack is refused and the pack is untouched (err '" + err + "')");
    std::filesystem::remove(alias + ".tmp");
    const ergo::HParams saved = p.hp;   // a layout that does not add up gives no slot anywhere
    p.hp.hidden = 65;
    p.hp.expert_ff = 95;
    expect(ergo::warm_copy_offset(p, f, 1, 0) == ergo::kWarmNoSlot, "warm copy: no slot when the hyperparameters give no layout");
    expect(!ergo::write_warm_copy(p, out, f, err) && err.find("must both be multiples of 32") != std::string::npos &&
               err.find("cannot have a warm tier") != std::string::npos && err.find("moe.warm_format") == std::string::npos,
           "warm copy: a pack whose rows are not whole 32-value groups is refused, naming the rule (err '" + err + "')");
    ergo::HParams odd = saved;
    odd.hidden = 48;   // 2 * 48 * 64 is a multiple of 32, but a 48-wide row is not whole groups
    odd.expert_ff = 64;
    expect(ergo::warm_copy_layout(odd, f).slot_bytes == 0, "warm copy: no layout when hidden alone is not a multiple of 32");
    p.hp = saved;
    expect(ergo::warm_copy_offset(p, moe::WarmFormat::None, 1, 0) == ergo::kWarmNoSlot, "warm copy: no slot for format none");
    expect(!ergo::write_warm_copy(p, out + ".missing-dir/x.warm", f, err) && err.find("for writing") != std::string::npos,
           "warm copy: an output that cannot be opened is refused (err '" + err + "')");
    const std::string away = pack_path() + ".away";
    std::filesystem::rename(pack_path(), away);
    expect(!ergo::write_warm_copy(p, out, f, err) && err.find("warm copy: open") != std::string::npos,
           "warm copy: a pack file that is gone is refused (err '" + err + "')");
    std::filesystem::rename(away, pack_path());
    experts[2 * kBlob + 17] = 0xFF;   // expert 2, block 1: scale 255 dequantizes to non-finite values
    {
        std::vector<float> row0((size_t) kHidden);
        ergo::ref::mxfp4_dequant_row(experts.data() + 2 * kBlob, kHidden, row0.data());
        expect(!std::all_of(row0.begin(), row0.end(), [](float v) { return std::isfinite(v); }),
               "warm copy: the premise holds, scale 255 makes expert 2's up row 0 non-finite");
    }
    ergo::Pack bad;
    expect(open_spec(s, bad, err, &experts), "warm copy: the bad-scale pack opens: " + err);
    expect(!ergo::write_warm_copy(bad, out, f, err) && err.find("convert layer 1 expert 2 up row 0") != std::string::npos &&
               err.find("re-convert") != std::string::npos,
           "warm copy: an expert the format cannot hold is refused naming the layer, expert and row (err '" + err + "')");
    expect(file_of(out) == good && !std::filesystem::exists(out + ".tmp"),
           "warm copy: a failed run leaves the previous good copy and no .tmp");
    warm_copy_key_refusals(s, out);
    expect(ergo::warm_copy_offset(p, f, 0, 0) == ergo::kWarmNoSlot && ergo::warm_copy_offset(p, f, 99, 0) == ergo::kWarmNoSlot &&
               ergo::warm_copy_offset(p, f, 1, kExperts) == ergo::kWarmNoSlot && ergo::warm_copy_offset(p, f, 1, -1) == ergo::kWarmNoSlot,
           "warm copy: no slot for a dense layer, a layer past the end or an expert out of range");
}

/// Cosine between a and b (0-norm vectors count as norm 1).
double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) { dot += (double) a[i] * b[i]; na += (double) a[i] * a[i]; nb += (double) b[i] * b[i]; }
    return dot / std::sqrt((na > 0 ? na : 1) * (nb > 0 ? nb : 1));
}

/// Every expert's slot in the copy got: its warm rows at warm_copy_offset, zero padded, and the forward from the slot
/// tracking the MXFP4 expert.
void check_warm_slots(const ergo::Pack& p, const std::vector<uint8_t>& experts, const std::vector<uint8_t>& got,
                      moe::WarmFormat f, const ergo::WarmCopyLayout& c) {
    const std::string name = moe::warm_format_name(f);
    std::vector<float> x((size_t) kHidden), norm((size_t) kHidden, 1.0f), a((size_t) kHidden), b((size_t) kHidden);
    for (int i = 0; i < kHidden; ++i) x[(size_t) i] = 0.03125f * (float) (i - kHidden / 2);
    // sanity bars only; the exact check below is the real one (measured here: 2-bit 0.87, 3-bit 0.98)
    constexpr double kBar2bit = 0.80, kBar3bit = 0.95;
    const double bar = f == moe::WarmFormat::Q3aG32Fp8 ? kBar3bit : kBar2bit;
    for (int e = 0; e < kExperts; ++e) {
        const uint8_t* src = experts.data() + (size_t) e * kBlob;
        const std::vector<uint8_t> want = expected_slot(src, f, c);
        const uint64_t off = ergo::warm_copy_offset(p, f, 1, e);
        expect(off == ergo::kWarmCopyHeaderBytes + (uint64_t) e * c.slot_bytes && off + c.slot_bytes <= got.size() &&
                   std::equal(want.begin(), want.end(), got.begin() + (std::ptrdiff_t) off),
               "warm copy: expert " + std::to_string(e) + "'s slot is its warm rows, zero padded (" + name + ")");
        if (off + c.slot_bytes > got.size()) continue;
        ergo::ref::expert_forward(src, kHidden, kFf, x.data(), norm.data(), kNormEps, a.data());
        const bool fw = ergo::warm_expert_forward(got.data() + off, kHidden, kFf, f, x.data(), norm.data(), kNormEps, b.data());
        // exact: the forward from the slot equals the reference forward over the oracle's own dequantized rows
        std::vector<float> exact((size_t) kHidden);
        const bool ok = ergo::ref::expert_forward_any(
            {want.data(), kHidden, kFf, (size_t) c.up_row_bytes, (size_t) c.down_row_bytes},
            [f](const uint8_t* r, int cols, float* o) { return moe::warm_dequant_row(f, r, cols, o); }, x.data(), norm.data(),
            kNormEps, exact.data());
        expect(ok && fw && exact == b, "warm copy: expert " + std::to_string(e) + " forward from the slot is exact (" + name + ")");
        const double cs = cosine(a, b);
        expect(fw && cs > bar, "warm copy: expert " + std::to_string(e) + " forward from the slot tracks MXFP4 (" + name +
                                   ", cosine " + std::to_string(cs) + ")");
    }
}

/// The copy pass for format f over a larger stale copy and .tmp: layout, the whole header, the size, every slot.
void check_warm_format(const ergo::Pack& p, const std::vector<uint8_t>& experts, const std::string& out, moe::WarmFormat f) {
    std::string err;
    const std::string name = moe::warm_format_name(f);
    const ergo::WarmCopyLayout c = ergo::warm_copy_layout(p.hp, f);
    const uint64_t ur = moe::warm_row_bytes(f, kHidden), dr = moe::warm_row_bytes(f, kFf);
    expect(c.source_bytes == (uint64_t) kBlobBytes && c.up_row_bytes == ur && c.down_row_bytes == dr &&
               c.warm_bytes == (uint64_t) kFf * ur + (uint64_t) kHidden * dr && c.slot_bytes % ergo::kWarmSlotAlign == 0 &&
               c.slot_bytes >= c.warm_bytes && c.slot_bytes < c.warm_bytes + ergo::kWarmSlotAlign,
           "warm copy layout (" + name + "): rows, warm bytes and a 4 KiB-rounded slot");
    {
        std::ofstream junk(out, std::ios::binary | std::ios::trunc);   // a larger stale copy to replace
        junk << std::string(100000, 'J');
        std::ofstream stale(out + ".tmp", std::ios::binary | std::ios::trunc);
        stale << std::string(100000, 'T');
    }
    expect(ergo::write_warm_copy(p, out, f, err), "warm copy writes (" + name + "): " + err);
    expect(!std::filesystem::exists(out + ".tmp"), "warm copy: no .tmp left after a good run");
    const std::vector<uint8_t> got = file_of(out);
    expect(got.size() == ergo::kWarmCopyHeaderBytes + (size_t) kExperts * c.slot_bytes, "warm copy: header and 4 slots (" + name + ")");
    moe::PackIdentity id{};
    expect(ergo::source_identity(p, f, id, err), "the pack has a source identity: " + err);
    const std::string header = ergo::warm_copy_header(p, f, id);
    const std::string text = "basalt-warm v2\nformat " + name + "\nsource_identity " + moe::identity_hex(id) + "\nmoe_layers 1\nexperts 4\nsource_bytes 6528\nwarm_bytes " +
                             std::to_string(c.warm_bytes) + "\nup_row_bytes " + std::to_string(ur) + "\ndown_row_bytes " +
                             std::to_string(dr) + "\nslot_bytes " + std::to_string(c.slot_bytes) + "\nslot_align " + std::to_string(ergo::kWarmSlotAlign) + "\n";
    expect(got.size() >= header.size() && std::equal(header.begin(), header.end(), got.begin()) &&
               header.size() == ergo::kWarmCopyHeaderBytes && header.compare(0, text.size(), text) == 0 &&
               std::all_of(header.begin() + (std::ptrdiff_t) text.size(), header.end(), [](char v) { return v == '\0'; }),
           "warm copy: the header is exactly the magic, format, counts and sizes, zero padded (" + name + ")");
    check_warm_slots(p, experts, got, f, c);
}

/// A row the format cannot hold (one group 2^80 times another): the refusal names the row and suggests only other
/// formats, or, with the pack's key set, says the key fixes the format.
void test_warm_copy_range_refusal(const Spec& s, std::vector<uint8_t> experts, const std::string& out) {
    std::string err;
    experts[2 * kBlob] = (uint8_t) (127 + 20);        // expert 2, up row 0, block 0: scale 2^20
    experts[2 * kBlob + 17] = (uint8_t) (127 - 60);   // block 1: scale 2^-60
    ergo::Pack wide;
    expect(open_spec(s, wide, err, &experts), "warm copy: the wide-range pack opens: " + err);
    for (moe::WarmFormat f : {moe::WarmFormat::Q2aG32Fp8, moe::WarmFormat::Q2aG32Fp8Outliers, moe::WarmFormat::Q3aG32Fp8}) {
        const std::string name = moe::warm_format_name(f);
        const bool refused = !ergo::write_warm_copy(wide, out, f, err);
        expect(refused && err.find("convert layer 1 expert 2 up row 0") != std::string::npos &&
                   err.find("cannot hold") != std::string::npos && err.find("no warm format can hold this row") != std::string::npos &&
                   err.find("moe.warm_format") == std::string::npos,
               "warm copy: a range no format holds (" + name + ") is refused, promising no other format (err '" + err + "')");
    }
    Spec keyed = s;
    keyed.kv["moe.warm_format"] = "\"q2a-g32-fp8\"";
    ergo::Pack kp;
    expect(open_spec(keyed, kp, err, &experts) && !ergo::write_warm_copy(kp, out, moe::WarmFormat::Q2aG32Fp8, err) &&
               err.find("no warm format can hold this row") != std::string::npos &&
               err.find("remove the pack's moe.warm_format") != std::string::npos,
           "warm copy: with the key set, the range refusal says to remove the key (err '" + err + "')");
}

/// The source-pack identity in the warm copy: a copy matches only the exact files it was written from.  Other
/// weights in the same layout, a changed pack size, an older copy without an identity and a pack without recorded
/// digests are all refused, and open_warm_tier then runs with no warm tier and says to rebuild.
void test_warm_copy_identity(const Spec& s, const std::vector<uint8_t>& experts, const std::string& out) {
    const moe::WarmFormat f = moe::WarmFormat::Q2aG32Fp8;
    std::string err, why;
    ergo::Pack p;
    expect(open_spec(s, p, err, &experts) && ergo::write_warm_copy(p, out, f, err), "identity: the copy writes: " + err);
    expect(ergo::warm_copy_matches(p, out, f, why), "identity: the copy matches the pack it was written from: " + why);
    moe::PackIdentity id{};
    const std::vector<uint8_t> written = file_of(out);
    expect(ergo::source_identity(p, f, id, err) && written.size() > ergo::kWarmCopyHeaderBytes &&
               std::string(written.begin(), written.begin() + (std::ptrdiff_t) ergo::kWarmCopyHeaderBytes).find("\nsource_identity " + moe::identity_hex(id) + "\n") !=
                   std::string::npos,
           "identity: the header carries the pack's source identity");
    Spec keyed = s;
    keyed.kv["moe.warm_format"] = "\"q2a-g32-fp8\"";
    ergo::Pack kp;
    expect(open_spec(keyed, kp, err, &experts), "identity: the keyed pack opens: " + err);
    std::string log;
    expect(ergo::open_warm_tier(kp, out, nullptr, log) == moe::WarmFormat::None && log.find("other model files") != std::string::npos &&
               log.find("rebuild") != std::string::npos,
           "identity: a pack whose metadata changed (another identity) gets no warm tier and is told to rebuild (log '" + log + "')");
    expect(ergo::write_warm_copy(kp, out, f, err) && ergo::open_warm_tier(kp, out, nullptr, log) == f,
           "identity: once rebuilt from this pack, the warm tier opens: " + err + log);
    expect(log.empty(), "identity: an open after a refusal leaves log empty (log '" + log + "')");
    std::vector<uint8_t> other = experts;   // the same layout, other weights: one code byte differs
    other[3 * kBlob + 40] ^= 0x11;
    ergo::Pack op;
    expect(open_spec(keyed, op, err, &other) && !ergo::warm_copy_matches(op, out, f, why) &&
               why.find("other model files") != std::string::npos,
           "identity: the same layout from different weights is refused (why '" + why + "')");
    expect(ergo::open_warm_tier(op, out, nullptr, log) == moe::WarmFormat::None, "identity: other weights run with no warm tier");
    Spec bigger = keyed;
    bigger.gguf_bytes += 4096;   // a changed pack size (and so a changed gguf digest)
    ergo::Pack bp;
    expect(open_spec(bigger, bp, err, &experts) && !ergo::warm_copy_matches(bp, out, f, why) &&
               why.find("other model files") != std::string::npos,
           "identity: a changed pack size is refused (why '" + why + "')");
}

/// Rewrites the version digit of the warm copy at path ("basalt-warm v<digit>") to digit.
void set_warm_version(const std::string& path, char digit) {
    std::vector<uint8_t> b = file_of(path);
    b[sizeof ergo::kWarmMagicPrefix - 1] = (uint8_t) digit;
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    o.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
}

void test_warm_copy_foreign(const ergo::Pack& kp, const std::string& out);

/// Damaged or foreign warm copies of the keyed pack: an older copy, a newer one, an incomplete header, and (through
/// test_warm_copy_foreign) a truncated one, another format, an unrelated file and a missing one.
void test_warm_copy_damaged(const Spec& s, const std::vector<uint8_t>& experts, const std::string& out) {
    const moe::WarmFormat f = moe::WarmFormat::Q2aG32Fp8;
    std::string err, why;
    Spec keyed = s;
    keyed.kv["moe.warm_format"] = "\"q2a-g32-fp8\"";
    ergo::Pack kp;
    expect(open_spec(keyed, kp, err, &experts) && ergo::write_warm_copy(kp, out, f, err), "identity: rewrite for the next cases: " + err);
    set_warm_version(out, '1');   // "basalt-warm v1": an older copy, which has no identity line
    expect(!ergo::warm_copy_matches(kp, out, f, why) && why.find("older copy") != std::string::npos,
           "identity: an older copy without a source identity is refused (why '" + why + "')");
    expect(ergo::warm_copy_matches(kp, out, f, why) == false && ergo::write_warm_copy(kp, out, f, err) &&
               ergo::warm_copy_matches(kp, out, f, why) && why.empty(),
           "identity: a match after a refusal leaves why empty (why '" + why + "')");
    set_warm_version(out, '9');   // a copy from a newer build
    expect(!ergo::warm_copy_matches(kp, out, f, why) && why.find("newer build") != std::string::npos &&
               why.find("older") == std::string::npos && why.find("not a basalt warm copy") == std::string::npos,
           "identity: a newer copy is called newer, not older or foreign (why '" + why + "')");
    expect(why.find("rebuild the warm copy from this pack") == std::string::npos && why.find("newer build, or remove") != std::string::npos,
           "identity: a newer copy is not told to rebuild from this older build (why '" + why + "')");
    {
        std::vector<uint8_t> b = file_of(out);   // version 10: a number, not a digit
        const size_t n = sizeof ergo::kWarmMagicPrefix - 1;
        b.insert(b.begin() + (std::ptrdiff_t) n, '1');
        b[n + 1] = '0';
        std::ofstream o(out, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    }
    expect(!ergo::warm_copy_matches(kp, out, f, why) && why.find("version 10") != std::string::npos,
           "identity: a v10 copy is called newer (why '" + why + "')");
    {
        std::ofstream o(out, std::ios::binary | std::ios::trunc);   // a 7-digit version is past the cap: not a warm copy
        std::string h = std::string(ergo::kWarmMagicPrefix) + "1234567\n";
        h.resize(8192, '\0');
        o << h;
    }
    expect(!ergo::warm_copy_matches(kp, out, f, why) && why.find("not a basalt warm copy") != std::string::npos,
           "identity: a 7-digit version is not a warm copy (why '" + why + "')");
    {
        std::ofstream o(out, std::ios::binary | std::ios::trunc);
        std::string h = "basalt-warm v2\nformat q2a-g32-fp8\n";
        h.resize(8192, '\0');
        o << h;
    }
    expect(!ergo::warm_copy_matches(kp, out, f, why) && why.find("incomplete header") != std::string::npos &&
               why.find("not a basalt warm copy") == std::string::npos &&
               why.find("..., this pack") == std::string::npos,
           "identity: a header cut after its format line is called incomplete (why '" + why + "')");
    expect(ergo::write_warm_copy(kp, out, f, err), "identity: rewrite: " + err);
    test_warm_copy_foreign(kp, out);
}

/// Truncated, another format, unrelated and missing copies of the keyed pack kp, and the rebuild advice.
void test_warm_copy_foreign(const ergo::Pack& kp, const std::string& out) {
    const moe::WarmFormat f = moe::WarmFormat::Q2aG32Fp8;
    std::string err, why;
    expect(ergo::write_warm_copy(kp, out, f, err), "identity: rewrite: " + err);
    std::filesystem::resize_file(out, std::filesystem::file_size(out) - 4096);
    expect(!ergo::warm_copy_matches(kp, out, f, why) && why.find("truncated") != std::string::npos,
           "identity: a truncated copy is refused (why '" + why + "')");
    expect(ergo::write_warm_copy(kp, out, f, err), "identity: rewrite: " + err);
    expect(!ergo::warm_copy_matches(kp, out, moe::WarmFormat::Q3aG32Fp8, why) && why.find("written in format q2a-g32-fp8") != std::string::npos &&
               why.find("other model files") == std::string::npos,
           "identity: a copy in another format from the same files says another format, not other files (why '" + why + "')");
    {
        std::ofstream o(out, std::ios::binary | std::ios::trunc);
        o << std::string(8192, 'z');
    }
    expect(!ergo::warm_copy_matches(kp, out, f, why) && why.find("not a basalt warm copy") != std::string::npos &&
               why.find("older") == std::string::npos,
           "identity: an unrelated file is not called an older copy (why '" + why + "')");
    expect(!ergo::warm_copy_matches(kp, out + ".nope", f, why) && why.find("missing") != std::string::npos,
           "identity: a missing copy is refused (why '" + why + "')");
    std::string log;
    expect(ergo::open_warm_tier(kp, out, "q9-bogus", log) == moe::WarmFormat::None && log.find("no warm tier") != std::string::npos,
           "identity: a bad requested format gets no warm tier, with a log (log '" + log + "')");
    expect(ergo::open_warm_tier(kp, out, "none", log) == moe::WarmFormat::None,
           "identity: requested none gets no warm tier");
    {
        std::ofstream o(out, std::ios::binary | std::ios::trunc);
        o << std::string(100, 'b');
    }
    expect(!ergo::warm_copy_matches(kp, out, f, why) && why.find("shorter than its header") != std::string::npos &&
               why.find("missing") == std::string::npos,
           "identity: a 100-byte file is shorter than its header (why '" + why + "')");
    expect(why.find("WARM COPY in basalt(5)") != std::string::npos,
           "identity: the rebuild advice names how (why '" + why + "')");
}

/// A pack written before digests were recorded has no identity: no warm copy, no warm tier, told to re-convert.
void test_warm_copy_no_digests(const Spec& s, const std::vector<uint8_t>& experts, const std::string& out) {
    const moe::WarmFormat f = moe::WarmFormat::Q2aG32Fp8;
    std::string err, why;
    Spec keyed = s;
    keyed.kv["moe.warm_format"] = "\"q2a-g32-fp8\"";
    struct NoDigests {   // a pack written before digests were recorded has no identity; restored however this ends
        NoDigests() { g_record_digests = false; }
        ~NoDigests() { g_record_digests = true; }
        NoDigests(const NoDigests&) = delete;
        NoDigests& operator=(const NoDigests&) = delete;
    } no_digests;
    ergo::Pack np;
    expect(open_spec(keyed, np, err, &experts) && !ergo::write_warm_copy(np, out, f, err) &&
               err.find("no recorded SHA-256") != std::string::npos,
           "identity: a pack without recorded digests gets no warm copy (err '" + err + "')");
    expect(!ergo::warm_copy_matches(np, out, f, why) && why.find("no recorded SHA-256") != std::string::npos &&
               why.find("rebuild the warm copy") == std::string::npos && why.find("re-convert the pack") != std::string::npos,
           "identity: and no warm tier (why '" + why + "')");
}

/// The warm copy pass on the synthetic pack, for every format; then the refusals and a damaged slot.
void test_warm_copy() {
    const std::vector<uint8_t> blob = golden_blob();
    if (blob.empty()) return;
    const Spec s = base_spec();
    const std::vector<uint8_t> experts = distinct_experts(blob, s.experts_bytes);
    ergo::Pack p;
    std::string err;
    expect(open_spec(s, p, err, &experts), "warm copy: the pack opens: " + err);
    const std::string out = (std::filesystem::path(basalt::platform::temp_dir()) / "ergo_pack_test.warm").string();
    for (moe::WarmFormat f : {moe::WarmFormat::Q2aG32Fp8, moe::WarmFormat::Q2aG32Fp8Outliers, moe::WarmFormat::Q3aG32Fp8})
        check_warm_format(p, experts, out, f);
    // the refusals last: they rewrite the pack with a damaged expert
    expect(ergo::write_warm_copy(p, out, moe::WarmFormat::Q2aG32Fp8, err), "warm copy rewrites q2a-g32-fp8: " + err);
    warm_copy_refusals(s, p, experts, out, file_of(out));
    test_warm_copy_range_refusal(s, experts, out);
    test_warm_copy_identity(s, experts, out);
    test_warm_copy_damaged(s, experts, out);
    test_warm_copy_no_digests(s, experts, out);
    expect(!ergo::write_warm_copy(p, out, moe::WarmFormat::None, err) && err.find("name a format") != std::string::npos &&
               err.find("none", err.find("name a format")) == std::string::npos,
           "warm copy: format none is refused, and the formats it offers leave none out (err '" + err + "')");
    std::vector<uint8_t> damaged((size_t) ergo::warm_copy_layout(p.hp, moe::WarmFormat::Q2aG32Fp8).warm_bytes, 0);
    const float nan = std::nanf("");
    std::memcpy(damaged.data(), &nan, 4);
    std::vector<float> x((size_t) kHidden, 0.5f), norm((size_t) kHidden, 1.0f), o((size_t) kHidden, 7.0f);
    expect(!ergo::warm_expert_forward(damaged.data(), kHidden, kFf, moe::WarmFormat::Q2aG32Fp8, x.data(), norm.data(), kNormEps, o.data()) &&
               o[0] == 7.0f,
           "warm copy: a damaged slot is refused by the forward, which leaves out untouched");
    std::error_code ec;
    std::filesystem::remove(out, ec);
}

}  // namespace

int main() {
    test_valid_pack();
    test_refusals();
    test_cache_block_key();
    test_warm_format_key();
    test_warm_copy();
    std::error_code ec;
    std::filesystem::remove(pack_path(), ec);
    if (g_fail) {
        std::printf("ergo_pack_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ergo_pack_test: all ok\n");
    return 0;
}
