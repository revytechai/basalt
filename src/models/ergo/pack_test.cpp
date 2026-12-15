// src/models/ergo/pack_test.cpp - Amazon Ergo (2823): open_pack on a tiny synthetic ergo pack: the tensor table, the
// expert layout and offsets, the expert blob read back through the pack against ref::expert_forward, and every refusal.
#include "basalt/core/model_format.hpp"
#include "basalt/platform/file.hpp"
#include "models/ergo/pack.hpp"
#include "models/ergo/q2_pack.hpp"
#include "models/ergo/ref_ops.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <vector>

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

/// The copy pass's refusals on the pack p already copied to out (whose bytes are good): out_path the pack itself,
/// the pack file gone, an expert with a scale past E8M0 (each a refusal leaving the good copy and no .tmp), and
/// q2_copy_offset for a dense layer, a layer past the end and an expert out of range.
void q2_copy_refusals(const Spec& s, ergo::Pack& p, std::vector<uint8_t> experts, const std::string& out,
                      const std::vector<uint8_t>& good) {
    std::string err;
    const std::vector<uint8_t> pack_before = file_of(pack_path());
    expect(!ergo::write_q2_copy(p, pack_path(), err) && err.find("pack itself") != std::string::npos &&
               file_of(pack_path()) == pack_before,
           "q2 copy: the pack as the output is refused and the pack is untouched (err '" + err + "')");
    const std::string alias = out + ".alias";   // alias.tmp is a hard link to the pack
    std::filesystem::create_hard_link(pack_path(), alias + ".tmp");
    expect(!ergo::write_q2_copy(p, alias, err) && err.find("pack itself") != std::string::npos &&
               file_of(pack_path()) == pack_before && !std::filesystem::exists(alias),
           "q2 copy: an output whose .tmp is the pack is refused and the pack is untouched (err '" + err + "')");
    std::filesystem::remove(alias + ".tmp");
    const ergo::HParams saved = p.hp;   // a layout that does not add up gives no slot anywhere
    p.hp.hidden = 65;   // 2 x 65 x 95 values is not whole 32-value blocks
    p.hp.expert_ff = 95;
    expect(ergo::q2_copy_offset(p, 1, 0) == ergo::kQ2NoSlot, "q2 copy: no slot when the hyperparameters give no layout");
    p.hp = saved;
    const std::string away = pack_path() + ".away";
    std::filesystem::rename(pack_path(), away);
    expect(!ergo::write_q2_copy(p, out, err) && err.find("q2 copy: open") != std::string::npos,
           "q2 copy: a pack file that is gone is refused (err '" + err + "')");
    std::filesystem::rename(away, pack_path());
    experts[2 * kBlob + 17] = 0xFF;   // expert 2, block 1: scale 255 is NaN
    ergo::Pack bad;
    expect(open_spec(s, bad, err, &experts), "q2 copy: the bad-scale pack opens: " + err);
    expect(!ergo::write_q2_copy(bad, out, err) && err.find("convert layer 1 expert 2") != std::string::npos,
           "q2 copy: a scale past E8M0 is refused naming the expert (err '" + err + "')");
    expect(file_of(out) == good && !std::filesystem::exists(out + ".tmp"),
           "q2 copy: a failed run leaves the previous good copy and no .tmp");
    expect(ergo::q2_copy_offset(p, 0, 0) == ergo::kQ2NoSlot && ergo::q2_copy_offset(p, 99, 0) == ergo::kQ2NoSlot &&
               ergo::q2_copy_offset(p, 1, kExperts) == ergo::kQ2NoSlot && ergo::q2_copy_offset(p, 1, -1) == ergo::kQ2NoSlot,
           "q2 copy: no slot for a dense layer, a layer past the end or an expert out of range");
}

/// The 2-bit copy pass on the synthetic pack (layer 1's experts distinct copies of the golden blob): the whole
/// header, the file's size over a larger stale file, every expert's slot holding mxfp4_to_q2 of its MXFP4 bytes at
/// q2_copy_offset, no .tmp left; then the refusals (q2_copy_refusals and an unwritable output).
void test_q2_copy() {
    const std::vector<uint8_t> blob = golden_blob();
    if (blob.empty()) return;
    const Spec s = base_spec();
    const std::vector<uint8_t> experts = distinct_experts(blob, s.experts_bytes);
    ergo::Pack p;
    std::string err;
    expect(open_spec(s, p, err, &experts), "q2 copy: the pack opens: " + err);
    const ergo::Q2CopyLayout c = ergo::q2_copy_layout(p.hp);
    expect(c.source_bytes == (uint64_t) kBlobBytes && c.q2_bytes == (uint64_t) kBlobBytes / 17 * 9 && c.slot_bytes == 4096,
           "q2 copy layout: 6528 MXFP4 bytes, 3456 Q2 bytes, one 4 KiB slot");
    const std::string out = (std::filesystem::path(basalt::platform::temp_dir()) / "ergo_pack_test.q2").string();
    {
        std::ofstream junk(out, std::ios::binary | std::ios::trunc);   // a larger stale copy to replace
        junk << std::string(100000, 'J');
        std::ofstream stale(out + ".tmp", std::ios::binary | std::ios::trunc);   // and a larger stale .tmp
        stale << std::string(100000, 'T');
    }
    expect(ergo::write_q2_copy(p, out, err), "q2 copy writes: " + err);
    expect(!std::filesystem::exists(out + ".tmp"), "q2 copy: no .tmp left after a good run");
    const std::vector<uint8_t> got = file_of(out);
    expect(got.size() == ergo::kQ2CopyHeaderBytes + (size_t) kExperts * c.slot_bytes, "q2 copy: header and 4 slots");
    const std::string header = ergo::q2_copy_header(p);
    const std::string text = "basalt-ergo-q2 v1\nmoe_layers 1\nexperts 4\nsource_bytes 6528\nq2_bytes 3456\n"
                             "slot_bytes 4096\nslot_align 4096\ncache_block_q2_bytes 36864\n";
    expect(got.size() >= header.size() && std::equal(header.begin(), header.end(), got.begin()) &&
               header.size() == ergo::kQ2CopyHeaderBytes && header.compare(0, text.size(), text) == 0 &&
               std::all_of(header.begin() + (std::ptrdiff_t) text.size(), header.end(), [](char v) { return v == '\0'; }),
           "q2 copy: the header is exactly the format, counts, sizes, alignment and cache block, zero padded");
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> want((size_t) c.q2_bytes);
        const uint8_t* src = experts.data() + (size_t) e * kBlob;
        ergo::mxfp4_to_q2(src, (size_t) kBlobBytes / 17, want.data());
        const uint64_t off = ergo::q2_copy_offset(p, 1, e);
        expect(off == ergo::kQ2CopyHeaderBytes + (uint64_t) e * c.slot_bytes && off + c.slot_bytes <= got.size() &&
                   std::equal(want.begin(), want.end(), got.begin() + (std::ptrdiff_t) off) &&
                   std::all_of(got.begin() + (std::ptrdiff_t) (off + c.q2_bytes), got.begin() + (std::ptrdiff_t) (off + c.slot_bytes),
                               [](uint8_t v) { return v == 0; }),
               "q2 copy: expert " + std::to_string(e) + "'s slot is its Q2 blob, zero padded");
    }
    expect(!ergo::write_q2_copy(p, out + ".missing-dir/x.q2", err) && err.find("for writing") != std::string::npos,
           "q2 copy: an unwritable output is refused (err '" + err + "')");
    q2_copy_refusals(s, p, experts, out, got);
    std::error_code ec;
    std::filesystem::remove(out, ec);
}

}  // namespace

int main() {
    test_valid_pack();
    test_refusals();
    test_cache_block_key();
    test_q2_copy();
    std::error_code ec;
    std::filesystem::remove(pack_path(), ec);
    if (g_fail) {
        std::printf("ergo_pack_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("ergo_pack_test: all ok\n");
    return 0;
}
