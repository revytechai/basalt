// src/offload/pack_reader.cpp - the pack reader of the offload layer (see pack_reader.hpp). The container and the metadata JSON come
// from core::ModelFile; the sections' own records are read and checked here against a PackProfile. Nothing here reads a weight.
#include "basalt/offload/pack_reader.hpp"

#include "basalt/backend/stq_types.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <sstream>

namespace basalt::offload {

namespace {

constexpr uint64_t kI8Align = 256;   // the int8 and FP8 sections' alignment (tools/convert I8_ALIGN)

std::string num(uint64_t v) { return std::to_string(v); }

// -- the expert blob sizes of the two formats with a fixed size
constexpr int kNvfp4 = 40, kMxfp8 = 46;

bool nonneg(const core::Json* j) { return j != nullptr && j->type == core::Json::Type::Int && !j->neg; }

bool mul_ok(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

// a section's bytes the record says it has against what the table holds
bool section_holds(const core::ModelFile& mf, const char* name, const core::Json* rec, const core::ModelFile::Section*& sec, std::string& err) {
    sec = mf.find(name);
    if (sec == nullptr) {
        err = std::string("meta.") + name + " is present but the pack has no section " + name;
        return false;
    }
    if (const core::Json* b = rec->get("bytes")) {
        if (!nonneg(b)) {
            err = std::string("meta.") + name + ".bytes is not a size";
            return false;
        }
        if (sec->bytes < b->u64()) {
            err = std::string(name) + " is truncated: the section holds " + num(sec->bytes) + " B, its record says " + num(b->u64());
            return false;
        }
    }
    return true;
}

PackSpan span_of(const core::ModelFile::Section& s, uint64_t off, uint64_t bytes) { return PackSpan{s.path, s.offset + off, bytes}; }

// a section's tensors in the pack: the record that names them, the section they lie in, and the tensors themselves
struct TensorSection {
    const core::Json* rec = nullptr;      // the record: null when the pack has no such tensors
    const core::ModelFile::Section* sec = nullptr;
    const core::Json* tensors = nullptr;
};

// the record of a section's tensors and the section they must lie in: a pack without the record has none of them
bool find_tensor_section(const core::ModelFile& mf, const core::Json& meta, const char* name, TensorSection& out, std::string& err) {
    const core::Json* rec = meta.get(name);
    if (rec == nullptr) return true;
    const core::Json* tensors = rec->get("tensors");
    if (tensors == nullptr || !tensors->is_object()) {
        err = std::string("meta.") + name + " names no tensors";
        return false;
    }
    const core::ModelFile::Section* sec = nullptr;
    if (!section_holds(mf, name, rec, sec, err)) return false;
    out.rec = rec;
    out.sec = sec;
    out.tensors = tensors;
    return true;
}

struct TypeSize { uint32_t id; uint64_t block, bytes; const char* name; };
constexpr TypeSize kTypes[] = {{kTypeF32, 1, 4, "F32"}, {kTypeF16, 1, 2, "F16"}, {kTypeBf16, 1, 2, "BF16"}, {kTypeI8, 1, 1, "I8"},
                               {kTypeQ8, 32, 34, "Q8_0"}, {kTypeIq4Nl, 32, 18, "IQ4_NL"}, {kTypeQ6K, 256, 210, "Q6_K"}};
const TypeSize* type_size(uint32_t id) {
    for (const TypeSize& t : kTypes)
        if (t.id == id) return &t;
    return nullptr;
}

// "<arch>.<key>" of the pack's metadata when present: its value must be the profile's
bool check_key(const core::Json& kv, const PackProfile& p, const char* key, int64_t want, bool required, std::string& err) {
    const std::string full = std::string(p.arch) + "." + key;
    const core::Json* v = kv.get(full);
    if (v == nullptr) {
        if (!required) return true;
        err = "the pack's metadata has no " + full + " (the profile of " + p.name + " has " + std::to_string(want) + ")";
        return false;
    }
    if (!nonneg(v)) {
        err = full + " is not a count";
        return false;
    }
    if ((int64_t) v->u64() != want) {
        err = full + " = " + num(v->u64()) + ", the profile of " + p.name + " has " + std::to_string(want);
        return false;
    }
    return true;
}

bool read_geometry(const core::Json& meta, const PackProfile& p, std::string& err) {
    const core::Json* kv = meta.get("gguf_kv");
    if (kv == nullptr || !kv->is_object()) {
        err = "the pack's metadata has no gguf_kv";
        return false;
    }
    if (const core::Json* a = kv->get("general.architecture"); a != nullptr && a->is_string() && a->s != p.arch) {
        err = "general.architecture = '" + a->s + "', the profile of " + p.name + " is '" + p.arch + "'";
        return false;
    }
    struct K { const char* key; int64_t want; bool required; };
    const K keys[] = {{"block_count", p.n_layers, true},
                      {"expert_count", p.n_expert, true},
                      {"embedding_length", p.n_embd, true},
                      {"expert_feed_forward_length", p.ff, true},
                      {"expert_used_count", p.n_expert_used, false},
                      {"attention.head_count", p.heads, false},
                      {"attention.head_count_kv", p.n_head_kv, false},
                      {"attention.key_length", p.head_dim, false},
                      {"full_attention_interval", p.qsa_interval, false},
                      {"ssm.time_step_rank", p.gdn_v_heads, false},
                      {"ssm.group_count", p.gdn_k_heads, false},
                      {"attention.indexer.key_length", p.idx_head_dim, false},
                      {"attention.indexer.top_k", p.idx_top_k, false},
                      {"rope.dimension_count", p.n_rot, false},
                      {"hyper_connection.count", p.hc_streams, false},
                      {"hyper_connection.low_rank", p.hc_rank, false},
                      {"embedding_length_per_layer_input", p.ple_dim, false}};
    for (const K& k : keys)
        if (!check_key(*kv, p, k.key, k.want, k.required, err)) return false;
    return true;
}

int64_t layer_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    char* end = nullptr;
    const long l = std::strtol(name.c_str() + 4, &end, 10);
    return end != name.c_str() + 4 && *end == '.' ? l : -1;
}

// the width of a scale: fp32 unless meta.dense_i8.scale says fp16
bool dense_i8_scale_bytes(const core::Json* rec, uint64_t& scale_bytes, std::string& err) {
    scale_bytes = 4;
    if (const core::Json* sc = rec->get("scale")) {
        if (sc->is_string() && sc->s == "fp16") scale_bytes = 2;
        else if (!sc->is_string() || sc->s != "fp32") {
            err = "meta.dense_i8.scale is not fp32 or fp16";
            return false;
        }
    }
    return true;
}

// one tensor of meta.dense_i8: its record, its place in the profile's layers, its alignment and that codes and scales lie inside the section
bool read_i8_tensor(const std::string& name, const core::Json& e, const core::ModelFile::Section* sec, uint64_t scale_bytes, const PackProfile& p, DenseI8Tensor& t, uint64_t& scales_bytes, std::string& err) {
    const core::Json *off = e.get("offset"), *so = e.get("scales_offset"), *in = e.get("in"), *o = e.get("out");
    if (!nonneg(off) || !nonneg(so) || !nonneg(in) || !nonneg(o) || in->u64() == 0 || o->u64() == 0) {
        err = "dense_i8: " + name + " lacks its offset, scales_offset, in or out";
        return false;
    }
    t.name = name;
    t.layer = layer_of(name);
    t.in = in->u64();
    t.out = o->u64();
    t.codes = off->u64();
    t.scales = so->u64();
    if (t.layer >= p.n_layers) {
        err = "dense_i8: " + name + " is in layer " + std::to_string(t.layer) + ", the profile of " + p.name + " has " + std::to_string(p.n_layers) + " layers";
        return false;
    }
    if (t.codes % kI8Align != 0 || t.scales % kI8Align != 0) {
        err = "dense_i8: " + name + " starts at " + num(t.codes) + " with its scales at " + num(t.scales) + ", neither is a multiple of " + num(kI8Align);
        return false;
    }
    uint64_t codes_bytes = 0;
    if (!mul_ok(t.in, t.out, codes_bytes) || !mul_ok(t.out, scale_bytes, scales_bytes) || t.codes > sec->bytes || codes_bytes > sec->bytes - t.codes ||
        t.scales < t.codes + codes_bytes || t.scales > sec->bytes || scales_bytes > sec->bytes - t.scales) {
        err = "dense_i8: " + name + " (" + num(t.out) + " rows of " + num(t.in) + ", codes at " + num(t.codes) + ", scales at " + num(t.scales) +
              ") lies outside the section of " + num(sec->bytes) + " B (truncated or misrecorded)";
        return false;
    }
    return true;
}

bool read_dense_i8(const core::ModelFile& mf, const core::Json& meta, const PackProfile& p, std::vector<DenseI8Tensor>& out, std::string& err) {
    TensorSection ts;
    if (!find_tensor_section(mf, meta, "dense_i8", ts, err)) return false;
    if (ts.rec == nullptr) return true;
    uint64_t scale_bytes = 4;
    if (!dense_i8_scale_bytes(ts.rec, scale_bytes, err)) return false;
    struct Range { uint64_t lo, hi; size_t index; };   // the tensor's place in `out`, not a pointer into it (the vector grows)
    std::vector<Range> used;
    for (const auto& [name, e] : ts.tensors->members) {
        DenseI8Tensor t;
        uint64_t scales_bytes = 0;
        if (!read_i8_tensor(name, e, ts.sec, scale_bytes, p, t, scales_bytes, err)) return false;
        t.scale_bytes = scale_bytes;
        const size_t at = out.size();
        out.emplace_back(std::move(t));
        used.push_back({out[at].codes, out[at].scales + scales_bytes, at});
    }
    std::sort(used.begin(), used.end(), [](const Range& a, const Range& b) { return a.lo < b.lo; });
    for (size_t i = 1; i < used.size(); ++i)
        if (used[i].lo < used[i - 1].hi) {
            err = "dense_i8: " + out[used[i].index].name + " overlaps " + out[used[i - 1].index].name;
            return false;
        }
    return true;
}

bool read_hc_fp8(const core::ModelFile& mf, const core::Json& meta, std::vector<Fp8Matrix>& out, std::string& err) {
    TensorSection ts;
    if (!find_tensor_section(mf, meta, "hc_fp8", ts, err)) return false;
    if (ts.rec == nullptr) return true;
    for (const auto& [name, e] : ts.tensors->members) {
        const core::Json *rows = e.get("rows"), *cols = e.get("cols"), *codes = e.get("codes"), *scales = e.get("scales");
        uint64_t q = 0, s = 0;
        if (!nonneg(rows) || !nonneg(cols) || !nonneg(codes) || !nonneg(scales) || !mul_ok(rows->u64(), cols->u64(), q) || !mul_ok(rows->u64(), 2, s) ||
            codes->u64() > ts.sec->bytes || q > ts.sec->bytes - codes->u64() || scales->u64() > ts.sec->bytes || s > ts.sec->bytes - scales->u64()) {
            err = "hc_fp8: " + name + " lies outside the section of " + num(ts.sec->bytes) + " B (truncated or misrecorded)";
            return false;
        }
        out.push_back({name, rows->u64(), cols->u64(), codes->u64(), scales->u64()});
    }
    return true;
}

bool read_head_i8(const core::ModelFile& mf, const core::Json& meta, const PackProfile& p, bool& has, HeadI8& out, std::string& err) {
    const core::Json* rec = meta.get("head_i8");
    has = false;
    if (rec == nullptr) return true;
    const core::ModelFile::Section* sec = nullptr;
    const core::Json *in = rec->get("in"), *o = rec->get("out"), *so = rec->get("scales_offset");
    if (!nonneg(in) || !nonneg(o) || !nonneg(so)) {
        err = "meta.head_i8 lacks its in, out or scales_offset";
        return false;
    }
    if ((int64_t) in->u64() != p.n_embd) {
        err = "meta.head_i8.in = " + num(in->u64()) + ", the profile of " + p.name + " has a hidden size of " + std::to_string(p.n_embd);
        return false;
    }
    if ((int64_t) o->u64() != p.vocab) {
        err = "meta.head_i8.out = " + num(o->u64()) + ", the profile of " + p.name + " has a vocabulary of " + std::to_string(p.vocab);
        return false;
    }
    if (!section_holds(mf, "head_i8", rec, sec, err)) return false;
    uint64_t codes = 0, scales = 0;
    if (!mul_ok(in->u64(), o->u64(), codes) || !mul_ok(o->u64(), 4, scales) || so->u64() % kI8Align != 0 || so->u64() < codes || so->u64() > sec->bytes ||
        scales > sec->bytes - so->u64()) {
        err = "head_i8 is truncated or misrecorded: " + num(o->u64()) + " rows of " + num(in->u64()) + " with scales at " + num(so->u64()) +
              " in a section of " + num(sec->bytes) + " B";
        return false;
    }
    has = true;
    out = HeadI8{in->u64(), o->u64(), so->u64()};
    return true;
}

// one tensor of meta.tensors: its record checked (type, shape, stated bytes, alignment, inside its section) and its span
// the dimensions: each a size, none zero, the element count not overflowing
bool read_shape(const std::string& name, const core::Json* shape, SourceTensor& st, uint64_t& elems, std::string& err) {
    elems = 1;
    for (const core::Json& dim : shape->items) {
        if (!nonneg(&dim) || dim.u64() == 0 || !mul_ok(elems, dim.u64(), elems)) {
            err = "tensor " + name + " has a zero, negative or overflowing dimension";
            return false;
        }
        st.shape.push_back(dim.u64());
    }
    return true;
}

// the tensor's bytes: what its type makes of its shape (whole blocks a row), and what the record says when it says
bool size_source_tensor(const std::string& name, const core::Json& t, SourceTensor& st, uint64_t elems, std::string& err) {
    uint64_t stated = 0;
    const bool has_stated = t.get("bytes") != nullptr;
    if (has_stated) {
        if (!nonneg(t.get("bytes"))) {
            err = "tensor " + name + " has a bytes that is not a size";
            return false;
        }
        stated = t.get("bytes")->u64();
    }
    if (const TypeSize* ts = type_size(st.type_id)) {
        if (st.shape[0] % ts->block != 0) {
            err = "tensor " + name + ": a row of " + num(st.shape[0]) + " values is not whole blocks of " + num(ts->block);
            return false;
        }
        if (!mul_ok(elems / ts->block, ts->bytes, st.bytes)) {
            err = "tensor " + name + " (" + ts->name + ") has a shape whose bytes overflow";
            return false;
        }
        if (has_stated && stated != st.bytes) {
            err = "tensor " + name + " (" + ts->name + ") is " + num(stated) + " B in the record, its shape makes " + num(st.bytes);
            return false;
        }
    } else {
        st.bytes = stated;
    }
    return true;
}

bool read_source_tensor(const core::ModelFile& mf, const core::ModelFile::Section* gg, const std::string& name, const core::Json& t, SourceTensor& st, std::string& err) {
    const core::Json *type_id = t.get("type_id"), *shape = t.get("shape"), *off = t.get("offset");
    if (!nonneg(type_id) || type_id->u64() > std::numeric_limits<uint32_t>::max() || shape == nullptr || !shape->is_array() || shape->items.empty() ||
        shape->items.size() > 4 || shape->count != shape->items.size() || !nonneg(off)) {
        err = "meta.tensors['" + name + "'] is malformed";
        return false;
    }
    const core::ModelFile::Section* sec = gg;
    if (const core::Json* sn = t.get("section"); sn != nullptr && sn->is_string()) sec = mf.find(sn->s);
    if (sec == nullptr) {
        err = "tensor " + name + " names a section the pack does not have";
        return false;
    }
    st.name = name;
    st.type_id = (uint32_t) type_id->u64();
    uint64_t elems = 1;
    if (!read_shape(name, shape, st, elems, err)) return false;
    if (!size_source_tensor(name, t, st, elems, err)) return false;
    if (off->u64() % core::kTensorAlign != 0) {
        err = "tensor " + name + " starts at " + num(off->u64()) + " in its section, not a multiple of " + num(core::kTensorAlign);
        return false;
    }
    if (off->u64() > sec->bytes || st.bytes > sec->bytes - off->u64()) {
        err = "tensor " + name + " runs past the end of its section (truncated): it needs " + num(off->u64() + st.bytes) + " B of " + num(sec->bytes);
        return false;
    }
    st.span = span_of(*sec, off->u64(), st.bytes);
    return true;
}

// the n-gram table's tensor: rows of the profile's width, in a type the reader takes
bool note_ple_tensor(const SourceTensor& st, const PackProfile& p, bool& has_ple, PleTable& ple, std::string& err) {
    const TypeSize* ts = type_size(st.type_id);
    if (st.shape.size() != 2 || (int64_t) st.shape[0] != p.ple_dim) {
        err = "per_layer_token_embd.weight has rows of " + num(st.shape[0]) + " values, the profile of " + p.name + " has " + std::to_string(p.ple_dim);
        return false;
    }
    if (ts == nullptr || (st.type_id != kTypeIq4Nl && st.type_id != kTypeQ8 && st.type_id != kTypeBf16)) {
        err = "per_layer_token_embd.weight is type " + num(st.type_id) + ", this reader takes IQ4_NL (20), Q8_0 (8) or BF16 (30) rows";
        return false;
    }
    has_ple = true;
    ple.span = st.span;
    ple.rows = st.shape[1];
    ple.dim = st.shape[0];
    ple.row_bytes = st.shape[0] / ts->block * ts->bytes;
    ple.type_id = st.type_id;
    return true;
}

bool read_tensors(const core::ModelFile& mf, const core::Json& meta, const PackProfile& p, std::vector<SourceTensor>& out, bool& has_ple,
                  PleTable& ple, std::string& err) {
    has_ple = false;
    const core::Json* tensors = meta.get("tensors");
    if (tensors == nullptr) return true;
    if (!tensors->is_object()) {
        err = "meta.tensors is not an object";
        return false;
    }
    const core::ModelFile::Section* gg = mf.find("gguf");
    for (const auto& [name, t] : tensors->members) {
        SourceTensor st;
        if (!read_source_tensor(mf, gg, name, t, st, err)) return false;
        if (name == "per_layer_token_embd.weight" && !note_ple_tensor(st, p, has_ple, ple, err)) return false;
        out.push_back(std::move(st));
    }
    return true;
}

// one row of the dense index: the tensor, inside the pool, with the bytes its shape and form make
bool read_dense_row(const std::string& line, const core::ModelFile::Section& pool, std::vector<DenseEntry>& out, std::string& err) {
    char name[256];
    int file = 0, kind = 0;
    unsigned long long src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    long long ne0 = 0, ne1 = 0;
    if (std::sscanf(line.c_str(), "%255s %d %d %llu %llu %llu %llu %lld %lld", name, &file, &kind, &src_off, &src_bytes, &dst_off, &dst_bytes, &ne0, &ne1) != 9 || ne0 <= 0 ||
        ne1 < 0 || kind < 0 || kind > 5) {
        err = "a malformed row of the dense index: " + line;
        return false;
    }
    if (file != 0) {
        err = "dense tensor " + std::string(name) + " is in file " + std::to_string(file) + " of the dense index; this reader has the pool alone (0)";
        return false;
    }
    DenseEntry e;
    e.name = name;
    e.kind = kind;
    e.ne0 = ne0;
    e.ne1 = ne1;
    if (src_off > pool.bytes || src_bytes > pool.bytes - src_off) {
        err = "dense tensor " + e.name + " (" + num(src_bytes) + " B at " + num(src_off) + ") lies outside the dense section of " + num(pool.bytes) + " B (truncated)";
        return false;
    }
    uint64_t elems = 0, want = 0;
    if (!mul_ok((uint64_t) ne0, (uint64_t) (ne1 > 0 ? ne1 : 1), elems) || !mul_ok(elems, kind >= 4 ? 2 : 4, want)) {
        err = "dense tensor " + e.name + " has a shape whose bytes overflow";
        return false;
    }
    if (kind == 0) want = src_bytes;
    if (src_bytes != want) {
        err = "dense tensor " + e.name + " is " + num(src_bytes) + " B in the index, its shape and form (" + std::to_string(kind) + ") make " + num(want);
        return false;
    }
    e.span = PackSpan{pool.path, pool.offset + src_off, src_bytes};
    out.push_back(std::move(e));
    return true;
}

// dense.index v3: "name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 ..." a row (the first nine fields; the rest describe quantised planes this reader does not take)
bool read_dense_index(const core::ModelFile& mf, std::vector<DenseEntry>& out, std::string& err) {
    const core::ModelFile::Section *pool = mf.find("dense"), *idx = mf.find("dense.index");
    if (idx == nullptr) return true;
    if (pool == nullptr) {
        err = "the pack has a dense.index and no dense section";
        return false;
    }
    std::vector<uint8_t> text;
    if (!mf.read("dense.index", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    bool header = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (line.rfind("# dense index v", 0) == 0) {
                header = true;
                const int v = std::atoi(line.c_str() + 15);
                if (v != 3) {
                    err = "the dense index is v" + std::to_string(v) + "; this reader takes v3";
                    return false;
                }
            }
            continue;
        }
        if (!header) {
            err = "the dense index has no '# dense index vN' header";
            return false;
        }
        if (!read_dense_row(line, *pool, out, err)) return false;
    }
    return true;
}

}  // namespace

uint64_t ExpertTable::blob_offset(int64_t layer, int64_t expert) const {
    const size_t l = (size_t) layer;
    return layer_offset[l] + (per_expert(layer) ? expert_off[l][(size_t) expert] : (uint64_t) expert * slot_bytes[l]);
}
uint64_t ExpertTable::blob_size(int64_t layer, int64_t expert) const {
    return per_expert(layer) ? expert_bytes[(size_t) layer][(size_t) expert] : slot_bytes[(size_t) layer];
}
int ExpertTable::blob_gu_type(int64_t layer, int64_t expert) const {
    return per_expert(layer) ? expert_gu_type[(size_t) layer][(size_t) expert] : gu_type[(size_t) layer];
}

const PackSection* Pack::section(const std::string& name) const {
    for (const PackSection& s : sections)
        if (s.name == name) return &s;
    return nullptr;
}
const DenseEntry* Pack::dense_entry(const std::string& name) const {
    for (const DenseEntry& e : dense)
        if (e.name == name) return &e;
    return nullptr;
}
const SourceTensor* Pack::tensor(const std::string& name) const {
    for (const SourceTensor& t : tensors)
        if (t.name == name) return &t;
    return nullptr;
}

bool known_expert_blob_bytes(int type, int64_t n_embd, int64_t ff, uint64_t& bytes) {
    if (n_embd <= 0 || ff <= 0) return false;
    const uint64_t cells = (uint64_t) n_embd * (uint64_t) ff;
    if (type == kNvfp4 && n_embd % 64 == 0 && ff % 64 == 0) {
        bytes = 3 * (cells / 64 * 36) + 16;   // three matrices at 36 B per 64 values, then three f32 scales and a zero
        return true;
    }
    if (type == kMxfp8 && n_embd % 32 == 0 && ff % 32 == 0) {
        bytes = 3 * (cells / 32 * 33);        // a UE8M0 scale and 32 E4M3 codes per 32 values, no tail
        return true;
    }
    if (backend::stq_type_read(type) && n_embd % 128 == 0 && ff % 128 == 0) {
        // STQ-Trellis PAIR1 at the halfword count n = 24 + 2 (type - 192): three pair-major trellises of n_in * n_out * n / 128 bytes, then six fp16 vectors
        const uint64_t n = (uint64_t) backend::stq_type_rate(type);
        bytes = 3 * (cells * n / 128) + 6 * ((uint64_t) n_embd + (uint64_t) ff);
        return true;
    }
    return false;
}

namespace {

struct ELine { int64_t layer, expert; int gu, d, up; uint64_t blob; };

// the "# experts vN" line: the version this reader takes, and the profile's n_expert when the line says it
bool read_layout_header(const std::string& line, const PackProfile& p, ExpertTable& t, std::string& err) {
    static const char kHeader[] = "# experts v";
    t.version = std::atoi(line.c_str() + sizeof kHeader - 1);
    if (t.version > 8) {
        err = "the expert layout is v" + std::to_string(t.version) + "; this reader takes v6 to v8 (a newer converter wrote the pack)";
        return false;
    }
    if (t.version < 6) {
        err = "the expert layout is v" + std::to_string(t.version) + "; this reader takes v6 to v8 (v6 added the scale tail of the 4-bit blobs)";
        return false;
    }
    if (const size_t at = line.find("(n_expert "); at != std::string::npos) {
        const long long n = std::atoll(line.c_str() + at + 10);
        if (n != p.n_expert) {
            err = "the expert layout says n_expert " + std::to_string(n) + ", the profile of " + p.name + " has " + std::to_string(p.n_expert);
            return false;
        }
    }
    return true;
}

// a per-expert line (v8): its layer, expert, three types and its blob size
bool read_expert_line(const std::string& line, const PackProfile& p, const ExpertTable& t, std::vector<ELine>& elines, std::string& err) {
    std::istringstream ss(line);
    if (t.version < 8) {
        err = "a per-expert line in a v" + std::to_string(t.version) + " layout: per-expert types and sizes start at v8: " + line;
        return false;
    }
    char tag = 0;
    long long l = -1, e = -1, gt = -1, dt = -1, ut = -1;
    unsigned long long blob = 0;
    if (!(ss >> tag >> l >> e >> gt >> dt >> ut >> blob) || tag != 'e' || l < 0 || l >= p.n_layers || e < 0 || e >= p.n_expert ||
        gt != (int) gt || dt != (int) dt || ut != (int) ut) {
        err = "a malformed or out-of-range per-expert line: " + line;
        return false;
    }
    elines.push_back({l, e, (int) gt, (int) dt, (int) ut, blob});
    return true;
}

// a layer line: its offset, slot size and types
bool read_layer_line(const std::string& line, const PackProfile& p, ExpertTable& t, std::string& err) {
    std::istringstream ss(line);
    long long l = -1, gt = -1, dt = -1, ut = -1;
    unsigned long long off = 0, blob = 0;
    if (!(ss >> l >> gt >> dt >> off >> blob) || l < 0 || l >= p.n_layers || (t.version >= 7 && !(ss >> ut))) {
        err = "a malformed or out-of-range layer line: " + line;
        return false;
    }
    if (t.version < 7) ut = gt;
    if (gt != (int) gt || dt != (int) dt || ut != (int) ut) {
        err = "a type id out of range: " + line;
        return false;
    }
    if (t.layer_offset[(size_t) l] != ~0ull) {
        err = "duplicate layer " + std::to_string(l);
        return false;
    }
    t.layer_offset[(size_t) l] = off;
    t.slot_bytes[(size_t) l] = blob;
    t.gu_type[(size_t) l] = (int) gt;
    t.d_type[(size_t) l] = (int) dt;
    t.up_type[(size_t) l] = (int) ut;
    return true;
}

// every line of the layout: the header, then a line a layer (and a line an expert from v8)
bool read_layout_lines(const std::string& text, const PackProfile& p, ExpertTable& t, std::vector<ELine>& elines, std::string& err) {
    std::istringstream in(text);
    std::string line;
    bool header = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            static const char kHeader[] = "# experts v";
            if (line.compare(0, sizeof kHeader - 1, kHeader) != 0) continue;
            header = true;
            if (!read_layout_header(line, p, t, err)) return false;
            continue;
        }
        if (!header) {
            err = "the expert layout has no '# experts vN' header before its first line";
            return false;
        }
        if (line.size() > 1 && line[0] == 'e' && (line[1] == ' ' || line[1] == '\t')) {
            if (!read_expert_line(line, p, t, elines, err)) return false;
            continue;
        }
        if (!read_layer_line(line, p, t, err)) return false;
    }
    if (!header) {
        err = "the expert layout has no '# experts vN' header";
        return false;
    }
    return true;
}

// a layer with per-expert lines: each expert once, its blob the size its type makes, none past the slot, the offsets one after another, the slot the widest
bool read_layer_experts(size_t l, const std::vector<ELine>& elines, const PackProfile& p, ExpertTable& t, std::string& err) {
    const size_t ne = (size_t) p.n_expert;
    uint64_t want = 0;
    std::vector<uint64_t> off(ne, 0), size(ne, 0);
    std::vector<int> gu(ne, 0), d(ne, 0), up(ne, 0);
    std::vector<uint8_t> seen(ne, 0);
    uint64_t widest = 0;
    for (const ELine& x : elines) {
        if (x.layer != (int64_t) l) continue;
        const size_t e = (size_t) x.expert;
        if (seen[e]) {
            err = "duplicate expert " + std::to_string(x.expert) + " in layer " + std::to_string(l);
            return false;
        }
        seen[e] = 1;
        if (x.gu == x.d && x.gu == x.up && known_expert_blob_bytes(x.gu, p.n_embd, p.ff, want) && want != x.blob) {
            err = "layer " + std::to_string(l) + " expert " + std::to_string(x.expert) + " is " + num(x.blob) + " B but type " + std::to_string(x.gu) + " makes " + num(want);
            return false;
        }
        if (x.blob > t.slot_bytes[l]) {
            err = "layer " + std::to_string(l) + " expert " + std::to_string(x.expert) + " is " + num(x.blob) + " B, past its " + num(t.slot_bytes[l]) + " B slot";
            return false;
        }
        size[e] = x.blob;
        gu[e] = x.gu;
        d[e] = x.d;
        up[e] = x.up;
        widest = std::max<uint64_t>(widest, x.blob);
    }
    uint64_t sum = 0;
    for (size_t e = 0; e < ne; ++e) {
        if (!seen[e]) {
            err = "layer " + std::to_string(l) + " has no line for expert " + std::to_string(e);
            return false;
        }
        off[e] = sum;
        if (size[e] > std::numeric_limits<uint64_t>::max() - sum) {
            err = "layer " + std::to_string(l) + " size overflows";
            return false;
        }
        sum += size[e];
    }
    if (widest != t.slot_bytes[l]) {
        err = "layer " + std::to_string(l) + " slot is " + num(t.slot_bytes[l]) + " B but its widest expert is " + num(widest) + " B";
        return false;
    }
    t.expert_off[l] = std::move(off);
    t.expert_bytes[l] = std::move(size);
    t.expert_gu_type[l] = std::move(gu);
    t.expert_d_type[l] = std::move(d);
    t.expert_up_type[l] = std::move(up);
    return true;
}

// the layers one after another from the start, no size overflowing, the whole inside the section
bool check_layers_contiguous(const ExpertTable& t, const PackProfile& p, const std::vector<uint8_t>& has_e, uint64_t section_bytes, uint64_t& total, std::string& err) {
    const size_t nl = (size_t) p.n_layers, ne = (size_t) p.n_expert;
    uint64_t at = 0;
    for (size_t l = 0; l < nl; ++l) {
        if (t.layer_offset[l] != at) {
            err = "layer " + std::to_string(l) + " is not contiguous: it starts at " + num(t.layer_offset[l]) + ", the layers before it end at " + num(at);
            return false;
        }
        uint64_t n = 0;
        if (has_e[l]) {
            for (uint64_t b : t.expert_bytes[l]) n += b;
        } else if (!mul_ok(t.slot_bytes[l], ne, n)) {
            err = "layer " + std::to_string(l) + " size overflows";
            return false;
        }
        if (n > std::numeric_limits<uint64_t>::max() - at) {
            err = "the layout's total size overflows";
            return false;
        }
        at += n;
    }
    total = at;
    if (at > section_bytes) {
        err = "the experts section is truncated: the layout needs " + num(at) + " B, the section holds " + num(section_bytes);
        return false;
    }
    return true;
}

}  // namespace

bool parse_expert_layout(const std::string& text, const PackProfile& p, uint64_t section_bytes, ExpertTable& out, std::string& err) {
    if (text.empty()) {
        err = "the expert layout is empty";
        return false;
    }
    ExpertTable t;
    t.n_layers = p.n_layers;
    t.n_expert = p.n_expert;
    const size_t nl = (size_t) p.n_layers;
    t.layer_offset.assign(nl, ~0ull);
    t.slot_bytes.assign(nl, 0);
    t.gu_type.assign(nl, 0);
    t.d_type.assign(nl, 0);
    t.up_type.assign(nl, 0);
    std::vector<ELine> elines;
    if (!read_layout_lines(text, p, t, elines, err)) return false;
    if (!elines.empty()) {
        t.expert_off.resize(nl);
        t.expert_bytes.resize(nl);
        t.expert_gu_type.resize(nl);
        t.expert_d_type.resize(nl);
        t.expert_up_type.resize(nl);
    }
    std::vector<uint8_t> has_e(nl, 0);
    for (const ELine& x : elines) has_e[(size_t) x.layer] = 1;
    for (size_t l = 0; l < nl; ++l) {
        if (t.layer_offset[l] == ~0ull) {
            err = "layer " + std::to_string(l) + " has no line in the expert layout";
            return false;
        }
        uint64_t want = 0;
        if (!has_e[l]) {
            if (t.gu_type[l] == t.d_type[l] && t.gu_type[l] == t.up_type[l] && known_expert_blob_bytes(t.gu_type[l], p.n_embd, p.ff, want) && want != t.slot_bytes[l]) {
                err = "layer " + std::to_string(l) + " blob is " + num(t.slot_bytes[l]) + " B but type " + std::to_string(t.gu_type[l]) + " makes " + num(want);
                return false;
            }
            continue;
        }
        if (!read_layer_experts(l, elines, p, t, err)) return false;
    }
    if (!check_layers_contiguous(t, p, has_e, section_bytes, t.total, err)) return false;
    out = std::move(t);
    return true;
}

bool parse_ple_consts(const core::Json& meta, const PackProfile& p, PleConsts& out, std::string& err) {
    const core::Json* kv = meta.get("gguf_kv");
    if (kv == nullptr || !kv->is_object()) {
        err = "the pack's metadata has no gguf_kv";
        return false;
    }
    PleConsts c;
    c.eos = (int32_t) p.ple_eos;
    const auto array = [&](const char* name, size_t want, uint64_t* into) {
        const std::string key = std::string(p.arch) + ".ple." + name;
        const core::Json* v = kv->get(key);
        if (v == nullptr || !v->is_array()) {
            err = "the pack has an n-gram table but its metadata has no " + key + " (the hash needs " + std::to_string(want) + " values)";
            return false;
        }
        if (v->count != want || v->items.size() != want) {
            err = key + " has " + num(v->count) + " values, the hash takes " + std::to_string(want);
            return false;
        }
        for (size_t i = 0; i < want; ++i) {
            if (!nonneg(&v->items[i])) {
                err = key + " holds a value that is not an unsigned integer";
                return false;
            }
            into[i] = v->items[i].u64();
        }
        return true;
    };
    if (!array("layer_multipliers", kPleNgram, c.mult) || !array("head_vocab_sizes", kPleHeads, c.vocab) || !array("head_offsets", kPleHeads, c.offset)) return false;
    for (int h = 0; h < kPleHeads; ++h)
        if (c.vocab[h] == 0) {
            err = std::string(p.arch) + ".ple.head_vocab_sizes has a zero (the hash divides by it)";
            return false;
        }
    if (const core::Json* e = kv->get(std::string(p.arch) + ".ple.eos_token_id"); e != nullptr && nonneg(e) && e->u64() <= 0x7fffffffu) c.eos = (int32_t) e->u64();
    out = c;
    return true;
}

bool read_span(const PackSpan& span, uint64_t offset, uint64_t bytes, std::vector<uint8_t>& out, std::string& err) {
    if (offset > span.bytes || bytes > span.bytes - offset) {
        err = "a read of " + num(bytes) + " B at " + num(offset) + " runs past the span of " + num(span.bytes) + " B";
        return false;
    }
    std::vector<uint8_t> tmp((size_t) bytes);
    const core::FileRange r(span.path, span.offset, span.bytes);
    if (bytes != 0 && !core::read_range_at(r, offset, tmp.data(), bytes, err)) return false;
    out = std::move(tmp);
    return true;
}

bool read_pack(const std::string& path, const PackProfile& p, Pack& out, std::string& err) {
    core::ModelFile mf;
    if (!mf.open(path, err, true) || !mf.load_meta(err)) return false;
    const core::Json& meta = mf.meta();
    Pack pack;
    pack.path = path;
    pack.profile = &p;
    if (!read_geometry(meta, p, err)) return false;
    for (const core::ModelFile::Section& s : mf.sections()) pack.sections.push_back({s.name, PackSpan{s.path, s.offset, s.bytes}});
    const core::ModelFile::Section *ex = mf.find("experts"), *lay = mf.find("experts.layout");
    if (ex == nullptr || lay == nullptr) {
        err = std::string("the pack has no ") + (ex == nullptr ? "experts" : "experts.layout") + " section";
        return false;
    }
    std::vector<uint8_t> text;
    if (!mf.read("experts.layout", text, err)) return false;
    if (!parse_expert_layout(std::string(text.begin(), text.end()), p, ex->bytes, pack.experts, err)) return false;
    if (!read_dense_i8(mf, meta, p, pack.dense_i8, err) || !read_hc_fp8(mf, meta, pack.hc_fp8, err) ||
        !read_head_i8(mf, meta, p, pack.has_head_i8, pack.head_i8, err) ||
        !read_tensors(mf, meta, p, pack.tensors, pack.has_ple, pack.ple, err) || !read_dense_index(mf, pack.dense, err))
        return false;
    if (pack.has_ple && !parse_ple_consts(meta, p, pack.ple_consts, err)) return false;
    out = std::move(pack);
    return true;
}

}  // namespace basalt::offload
