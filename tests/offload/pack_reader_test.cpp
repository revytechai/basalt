// tests/offload/pack_reader_test.cpp - the pack reader of the offload layer on a synthetic pack the test writes, with every
// section the first model uses: the experts and their layout (v8, per-expert types and sizes), the int8 dense projections, the
// hyper-connection FP8 rows, the int8 head, the source tensors (BF16, F32, F16) and the n-gram table. Then the refusals: a wrong
// shape names both numbers, a truncated or misaligned section is refused, and a reader that ignores the layout version cannot pass.
// No device, no model. argv[1]: the repo's data/profiles folder (the shipped routing profile is read with the offload reader).
#include "synthetic_pack.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/offload/pack_profile.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/offload/pack_reader.hpp"
#include "basalt/offload/layer_bundle.hpp"
#include "basalt/offload/profile.hpp"
#ifdef BASALT_TEST_ENGINE_LAYOUT
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt;
using offload::Pack;
using offload::PackProfile;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define CHECK_MSG(c, ...)                                                    \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); \
            std::fprintf(stderr, __VA_ARGS__);                               \
            std::fprintf(stderr, "\n");                                      \
            ++g_fail;                                                        \
        }                                                                    \
    } while (0)


using namespace synth;

// ---- every section read
// the experts' table: versions, per-expert sizes, offsets and types (layer 0 alternates NVFP4 and MXFP8)
static void check_expert_table(const Pack& pack) {
    const offload::ExpertTable& x = pack.experts;
    CHECK(x.version == 8 && x.n_layers == 2 && x.n_expert == 8);
    CHECK(x.per_expert(0) && !x.per_expert(1));
    // layer 0 alternates NVFP4 and MXFP8: the blobs are not a stride of the slot
    CHECK(x.slot_bytes[0] == kMx && x.slot_bytes[1] == kNv);
    CHECK(x.blob_size(0, 0) == kNv && x.blob_size(0, 1) == kMx && x.blob_size(0, 7) == kMx);
    CHECK(x.blob_offset(0, 0) == 0 && x.blob_offset(0, 1) == kNv && x.blob_offset(0, 2) == kNv + kMx);
    CHECK(x.blob_offset(0, 3) == 2 * kNv + kMx);
    CHECK(x.blob_gu_type(0, 0) == 40 && x.blob_gu_type(0, 1) == 46 && x.blob_gu_type(1, 5) == 40);
    CHECK(x.blob_offset(1, 3) == 4 * (kNv + kMx) + 3 * kNv);
    CHECK(x.total == 4 * (kNv + kMx) + 8 * kNv);
}

// the int8 projections, the hyper-connection matrices and the head
static void check_dense_sections(const Pack& pack) {
    CHECK(pack.dense_i8.size() == 2 && pack.dense_i8[0].name == "blk.0.attn_q.weight" && pack.dense_i8[0].layer == 0 &&
          pack.dense_i8[0].in == 128 && pack.dense_i8[0].out == 64 && pack.dense_i8[0].scales == 8192 &&
          pack.dense_i8[1].layer == 1 && pack.dense_i8[1].codes == 8448 && pack.dense_i8[1].scales == 10496);
    CHECK(pack.hc_fp8.size() == 2 && pack.hc_fp8[0].rows == 16 && pack.hc_fp8[0].cols == 512 && pack.hc_fp8[1].scales == 16640);
    CHECK(pack.has_head_i8 && pack.head_i8.in == 512 && pack.head_i8.out == 256 && pack.head_i8.scales == 131072);
}

// the source tensors by name and type, and the n-gram table
static void check_source_tensors(const Pack& pack) {
    const offload::SourceTensor* bf = pack.tensor("blk.0.ffn_gate_inp.weight");
    const offload::SourceTensor* f32 = pack.tensor("blk.0.attn_norm.weight");
    const offload::SourceTensor* f16 = pack.tensor("blk.0.ssm_a");
    CHECK(bf && bf->type_id == 30 && bf->bytes == 512 * 8 * 2);
    CHECK(f32 && f32->type_id == 0 && f32->bytes == 2048);
    CHECK(f16 && f16->type_id == 1 && f16->bytes == 64);
    const offload::PackSection* gg = pack.section("gguf");
    CHECK(gg && f32->span.offset == gg->span.offset + 4096 && f32->span.path == pack.path);
    CHECK(pack.has_ple && pack.ple.dim == 32 && pack.ple.rows == 1000 && pack.ple.row_bytes == 18 && pack.ple.type_id == 20 &&
          pack.ple.span.bytes == 18000 && pack.ple.span.offset == gg->span.offset + 16384);
}

// a pack of the spec is refused, and the reason names every one of the words
static void check_refused(const TempDir& d, const Spec& spec, std::initializer_list<const char*> words) {
    Pack pack;
    std::string err;
    CHECK(!open_spec(d.path, spec, kTiny, pack, err));
    for (const char* w : words) CHECK(has(err, w));
}

static void case_every_section_is_read(const TempDir& d) {
    Pack pack;
    std::string err;
    const bool ok = open_spec(d.path, Spec{}, kTiny, pack, err);
    if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
    CHECK(ok);
    CHECK(pack.sections.size() == 7 && pack.section("experts.layout") != nullptr && pack.section("nope") == nullptr);
    check_expert_table(pack);
    check_dense_sections(pack);
    check_source_tensors(pack);
}

// ---- a pack of the same bytes under the Qwen4-35B-A3B table is refused with both numbers
static void case_a_pack_of_the_same(const TempDir& d) {
    Pack pack;
    std::string err;
    CHECK(!open_spec(d.path, Spec{}, offload::kQwen4A3b, pack, err));
    CHECK(has(err, "qwen4exp.block_count") && has(err, "2") && has(err, "40"));
    Spec wide;
    wide.embd = 640;
    check_refused(d, wide, {"embedding_length", "640", "512"});
    Spec layers;
    layers.block_count = 3;
    check_refused(d, layers, {"block_count", "3", "2"});
    Spec arch;
    arch.arch = "other";
    check_refused(d, arch, {"other", "qwen4exp"});
    Spec ple;
    ple.ple_dim = 64;
    check_refused(d, ple, {"64", "32"});
    Spec head;
    head.vocab = 512;
    check_refused(d, head, {"head_i8", "512", "256"});
    CHECK(pack.sections.empty() && !pack.has_head_i8);   // a refused open leaves nothing half read
}

// ---- truncated and misaligned sections
static void case_truncated_and_misaligned_sections(const TempDir& d) {
    Pack pack;
    std::string err;
    Spec cut;
    cut.experts_cut = 100;
    check_refused(d, cut, {"experts", "truncated"});
    Spec mis;
    mis.dense_scales_at = 8200;
    check_refused(d, mis, {"blk.0.attn_q.weight", "256"});
    Spec dcut;
    dcut.dense_section_cut = 1024;
    check_refused(d, dcut, {"dense_i8", "truncated"});
    Spec hcut;
    hcut.head_section_cut = 4;
    check_refused(d, hcut, {"head_i8", "truncated"});
    Spec hc;
    hc.hc_codes_past = 512;
    check_refused(d, hc, {"blk.1.hc_attn_down.weight"});
    Spec tm;
    tm.tensor_offset = 4100;
    check_refused(d, tm, {"blk.0.attn_norm.weight", "4096"});
    // the file itself cut short: the container says so
    const std::string trunc = write_pack(d.path / "t.basalt", sections(Spec{}), 1000);
    CHECK(!offload::read_pack(trunc, kTiny, pack, err) && has(err, "truncated"));
    CHECK(!offload::read_pack((d.path / "missing.basalt").string(), kTiny, pack, err));
    // a missing section
    std::vector<Sec> no_head = sections(Spec{});
    no_head.erase(no_head.begin() + 5);
    CHECK(!offload::read_pack(write_pack(d.path / "n.basalt", no_head), kTiny, pack, err));
    CHECK(has(err, "head_i8") && has(err, "no section"));
}

// ---- the layout version is read: the same text under another version is a different layout or a refusal
static void case_the_layout_version_is_read(const TempDir& d) {
    Pack pack;
    std::string err;
    // the falsifier: a reader that ignored the version would stride a v8 layer by its slot. This pack's layer 0 is mixed, so a
    // stride reading puts expert 1 at one slot, not at the NVFP4 blob that precedes it
    std::string ok_err;
    CHECK(open_spec(d.path, Spec{}, kTiny, pack, ok_err));
    CHECK(pack.experts.blob_offset(0, 1) != 1 * pack.experts.slot_bytes[0]);
    CHECK(pack.experts.blob_size(0, 0) != pack.experts.slot_bytes[0]);
    Spec v7;
    v7.layout_header = "# experts v7: layer gu_type d_type offset max_blob_bytes up_type (n_expert 8, total ";
    check_refused(d, v7, {"v7", "per-expert"});
    Spec v9;
    v9.layout_header = "# experts v9: layer gu_type d_type offset max_blob_bytes up_type (n_expert 8, total ";
    check_refused(d, v9, {"v9", "8"});
    Spec v5;
    v5.layout_header = "# experts v5: layer gu_type d_type offset max_blob_bytes up_type (n_expert 8, total ";
    check_refused(d, v5, {"v5"});
    // a uniform v7 layout (no per-expert lines) is valid and reads as strides
    Spec uni;
    uni.mixed_layer0 = false;
    uni.layout_header = "# experts v7: layer gu_type d_type offset max_blob_bytes up_type (n_expert 8, total ";
    CHECK(open_spec(d.path, uni, kTiny, pack, err));
    CHECK(!pack.experts.per_expert(0) && pack.experts.blob_offset(0, 3) == 3 * kNv && pack.experts.version == 7);
}

// ---- layout text refusals, on the parser alone
static void case_layout_text_refusals() {
    offload::ExpertTable t;
    std::string err;
    uint64_t total = 0;
    const std::string good = layout_text(Spec{}, total);
    CHECK(offload::parse_expert_layout(good, kTiny, total, t, err));
    CHECK(!offload::parse_expert_layout(good, kTiny, total - 1, t, err) && has(err, "truncated") && has(err, std::to_string(total).c_str()));
    std::string bad_size = good;
    bad_size.replace(bad_size.find("e 0 0 40 40 40 " + std::to_string(kNv)), 15 + std::to_string(kNv).size(),
                     "e 0 0 40 40 40 " + std::to_string(kNv + 8));
    CHECK(!offload::parse_expert_layout(bad_size, kTiny, total, t, err) && has(err, std::to_string(kNv + 8).c_str()) &&
          has(err, std::to_string(kNv).c_str()));
    std::string wrong_experts = good;
    wrong_experts.replace(wrong_experts.find("n_expert 8"), 10, "n_expert 9");
    CHECK(!offload::parse_expert_layout(wrong_experts, kTiny, total, t, err) && has(err, "9") && has(err, "8"));
    std::string dup = good + "e 0 0 40 40 40 " + std::to_string(kNv) + "\n";
    CHECK(!offload::parse_expert_layout(dup, kTiny, total + kNv, t, err) && has(err, "duplicate"));
    std::string gap = good;
    gap.replace(gap.find("\n1 40 40 ") + 9, std::to_string(total - 8 * kNv).size(), std::to_string(total - 8 * kNv + 4096));
    CHECK(!offload::parse_expert_layout(gap, kTiny, total + 8192, t, err) && has(err, "layer 1"));
    CHECK(!offload::parse_expert_layout("", kTiny, 0, t, err));
    uint64_t b = 0;
    CHECK(offload::known_expert_blob_bytes(40, 2048, 512, b) && b == 1769472 + 16);
    CHECK(offload::known_expert_blob_bytes(46, 2048, 512, b) && b == 3244032);
    CHECK(!offload::known_expert_blob_bytes(164, 2048, 512, b));
}

// ---- the table against the engine's own constants (plain constexpr headers), and the shipped routing profile
// the shipped routing profile parses under the profile's geometry and is refused under another
static void check_shipped_profile(const offload::PackProfile& p, int argc, char** argv) {
    if (argc > 1) {
        std::ifstream in(std::string(argv[1]) + "/" + p.profile_file, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        offload::Profile prof;
        std::string err;
        CHECK(!bytes.empty() && offload::parse_profile(bytes.data(), bytes.size(), p.n_layers, p.n_expert, prof, err));
        CHECK(!prof.ranked.empty());
        // the same bytes under another geometry are refused
        CHECK(!offload::parse_profile(bytes.data(), bytes.size(), 48, 512, prof, err));
    } else {
        std::fprintf(stderr, "FAIL: no data/profiles folder given\n");
        ++g_fail;
    }
}

// the table against the engine's shape constants (plain constexpr headers)
static void check_table_against_shape(const offload::PackProfile& p) {
    const models::qwen4exp::Shape& s = models::qwen4exp::kA3b;
    CHECK(p.n_embd == s.embd && p.heads == s.heads && p.gdn_v_heads == s.gdn_v && p.idx_head_dim == s.idx_dim && p.ff == s.ff &&
          p.hc_rank == s.lr);
    CHECK(p.gdn_conv_channels() == s.conv() && p.gdn_value_dim() == s.value() && p.gdn_value_dim() == p.heads * p.head_dim);
}

// the table against the engine's model geometry, and the counts the model states
static void check_table_against_geometry(const offload::PackProfile& p) {
    const core::ModelGeometry g;
    CHECK(p.qsa_interval == g.qsa_interval && p.gdn_head_dim == g.ssm_state_size && p.gdn_k_heads == g.ssm_k_heads &&
          p.n_head_kv == g.n_head_kv && p.head_dim == g.head_dim && p.idx_heads == g.idx_q_heads && p.idx_top_k == g.idx_top_k &&
          p.idx_block == g.idx_block && p.n_rot == g.n_rot && p.hc_streams == g.hc && p.ple_layer == g.ple_layer &&
          p.ple_eos == g.ple_eos);
    CHECK(p.ple_heads == kernels::PLE_N_HEADS && p.ple_dim * p.ple_heads == p.n_embd);
    CHECK(p.n_layers == 40 && p.n_qsa_layers() == 10 && p.n_gdn_layers() == 30 && p.n_expert == 256 && p.n_expert_used == 8);
    CHECK(p.vocab == 248320);
}

static void case_the_table_against_the_engines_constants(int argc, char** argv) {
    const offload::PackProfile& p = offload::kQwen4A3b;
    check_table_against_shape(p);
    check_table_against_geometry(p);
    check_shipped_profile(p, argc, argv);
}

#ifdef BASALT_TEST_ENGINE_LAYOUT
// ---- the engine's own layout parser is the oracle of the neutral one (the CPU kernels exist in this build)
static void case_the_engines_layout_parser_as_oracle() {
    uint64_t total = 0;
    const std::string text = layout_text(Spec{}, total);
    std::string err;
    offload::ExpertTable t;
    CHECK(offload::parse_expert_layout(text, kTiny, total, t, err));
    CHECK(kernels::cpu::expert_layout_load_text(text, 2, 8, err, 512, 128));
    const kernels::cpu::ExpertLayout& L = kernels::cpu::expert_layout();
    CHECK(L.total == t.total && L.version == t.version);
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 8; ++e)
            CHECK(L.blob_offset(l, e) == t.layer_offset[(size_t) l] + (t.per_expert(l) ? t.expert_off[(size_t) l][(size_t) e] : (uint64_t) e * t.slot_bytes[(size_t) l]) &&
                  L.blob_size(l, e) == t.blob_size(l, e) && L.gu_type(l, e) == t.blob_gu_type(l, e));
}
#endif

// ---- two int8 tensors that lie over each other: refused, and the refusal names both of them
static void case_overlapping_dense_i8(const TempDir& d) {
    Pack pack;
    std::string err;
    Spec s;
    s.dense_tensor1_at = 4096;   // inside the first tensor's codes: the two lie over each other
    CHECK(!open_spec(d.path, s, kTiny, pack, err));
    std::fprintf(stderr, "dense_i8 overlap: %s\n", err.c_str());
    CHECK(has(err, "overlaps"));
    CHECK(has(err, "blk.0.attn_q.weight"));
    CHECK(has(err, "blk.1.ssm_out.weight"));
}

// ---- the bundle's own conversion: a promoted f16 comes back as itself, the subnormal halves included
// (the bundle is the pack's device form; it has no test of its own, so the case lives here, beside the pack it is filled from)
static void case_the_bundle_of_a_promoted_f16(const TempDir& d) {
    // two halves in the f16 subnormal range, promoted to f32 in the pack's dense pool
    const uint16_t halves[4] = {0x0001, 0x03ff, 0x7c00, 0xfc00};   // 2^-24 and 1023 * 2^-24, and the two infinities
    const auto half_to_float = [](uint16_t h) {
        const int e = (h >> 10) & 31, m = h & 1023;
        if (e == 31) return (h & 0x8000) ? -INFINITY : INFINITY;
        const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp(1.0f + (float) m / 1024.0f, e - 15);
        return (h & 0x8000) ? -v : v;
    };
    std::string pool;
    for (uint16_t h : halves) {
        const float v = half_to_float(h);
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        pool.append((const char*) &bits, 4);
    }
    Spec s;
    s.dense_pool = true;
    s.dense_data = pool;
    s.dense_index = "# dense index v3\nblk.0.promoted_f16.weight 0 3 0 16 0 16 4 1\n";
    Pack pack;
    std::string err;
    CHECK(open_spec(d.path, s, kTiny, pack, err));
    CHECK(pack.dense.size() == 1 && pack.dense[0].name == "blk.0.promoted_f16.weight" && pack.dense[0].kind == 3);
    offload::LayerBundles b(pack, 1);
    CHECK(b.add_dense(0, "blk.0.promoted_f16.weight", offload::ItemForm::F16, 4).ok);
    std::vector<uint8_t> bytes(b.bytes(0));
    CHECK(bytes.size() == 256);   // the item's eight bytes, aligned
    CHECK(b.fill(0, bytes.data(), bytes.size()).ok);
    // the two halves are the ones the pool held
    for (int i = 2; i < 4; ++i) CHECK_MSG((bytes[2 * i] | (bytes[2 * i + 1] << 8)) == halves[i], "the bundle holds %02x%02x for the infinity %04x\n", bytes[2 * i + 1], bytes[2 * i], halves[i]);
    const uint16_t got0 = (uint16_t) (bytes[0] | (bytes[1] << 8));
    const uint16_t got1 = (uint16_t) (bytes[2] | (bytes[3] << 8));
    CHECK_MSG(got0 == halves[0] && got1 == halves[1], "the bundle holds halves %04x and %04x, the pool held %04x and %04x\n", got0, got1, halves[0], halves[1]);
}

// ---- sizes that wrap in 64 bits are refused by the reader: 2^62 values of four bytes make 0, and a row of the index with 2^62 + 1 makes 4
static void case_sizes_that_overflow(const TempDir& d) {
    Spec shape;
    shape.tensor_shape = "[1152921504606846976,4]";
    check_refused(d, shape, {"blk.0.attn_norm.weight", "overflow"});
    Spec row;
    row.dense_pool = true;
    row.dense_data = std::string(16, '\0');
    row.dense_index = "# dense index v3\nblk.0.wrapped.weight 0 2 0 4 0 4 4611686018427387905 1\n";
    check_refused(d, row, {"blk.0.wrapped.weight", "overflow"});
    Spec both = row;   // the two dimensions wrap before the bytes do
    both.dense_index = "# dense index v3\nblk.0.wrapped.weight 0 0 0 4 0 4 4294967296 4294967296\n";
    check_refused(d, both, {"blk.0.wrapped.weight", "overflow"});
    Spec file = row;   // a tensor of another file than the pool
    file.dense_index = "# dense index v3\nblk.0.elsewhere.weight 1 2 0 16 0 16 4 1\n";
    check_refused(d, file, {"blk.0.elsewhere.weight", "file 1"});
}

// ---- a Q8_0 item behind another one: its span starts at its own bytes; an int8 tensor with fp16 scales is refused by name
static void case_the_bundle_keeps_q8_blocks_whole(const TempDir& d) {
    Pack pack;
    std::string err;
    CHECK(open_spec(d.path, Spec{}, kTiny, pack, err));
    for (offload::SourceTensor& t : pack.tensors)
        if (t.name == "blk.0.ssm_a") { t.type_id = 8; t.bytes = 34; t.shape = {32}; }   // one Q8_0 block
    offload::LayerBundles b(pack, 1);
    CHECK(b.add_source(0, "blk.0.attn_norm.weight", 0).ok && b.add_source(0, "blk.0.ssm_a", 32).ok && b.add_i8(0, "blk.0.attn_q.weight").ok);
    const offload::BundleItem* it = b.find(0, "blk.0.ssm_a");
    CHECK(it != nullptr && it->offset > 0 && it->offset % 256 == 0);
    if (it != nullptr) {
        const uint64_t elements = b.span(0, "blk.0.ssm_a", basalt::backend::Buffer{}).offset;
        CHECK_MSG(elements % 32 == 0 && elements / 32 * 34 == it->offset, "the span starts at byte %llu, the item at %llu\n", (unsigned long long) (elements / 32 * 34), (unsigned long long) it->offset);
    }
    pack.dense_i8[0].scale_bytes = 2;
    offload::LayerBundles c(pack, 1);
    const auto o = c.add_i8(0, "blk.0.attn_q.weight");
    CHECK(!o.ok && has(o.why, "fp16"));
}

int main(int argc, char** argv) {
    TempDir d;
    // BASALT_TEST_KEEP_PACK=<file>: also leaves the synthetic pack there, for pack_inspect (--profile tiny)
    if (const char* keep = std::getenv("BASALT_TEST_KEEP_PACK")) write_pack(keep, sections(Spec{}));

    case_every_section_is_read(d);
    case_a_pack_of_the_same(d);
    case_truncated_and_misaligned_sections(d);
    case_sizes_that_overflow(d);
    case_the_layout_version_is_read(d);
    case_layout_text_refusals();
    case_overlapping_dense_i8(d);
    case_the_bundle_of_a_promoted_f16(d);
    case_the_bundle_keeps_q8_blocks_whole(d);
    case_the_table_against_the_engines_constants(argc, argv);
#ifdef BASALT_TEST_ENGINE_LAYOUT
    case_the_engines_layout_parser_as_oracle();
#endif

    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("pack_reader_test: ok\n");
    return 0;
}
