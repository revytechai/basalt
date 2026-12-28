// include/basalt/offload/pack_reader.hpp - the sections of a model pack that one model reads, as plain data: no device, no
// kernel library, no engine. The container (sections, alignment, parts, the metadata JSON) is read by core::ModelFile, the one
// reader of the file format; this layer adds what each section holds and refuses what does not fit the model's profile.
//
// What it reads: the routed experts and their layout text (versions 6 to 8, per-expert types and sizes from 8), the int8 dense
// projections, the hyper-connection FP8 rows, the int8 output head, the source tensors of the `gguf` section (F32, F16 and BF16
// among them) and the range of the per-layer n-gram table. It reads descriptions and bounds, never the weights: a caller maps or
// streams the ranges it names. The tokenizer sections stay with the host tokenizer (src/program/tokenizer), which has no device code.
#pragma once

#include "basalt/offload/pack_profile.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {
struct Json;
}

namespace basalt::offload {

inline constexpr int kPleNgram = 3;            ///< <arch>.ple.ngram_size: the token and two predecessors
inline constexpr int kPleHeadsPerNgram = 8;    ///< <arch>.ple.heads_per_ngram
inline constexpr int kPleHeads = (kPleNgram - 1) * kPleHeadsPerNgram;   ///< 16 rows a token
inline constexpr int32_t kPleNullToken = -1;   ///< a missing predecessor

/// The element types of a pack's source tensors (`type_id`), numbered as in the GGUF file.
inline constexpr uint32_t kTypeF32 = 0, kTypeF16 = 1, kTypeQ8 = 8, kTypeQ6K = 14, kTypeIq4Nl = 20, kTypeI8 = 24, kTypeBf16 = 30;

/// The n-gram hash's constants (the pack's metadata: <arch>.ple.layer_multipliers, head_vocab_sizes, head_offsets, eos_token_id).
struct PleConsts {
    uint64_t mult[kPleNgram] = {};
    uint64_t vocab[kPleHeads] = {};
    uint64_t offset[kPleHeads] = {};
    int32_t eos = -1;       ///< the id that ends a document: the history behind it is cut (the profile's, when the pack names none)
};

/// Reads them from the pack's metadata (`meta`, the whole object). An array of the wrong length is refused with both numbers, and so is a
/// missing key (a pack that has an n-gram table must say how it is hashed). `eos` keeps `fallback_eos` when the pack names none.
bool parse_ple_consts(const core::Json& meta, const PackProfile& p, PleConsts& out, std::string& err);

/// A byte range of one file of the pack: `offset` is absolute in `path`.
struct PackSpan {
    std::string path;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

/// Where each routed expert lies in the `experts` section (offsets are inside the section).
struct ExpertTable {
    int version = 0;
    int64_t n_layers = 0, n_expert = 0;
    uint64_t total = 0;                           ///< the bytes the layout accounts for
    std::vector<uint64_t> layer_offset;           ///< per layer
    std::vector<uint64_t> slot_bytes;             ///< per layer: the widest blob (the slot a uniform layer strides by)
    std::vector<int> gu_type, d_type, up_type;    ///< per layer (a per-expert layer's three vectors below hold the rest)
    /// v8: per layer and expert; empty for a uniform layer.
    std::vector<std::vector<uint64_t>> expert_off, expert_bytes;
    std::vector<std::vector<int>> expert_gu_type, expert_d_type, expert_up_type;

    bool per_expert(int64_t layer) const { return (size_t) layer < expert_bytes.size() && !expert_bytes[(size_t) layer].empty(); }
    uint64_t blob_offset(int64_t layer, int64_t expert) const;
    uint64_t blob_size(int64_t layer, int64_t expert) const;
    int blob_gu_type(int64_t layer, int64_t expert) const;
};

struct DenseI8Tensor {
    std::string name;
    int64_t layer = -1;                           ///< blk.N, or -1 outside every layer
    uint64_t in = 0, out = 0;
    uint64_t codes = 0, scales = 0;               ///< inside the section: int8 [out][in], then one scale per row
    uint64_t scale_bytes = 4;                     ///< a scale's width: 4 (f32) or 2 (fp16)
};

struct Fp8Matrix {
    std::string name;
    uint64_t rows = 0, cols = 0;
    uint64_t codes = 0, scales = 0;               ///< inside the section: E4M3 [rows][cols], then one BF16 per row
};

struct HeadI8 {
    uint64_t in = 0, out = 0;
    uint64_t scales = 0;                          ///< inside the section; the codes start at 0
};

struct SourceTensor {
    std::string name;
    uint32_t type_id = 0;
    std::vector<uint64_t> shape;
    uint64_t bytes = 0;                           ///< from the shape and type (0 for a type this reader does not size)
    PackSpan span;
};

struct PleTable {
    PackSpan span;
    uint64_t rows = 0, row_bytes = 0, dim = 0;
    uint32_t type_id = 0;
};

/// One tensor of the `dense` pool, from `dense.index` (v3): the small tensors the decode path reads from one pool (the routers, the convolutions, the norms, the BF16
/// matrices). `kind` is how the FILE holds it: 0 verbatim, 1 a BF16 value promoted to f32, 2 f32, 3 an f16 value promoted to f32, 4 raw BF16 halves, 5 raw f16 halves.
/// `ne0` is the contiguous axis, so a [rows][cols] matrix has ne0 = cols and ne1 = rows.
struct DenseEntry {
    std::string name;
    int kind = 0;
    int64_t ne0 = 0, ne1 = 0;
    PackSpan span;                                ///< where the file's bytes of it are (absolute offset, the file's byte count)
    uint64_t elements() const { return (uint64_t) ne0 * (uint64_t) (ne1 > 0 ? ne1 : 1); }
};

struct PackSection {
    std::string name;
    PackSpan span;
};

struct Pack {
    std::string path;
    const PackProfile* profile = nullptr;
    std::vector<PackSection> sections;            ///< the section table, in file order
    ExpertTable experts;
    std::vector<DenseI8Tensor> dense_i8;
    std::vector<Fp8Matrix> hc_fp8;
    bool has_head_i8 = false;
    HeadI8 head_i8;
    std::vector<SourceTensor> tensors;            ///< meta.tensors, the gguf section's
    bool has_ple = false;
    PleTable ple;
    PleConsts ple_consts;                         ///< the hash of that table (read whenever the table is present)
    std::vector<DenseEntry> dense;                ///< the `dense` pool's tensors (empty when the pack has no dense.index)

    const PackSection* section(const std::string& name) const;
    const SourceTensor* tensor(const std::string& name) const;
    const DenseEntry* dense_entry(const std::string& name) const;
};

/// The bytes of one routed expert of a type the layer knows the size of (40: NVFP4 with its three f32 scales, 46: MXFP8);
/// false for another type (a trellis type's size is its kernel's).
bool known_expert_blob_bytes(int type, int64_t n_embd, int64_t ff, uint64_t& bytes);

/// Reads `experts.layout` text. `section_bytes` is the `experts` section's size: a layout that needs more is a truncated pack.
bool parse_expert_layout(const std::string& text, const PackProfile& p, uint64_t section_bytes, ExpertTable& out, std::string& err);

/// The bytes of a span of the pack (a small range: a matrix of the FP8 section, a row of a table), read whole.
bool read_span(const PackSpan& span, uint64_t offset, uint64_t bytes, std::vector<uint8_t>& out, std::string& err);

/// Opens `path` and reads every section the profile's model uses. False with `err` (and `out` left empty) when the container is
/// bad, a section is missing, truncated or misaligned, or any stated number differs from the profile.
bool read_pack(const std::string& path, const PackProfile& p, Pack& out, std::string& err);

}  // namespace basalt::offload
