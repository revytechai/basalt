// include/basalt/offload/layer_bundle.hpp - the tensors of a layer (or of a group that is loaded once: the embedding, the head) laid out as ONE bundle of bytes, the
// device form each op reads, and the source that fills a bundle from the pack's files. A bundle is what LayerRing moves: one buffer per layer, resident or through a slot.
//
// Forms. The pack holds some tensors in the form the device reads (the int8 projections: codes, then f32 row scales; the FP8 hyper-connection matrices: E4M3 codes and
// BF16 row scales; the Q8_0 rows of the embedding; the int8 head) and others in the `dense` pool in the form the engine's loader widens or narrows (a BF16 value promoted
// to f32, an f32, an f16 promoted to f32, raw halves). The bundle holds each in the form its op takes and converts on the host when it fills, exactly: a promoted BF16 is
// its high half, a promoted f16 is rounded back to f16 (it came from 16 bits), a widening to f32 is exact. A conversion that would round (an f32 that is not a promoted
// 16-bit value asked for as BF16) is refused at planning, naming both forms.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/offload/layer_ring.hpp"
#include "basalt/offload/pack_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::offload {

enum class ItemForm {
    I8Plane,     ///< int8 codes [out][in] then f32 scales [out], adjacent (the dense_i8 form; matvec_i8_rows takes it as one U8 span)
    Fp8Codes,    ///< E4M3 codes [rows][cols] (U8)
    Fp8Scales,   ///< BF16 scales [rows]
    F32,         ///< f32 values, from any dense form
    Bf16,        ///< BF16 values, from a promoted BF16 or raw BF16
    F16,         ///< f16 values, from a promoted f16 or raw f16
    Raw,         ///< bytes of a source tensor as the file holds them (Q8_0 rows, int8 head plane)
};

struct BundleItem {
    std::string name;
    ItemForm form = ItemForm::Raw;
    uint64_t offset = 0, bytes = 0;     ///< in the bundle (a multiple of kBundleAlign)
    uint64_t count = 0;                 ///< elements of the item's dtype (bytes for I8Plane and Fp8Codes)
    backend::Dtype dtype = backend::Dtype::U8;
    int kind = 0;                       ///< the dense kind of the source (F32, Bf16, F16 items)
    PackSpan src;                       ///< the first source range (absolute)
    PackSpan src2;                      ///< the second, for the int8 scales
};

constexpr uint64_t kBundleAlign = 256;

class LayerBundles : public LayerSource {
public:
    LayerBundles(const Pack& pack, int groups);

    /// A dense_i8 tensor into group `g`; refused when its scales are not right after its codes or the section does not hold it.
    backend::Outcome add_i8(int g, const std::string& name);
    /// An hc_fp8 matrix: items `name` (codes) and `name#scales`.
    backend::Outcome add_fp8(int g, const std::string& name);
    /// A tensor of the dense pool, in the form `form` (F32, Bf16 or F16); `rows` x `cols` as the op reads it (0: any shape, only the element count is held to `count`).
    backend::Outcome add_dense(int g, const std::string& name, ItemForm form, int64_t want_elements);
    /// A tensor of the gguf section as the file holds it (the embedding's Q8_0 rows).
    backend::Outcome add_source(int g, const std::string& name, uint64_t want_elements);
    /// The int8 head: its codes and scales as one plane (the whole head_i8 section's used bytes).
    backend::Outcome add_head(int g);

    const BundleItem* find(int g, const std::string& name) const;
    std::vector<uint64_t> group_bytes() const;
    uint64_t bytes(int g) const;
    int groups() const { return (int) items_.size(); }
    /// The span of an item in the bundle buffer `buf` of its group: the dtype's own element offset.
    backend::Span span(int g, const std::string& name, const backend::Buffer& buf) const;

    // LayerSource: a group's bytes, converted, from the pack's files
    backend::Outcome fill(int group, uint8_t* dst, uint64_t bytes) override;

private:
    backend::Outcome put(int g, BundleItem item);
    const Pack& pack_;
    std::vector<std::vector<BundleItem>> items_;
    std::vector<uint64_t> size_;
};

}  // namespace basalt::offload
