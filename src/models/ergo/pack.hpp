// src/models/ergo/pack.hpp - Amazon Ergo (2823): open an ergo .basalt pack (tools/convert/checkpoint_ergo.py's output)
// and check it: every core tensor the converter writes for its hyperparameters, each one's type and shape against the
// hyperparameters and its byte size against both, its place in the gguf section with no two
// overlapping, and the MXFP4 expert layout (one [up | down] blob per expert, 4096-aligned, each MoE layer once).
#pragma once

#include "moe/warm_format.hpp"
#include "basalt/core/model_file.hpp"
#include "models/ergo/expert_cache.hpp"
#include "models/ergo/hparams.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::ergo {

/// The block size key as the packs written before the model-neutral name used it.
inline constexpr char kLegacyCacheBlockBytesKey[] = "ergo.cache_block_bytes";

/// The pack key that states the cache block size (model-neutral; see src/moe/block_cache.hpp).
using basalt::moe::kCacheBlockBytesKey;

struct TensorRef {
    std::string name;
    int type = 0;                  ///< ggml type id: 0 F32, 8 Q8_0, 30 BF16
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    bool present = false;
    uint64_t offset = 0;       ///< inside the experts section
    uint64_t blob_bytes = 0;   ///< one expert's [up | down] blob, HParams::expert_blob_bytes()
};

struct Pack {
    core::ModelFile file;
    HParams hp;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;   ///< indexed by layer; present for the MoE layers only
    core::FileRange experts_range;
    /// The cache block size the pack was written for (gguf_kv moe.cache_block_bytes, or the ergo-era name): this
    /// model's kCacheBlockBytes, or 0 for a pack written without the key, which the engine serves by whole experts
    /// only.
    uint64_t cache_block_bytes = 0;
    /// The warm-tier format the pack states (gguf_kv moe.warm_format, see src/moe/warm_format.hpp); no value when the
    /// pack has no key, which means no warm tier unless the warm copy pass is asked for a format
    /// (resolve_warm_format in warm_pack.hpp).  Lower precision is opt-in, never assumed for a pack converted before
    /// the key existed.
    std::optional<moe::WarmFormat> warm_format;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    /// The absolute file offset of routed expert e of MoE layer l (its up rows, then its down rows).
    uint64_t expert_offset(int64_t l, int64_t e) const {
        const ExpertLayer& x = experts[(size_t) l];
        return experts_range.offset + x.offset + (uint64_t) e * x.blob_bytes;
    }
};

/// The gguf tensor names an ergo pack must hold for hp, in the converter's naming (blk.N.* plus the globals).
std::vector<std::string> expected_tensors(const HParams& hp);

/// Opens and checks the pack; false with err naming what is wrong (the key, tensor or layer).  A pack whose
/// moe.cache_block_bytes (or the ergo-era ergo.cache_block_bytes) is not a positive integer equal to
/// kCacheBlockBytes is refused: the block size is a format constant, never adapted to the pack or the machine.  Both
/// keys present with different values are refused too: a pack states one block size.  A moe.warm_format that is not
/// a string naming a warm format (moe::parse_warm_format; the retired "q2" included) is refused.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::ergo
