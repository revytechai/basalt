// src/models/ergo/pack.hpp - Amazon Ergo (2823): open an ergo .basalt pack (tools/convert/checkpoint_ergo.py's output)
// and check it: every core tensor the converter writes for its hyperparameters, each one's byte size against its own
// type and shape (not yet its shape against the hyperparameters), its place in the gguf section with no two
// overlapping, and the MXFP4 expert layout (one [up | down] blob per expert, 4096-aligned, each MoE layer once).
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/ergo/hparams.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::ergo {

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

/// Opens and checks the pack; false with err naming what is wrong (the key, tensor or layer).
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::ergo
