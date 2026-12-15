// src/moe/pack_identity_file.hpp - the source-pack identity (pack_identity.hpp) of an open .basalt pack, for any
// MoE model: its section table's names and digests and the size of all its parts.
#pragma once

#include "moe/pack_identity.hpp"

#include "basalt/core/model_file.hpp"

#include <string>
#include <vector>

namespace basalt::moe {

/// The identity of the open pack file with cache blocks of block_bytes and warm format warm_format; false with err
/// when the pack records no digest for a section (pack_identity).
inline bool pack_identity_of(const core::ModelFile& file, uint64_t block_bytes, const std::string& warm_format,
                             PackIdentity& out, std::string& err) {
    std::vector<SectionDigest> s;
    s.reserve(file.sections().size());
    for (const core::ModelFile::Section& x : file.sections()) s.push_back({x.name, x.sha256});
    return pack_identity(std::move(s), file.pack_bytes(), block_bytes, warm_format, out, err);
}

}  // namespace basalt::moe
