// src/spec/drafter_loader.hpp - loading a DSpark drafter directory and its tie to the target pack (2823).
//
// A drafter directory holds config.json and model.safetensors (BF16), and basalt-drafter.json, the sidecar that ties
// it to one target pack:
//     {"target_identity": "<64 hex digits of the target pack's identity>"}
// Without the sidecar the drafter is untied and never compatible, so auto-detect will not pick it.
#pragma once

#include "spec/drafter.hpp"
#include "spec/generic_spec.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::spec {

struct TensorRef {
    std::string name, dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;   // byte offsets within the data section
};

struct DSparkDrafter {
    DSparkConfig cfg;
    DSparkShape shape;
    std::string weights_path;
    uint64_t data_offset = 0;      // file offset of the data section
    std::vector<TensorRef> tensors;
    const TensorRef* find(const std::string& name) const;
};

/// Reads a DSpark drafter directory: config, the sidecar tie, and the safetensors header, checking every tensor the
/// backbone and heads need for name, dtype BF16 and shape. The weights themselves are not read.
bool load_dspark_drafter(const std::string& dir, DSparkDrafter& out, std::string& err);

/// Reads the tie sidecar. A missing file leaves the identity unset (untied) and returns true.
bool read_drafter_tie(const std::string& path, basalt::moe::PackIdentity& out, std::string& err);

/// Lists the drafters found in `root` (each subdirectory), for selection. Unreadable ones are skipped with a note.
std::vector<DrafterDecl> find_drafters(const std::string& root, std::vector<std::string>& notes);

}  // namespace basalt::spec
