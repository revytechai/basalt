// src/spec/drafter.hpp - the generic drafter interface (2823), the same for every model and every draft method.
//
// A drafter proposes tokens after an anchor (the target's last pick, not yet run). The target verifies them in one
// k-token pass and accepts a prefix (greedy_accept / sampling_accept in generic_spec.hpp). A drafter declares what it
// taps from the target and the target pack it was made for (DrafterDecl); only a drafter tied to the loaded pack is
// compatible. The existing per-model DSpark drafters (DeepSeek-V4.1, Inkling 2, ERNIE-5.5) can be wrapped behind this
// interface by an adapter; DSpark with a Qwen3-style DFlash backbone (Ergo's drafter) implements it directly in
// dspark_forward.cpp.
#pragma once

#include "spec/generic_spec.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::spec {

/// One drafted block: the proposed tokens and, when the drafter has a confidence head, each token's acceptance chance.
struct DraftBlock {
    std::vector<int32_t> tokens;
    std::vector<float> confidence;
};

class Drafter {
public:
    virtual ~Drafter() = default;
    virtual const DrafterDecl& decl() const = 0;
    /// Which target layers' hidden states the drafter taps, in the order it concatenates them.
    const std::vector<int>& tap_layers() const { return decl().tap_layers; }
    /// Width of one committed row: tap_layers().size() * hidden.
    virtual int tap_width() const = 0;
    /// Records the target's tapped hidden states for positions pos0 .. pos0 + n_rows - 1; taps is [n_rows, tap_width],
    /// the tap layers concatenated in tap_layers() order. Every position the target ran goes in, accepted or not; a
    /// later commit at a position overwrites it.
    virtual bool commit(const float* taps, int n_rows, int64_t pos0, std::string& err) = 0;
    /// Drafts for the block that starts at position `pos` (the anchor's position; every committed position is < pos).
    virtual bool draft(int32_t anchor, int64_t pos, DraftBlock& out, std::string& err) = 0;
};

/// What a Qwen3-style DFlash/DSpark backbone needs beyond DSparkConfig.
struct DSparkShape {
    int intermediate = 0;
    int sliding_window = 0;   // 0: full attention
    double rope_theta = 1e6;
    double rms_eps = 1e-6;
    bool causal = false;      // block rows attend causally within the block
    bool sample_from_anchor = false;  // draft 0 comes from the anchor row instead of the first mask row
};

}  // namespace basalt::spec
