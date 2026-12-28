// include/basalt/backend/plan_json.hpp - the answer of a dry run of the start (`--gpu-plan`) for a model that runs on the backend the program chose, from that backend's own
// device: the same keys a card listing's answer has, so the bench, the quality suite and the server read it as they read that one.
#pragma once

#include "basalt/backend/builder.hpp"

#include <cstdint>
#include <string>

namespace basalt::backend {

/// PlanFacts::spec where no --spec was given: the start decides whether it drafts, from the device, the pack and the memory. Printed as null.
inline constexpr int kSpecAtStart = -1;

/// What the model and the flags say, as the plan's keys carry them.
struct PlanFacts {
    std::string arch, model, community_kv, quality_flags, lossy;
    int quality_window = 0;
    int spec = 0;              ///< the verify window asked for (0: one token a window), or kSpecAtStart
    int64_t max_context = 0;
    std::string kv_json;       ///< {"supported":[...],"default":"...","experimental":[...]}: the formats this backend runs, empty for none
    std::string memory_json;   ///< the value of "memory" (and any key after it), empty for none
};

/// One JSON object: arch, model, community_kv, quality_flags, quality_window, lossy, kv, spec, max_context, devices, cards (the chosen backend's device), mode, shares, notes,
/// warning, error, visible_count, memory. A refused choice (`choice.name` empty) has its reasons in "error" and no card.
std::string plan_json(const BackendChoice& choice, const PlanFacts& facts);

}  // namespace basalt::backend
