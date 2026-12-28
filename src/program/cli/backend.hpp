#pragma once

#include <optional>
#include <string>
#include <vector>

namespace basalt::program { struct CommonOptions; }

namespace basalt::program::cli {

// --list-backends: probes every backend this build contains, prints what each found and what auto would pick, and returns
// the exit code (0 when one is available, 1 when none is). Touches no model and chooses no card.
int list_backends_command(const std::vector<std::string>& args);   // the words after --list-backends: --model NAME, --device WORD, --backend-allow-unpaired

// Chooses the compute backend by --backend (auto when empty) and logs the choice and the reasons for the others once.
// Returns an exit code when the start cannot go on: the choice is refused, or the model has no start on the chosen backend (named).
// Returns nothing when the start goes on: for the CUDA backend as it always did, and for another backend the model can run on
// (model/op_start.hpp), in which case `o.backend_chosen` names it and the start line says when it is a fallback and why.
// `arch` is the architecture of the model the start runs, "" when none is known yet.
std::optional<int> select_backend(CommonOptions& o, const std::string& arch);

// --gpu-plan (the dry run the bench, the quality suite and the server ask before they start the engine) for a model that runs on a backend other than CUDA: the answer comes
// from that backend's device, with no card listing and no CUDA call, so it is the same with CUDA absent or hidden. Returns the exit code when the answer was printed here, and nothing
// when the card listing answers as it always did (CUDA is chosen, nothing is usable, or the model has no start on the chosen backend). `kv_json` is the model's KV list the backend runs.
std::optional<int> plan_on_backend(CommonOptions& o, const std::string& arch, const std::string& kv_json);

}  // namespace basalt::program::cli
