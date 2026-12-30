// include/basalt/model/op_registry.hpp - the table of the models that can run on a backend other than CUDA, and what a start hands them. No CUDA header, no adapter.hpp:
// the program's backend choice (cli/backend.cpp) asks it whether a model has a start on the backend, and the start itself is model/op_start.hpp.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/op_model.hpp"
#include "basalt/model/prefill_yield.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::model {

/// What a model on a backend takes from the command line (the flags it understands; the rest are refused by the program or ignored by name).
struct OpModelRequest {
    std::string path;               ///< the pack
    int64_t max_context = 0;        ///< --max-context: the most positions the sequence may hold
    std::string kv;                 ///< --kv: the KV storage as the engine names it ("fp16", "int8"; empty: the default); a model refuses a format it does not run, by name
    int vram_reserve_mib = 0;       ///< --vram-reserve-mib N (read with vram_reserve_given): the card memory the sizing leaves free
    bool vram_reserve_given = false;   ///< the flag was given: its value is used as it is; unset, the model's own reserve (lowered when the card is small)
    int expert_cache = 0;           ///< --expert-cache N: experts of each layer kept on the card (0 or less: every expert)
    int sessions = 1;               ///< --max-running N: the requests that run at once, each in a session of its own; a model refuses more than it runs, by name
    int window_rows = 1;            ///< --spec N: the rows of a verify window, the last accepted token and up to N - 1 drafts (0: not given, the start may choose the rows where the device and the memory allow it; 1: one row a window, no drafts); a model refuses more than it runs, by name. Out: the rows the start runs
    bool window_rows_given = false;  ///< --spec was on the command line: 0 and 1 are given too (one row a window, no drafts); not given: the start may choose the rows
    std::string drafter;            ///< --drafter as given (empty: the model's choice): a model refuses one it does not run, by name
    bool reproducible = false;      ///< --reproducible: no round is run with or without drafts by the clock
    int64_t prompt_checkpoint_rows = 0;  ///< --prompt-cache-every N: a long message is also checkpointed every N tokens (0: off)
    int64_t prompt_chunk_rows = 0;  ///< --prefill N, or kPromptChunkAuto: the most rows of a prompt chunk, which the start lowers to what the device has room for and says so (0: the model's default)
    double rope_scaling_factor = 0.0;  ///< --rope-scale F: the factor the rope scaling asks for (0: the pack's own)
    std::vector<std::string> given_flags;   ///< every flag the command line gave, as the engine's table spells it ("--max-context"): what the user set stands, what they did not the start may size
    std::vector<std::string> notes; ///< out: lines for the start (what was limited, what runs on the host and why that matters)
};

using OpModelFactory = std::unique_ptr<backend::OpModel> (*)(backend::Device& device, OpModelRequest& request, std::string& err);

/// Registers the model of architecture `arch` for backend `backend_name` ("vulkan"). A second registration of the pair replaces the first.
void register_op_model(const char* arch, const char* backend_name, OpModelFactory factory);
/// The factory for the pair, or null.
OpModelFactory find_op_model(const std::string& arch, const std::string& backend_name);

}  // namespace basalt::model
