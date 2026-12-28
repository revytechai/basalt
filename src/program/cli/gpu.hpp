#pragma once

#include <optional>
#include <vector>
#include "basalt/program/gpu_select.hpp"

namespace basalt::model { class ModelAdapter; }
namespace basalt::program { struct CommonOptions; }

namespace basalt::program::cli {

// What the two halves of the GPU choice hand each other: the settings parsed, the cards listed, the choice made.
struct GpuStart {
    GpuSpec spec;
    GpuMode mode = GpuMode::One;
    bool known = false;                 // the card listing is a library's (or the environment's) answer
    std::vector<GpuCard> visible;
    GpuChoice choice;
    bool applied = false;               // the CUDA view has been narrowed to the chosen cards
    bool hidden = false;                // the user hid every card (CUDA_VISIBLE_DEVICES) and named no other backend: no other backend is asked
    bool deferred = false;              // the choice waits for the backend (an empty card listing, no gpu setting)
};

// The first half, with no CUDA call: parse the settings, list the cards, choose them, check the model's modes and narrow the
// CUDA view to the cards chosen (CUDA_VISIBLE_DEVICES), so that a probe or a context made after it sees only them. An exit
// code for --gpu-plan's parse errors or a refused choice. With no gpu setting and no card listed (an AMD or Intel host,
// or cards hidden from
// CUDA with another backend named) the choice is deferred, with the reason logged; cards hidden and no other backend named are refused.
std::optional<int> select_gpu_cards(CommonOptions& o, const model::ModelAdapter* adapter, GpuStart& st);

// The second half, once the backend is CUDA: everything from the first CUDA call on. An exit code for --gpu-plan or a failed
// choice; otherwise o.gpus is set (each card's free memory, the mode and the shares) and the start line before the load
// printed. `adapter` (null before a model is known): the modes and card counts its model runs, refused before any load.
std::optional<int> select_gpu_cuda(CommonOptions& o, std::vector<GpuCard>& chosen_cards, const model::ModelAdapter* adapter, GpuStart& st);

// Both halves, one after the other (the start before the backend choice existed).
std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, const model::ModelAdapter* adapter);

}  // namespace basalt::program::cli
