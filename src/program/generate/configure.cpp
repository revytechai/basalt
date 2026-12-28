#include "run.hpp"
#include "session_model.hpp"
#include "../cli/backend.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace basalt::program::generate {

namespace cli = basalt::program::cli;

int run(int argc, char** argv) {
    basalt::models::register_builtin_models();
    std::unique_ptr<basalt::program::CommonOptions> options;
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    basalt::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<basalt::program::GpuCard> chosen_cards;
    cli::GpuStart gpus;
    if (const auto code = cli::select_gpu_cards(common, adapter, gpus)) return *code;
    // ---- the backend: probed after the cards narrow the CUDA view; --gpu-plan plans the CUDA cards and skips it
    if (!common.gpu_plan)
        if (const auto code = cli::select_backend(common, adapter != nullptr ? adapter->arch() : "")) return *code;
    // another backend than CUDA: no card is chosen or opened here, the model starts on the backend's device (generate/backend_start.cpp)
    // --gpu-plan on another backend: its device answers (the bench and the quality suite ask before they start, and CUDA may be absent). Not where the user hid every card: that is refused, as the start is
    if (common.gpu_plan && adapter != nullptr && !gpus.hidden)
        if (const auto code = cli::plan_on_backend(common, adapter->arch(), "{\"supported\":[\"fp16\",\"int8\"],\"default\":\"fp16\",\"experimental\":[]}")) return *code;
    const bool on_cuda = common.backend_chosen.empty() || common.backend_chosen == "cuda";
    if (on_cuda)
        if (const auto code = cli::select_gpu_cuda(common, chosen_cards, adapter, gpus)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    }
    if (on_cuda)
        if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
