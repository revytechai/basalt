#include "basalt/models/builtin.hpp"

#include "basalt/model/adapter.hpp"

#include <memory>

// One BASALT_BUILT_MODEL(<arch>) line per model in BASALT_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is basalt::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace basalt::models {
#define BASALT_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL

#ifdef BASALT_QWEN4_OP_MODEL
namespace qwen4a3b { void register_vulkan_op_model(); }
#endif

void register_builtin_models() {
    register_model_table();
#ifdef BASALT_QWEN4_OP_MODEL
    qwen4a3b::register_vulkan_op_model();   // the model's start on the Vulkan backend (model/op_start.hpp); the adapters above are the CUDA starts
#endif
#define BASALT_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL
}

}  // namespace basalt::models
