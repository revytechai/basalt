// tests/red/support/red_start.hpp - what the red tests need to start a model the program's own way: the device, the small pack and the start.
//
// The start is the program's own (src/model/op_start.cpp): this only opens the device and hands the start the pack and the
// request. The model of the small pack is the one the serve loop starts (tests/program/serve_loop_vulkan_test.cpp), so a
// red test drives the same code a serve loop drives.
#pragma once

#include "basalt/model/op_start.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "vulkan_test.hpp"
#include "watched_model.hpp"

#include <memory>
#include <string>

namespace redsupport {

namespace bk = basalt::backend;
namespace md = basalt::model;
namespace q4 = basalt::models::qwen4a3b;

/// The cells the small model keeps: the positions one sequence holds.
constexpr int kCells = 512;
/// The rows of a prompt's pass.
constexpr int kPassRows = 16;

/// The small model, made the way the serve loop makes it.
inline std::unique_ptr<bk::OpModel> make_model(bk::Device& device, md::OpModelRequest& request, std::string& err) {
    auto model = std::make_unique<tiny::Watched>();
    // the options the program's own start asks for with this request, so a setting the program loses on the way is lost here too; then the sizes of the small model
    q4::VulkanOptions o = q4::asked_options(request, tiny::E, request.kv == "int8", request.window_rows, device.desc().kind);
    o.max_cells = kCells;
    o.prefill_chunk = kPassRows;
    basalt::offload::Pack pack;
    q4::Drafting drafting;
    if (!basalt::offload::read_pack(request.path, modelpack::kProfile, pack, err)) return nullptr;
    if (!q4::plan_drafting(pack, request.drafter, request.window_rows, o, drafting, err)) return nullptr;
    if (!model->m.open(device, modelpack::kProfile, request.path, o, err)) return nullptr;
    return model;
}

/// The small model's name and sizes, and its factory registered, as a start finds them.
inline md::ModelDesc small_model() {
    md::register_op_model("tiny", "vulkan", make_model);
    md::ModelDesc desc;
    desc.arch = "tiny";
    desc.n_vocab = tiny::VOCAB;
    desc.context_length = kCells;
    return desc;
}

/// The start of the small pack, the program's own way: the device, the pack and the request.
///
/// The request says how many requests may run at once (its sessions) and which cache form to run. The refusal that comes
/// back is the model's own words.
///
/// `device` (out, may be null): the device the start kept, so a check can read the engine's own counters.
inline md::Result start_small(vkt::Env& env, md::OpModelRequest& request, md::Started& out, bk::Device** device = nullptr) {
    const md::ModelDesc desc = small_model();
    if (device != nullptr) *device = env.dev.get();
    return md::start_op_model(desc, "tiny", "vulkan", request, std::unique_ptr<bk::Backend>(std::move(env.backend)),
                              std::unique_ptr<bk::Device>(std::move(env.dev)), out);
}

/// One reproducible session on the small pack, a row a window: what an entry that reads one step needs. The request brings the pack and what the
/// entry is about. False with the program's own words when the start refuses.
inline bool start_one(md::OpModelRequest request, std::unique_ptr<md::Started>& started, std::string& why) {
    vkt::Env env;
    vkt::open_or_skip(env);
    request.window_rows = 1;
    request.window_rows_given = true;
    request.sessions = 1;
    request.reproducible = true;
    started = std::make_unique<md::Started>();
    const md::Result result = start_small(env, request, *started);
    if (!result.ok()) why = result.message;
    return result.ok();
}

/// The start of the model's own pack, the program's own way: the factory the program registers
/// (src/models/qwen4a3b/op_factory.cpp), which refuses by name what this backend does not run.
///
/// The description is not read before the start refuses, so it says what the check needs and no more.
inline md::Result start_program(vkt::Env& env, md::OpModelRequest& request, md::Started& out) {
    basalt::models::register_builtin_models();
    md::ModelDesc desc;
    desc.arch = "qwen4exp";
    desc.context_length = kCells;
    return md::start_op_model(desc, "qwen4exp", "vulkan", request, std::unique_ptr<bk::Backend>(std::move(env.backend)),
                              std::unique_ptr<bk::Device>(std::move(env.dev)), out);
}

}  // namespace redsupport
