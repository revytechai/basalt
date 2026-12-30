// src/program/generate/backend_start.cpp - the start of a model on a backend other than CUDA.
#include "backend_start.hpp"

#include "basalt/backend/builder.hpp"
#include "basalt/backend/probe.hpp"
#include "basalt/backend/registry.hpp"
#include "basalt/log.hpp"
#include "basalt/model/op_start.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <string>

namespace basalt::program::generate {

namespace be = basalt::backend;
using basalt::model::Result;
using basalt::model::Status;

namespace {

const char* const kTag = "basalt";

}  // namespace

Result start_on_backend(basalt::program::CommonOptions& o, const basalt::model::ModelAdapter& adapter, const basalt::model::ModelDesc& desc, basalt::model::Started& out) {
    be::register_builtin_backends();
    std::unique_ptr<be::Backend> backend;
    std::unique_ptr<be::Device> device;
    be::BackendChoice choice;
    const be::Outcome opened = be::BackendBuilder()
                                   .want(o.backend_chosen)
                                   .device(0)
                                   .device_selector(o.device)
                                   .allow_unpaired(o.backend_allow_unpaired)
                                   .build(be::backends(), be::probe_registered, backend, device, choice);
    if (!opened.ok) return {Status::Error, "the " + o.backend_chosen + " device does not open: " + opened.why};
    // the flags the user gave were judged where the backend was chosen (cli/backend_flags.hpp: refused, or a notice each); a vision request that gets here is refused too
    if (o.vision) return {Status::Refused, "--vision: images are not available on the " + o.backend_chosen + " backend yet"};
    // the server's caches are the engine's, as asked (--prompt-cache, --checkpoint-pool-mib, --conversation-cache-mib ...): the session saves and restores the running state and the cells
    basalt::model::OpModelRequest req;
    req.path = o.model;
    req.max_context = o.max_context;
    req.expert_cache = o.expert_cache;
    req.prompt_checkpoint_rows = adapter.prompt_checkpoint_rows(o);
    req.prompt_chunk_rows = adapter.prompt_chunk_rows(o);
    req.given_flags = o.given_flags;   // what the user set stands; what they did not, the start may size to the memory
    req.vram_reserve_mib = o.vram_reserve_mib;
    req.vram_reserve_given = o.vram_reserve_given;
    req.kv = o.kv;   // the model says which formats it runs and refuses the rest by name
    req.rope_scaling_factor = o.rope.scale;   // --rope-scale F; 0: the pack's own
    // --spec as the CUDA start reads it (0 or 1: no speculation). The rows of a verify window: the user's (--spec; 0 and 1 are given too: one row a window), or the start's own where the device and the
    // memory allow it. The drafts are the pack's own drafter's, where it has one, and the server's prompt lookup's (--suffix-draft). `basalt generate` drafts nothing here yet: its start asks for one row
    req.window_rows = o.serve ? (o.spec_given ? o.spec : 0) : 1;
    req.window_rows_given = o.spec_given;
    req.sessions = o.serve ? std::max(1, o.batch) : 1;   // --max-running, a session for each request that runs
    req.reproducible = o.reproducible;
    req.drafter = o.drafter_given;
    const auto t0 = std::chrono::steady_clock::now();
    const Result r = basalt::model::start_op_model(desc, adapter.arch(), o.backend_chosen, req, std::move(backend), std::move(device), out);
    for (const std::string& note : req.notes) {
        if (note.rfind("WARNING", 0) == 0) basalt::log::warn(kTag, "%s", note.c_str());
        else basalt::log::info(kTag, "%s", note.c_str());
    }
    // the rows of the verify window the start runs: the user's, or the start's own (a server whose pack has a drafter and whose memory allows it)
    if (o.serve && req.window_rows > 1) o.spec = req.window_rows;
    // the prompt lookup drafts with the windows: it is off where there are none. Its own default (the flag table's) stands where the user gave none.
    if (o.spec < 2) o.suffix_draft = 0;
    if (r.ok())
        basalt::log::info(kTag, "%s started on the %s backend in %.1f s", adapter.arch(), o.backend_chosen.c_str(),
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return r;
}

}  // namespace basalt::program::generate
