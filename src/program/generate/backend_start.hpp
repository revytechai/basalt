// src/program/generate/backend_start.hpp - the start of a model on a backend other than CUDA (model/op_start.hpp), for generate and serve.
#pragma once

#include "basalt/model/adapter.hpp"

namespace basalt::program { struct CommonOptions; }

namespace basalt::program::generate {

/// Opens the device of the chosen backend (o.backend_chosen) and starts the model of `adapter` on it: one session, the same one generate, serve, the bench and the quality suite
/// read. The options this start cannot honour are named in the log (never silently dropped) and the serve caches that need a KV save are turned off.
basalt::model::Result start_on_backend(basalt::program::CommonOptions& o, const basalt::model::ModelAdapter& adapter, const basalt::model::ModelDesc& desc,
                                       basalt::model::Started& out);

}  // namespace basalt::program::generate
