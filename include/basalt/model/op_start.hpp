// include/basalt/model/op_start.hpp - how a model starts on a backend other than CUDA (backend/op_model.hpp), and the table of the models that can.
//
// The CUDA start of a model is its adapter's own (run(), or start() over the loader). A model that runs on the backends registers an
// OpModelFactory under its architecture and the backend's name; the program then opens the device the backend chose, makes the
// model with the factory and serves it through OpSession (op_session.hpp), the session generate, serve, the bench and the quality suite share: one, or one
// for each request that may run at once (OpModelRequest::sessions).
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/model/op_registry.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::model {

/// Makes the model with its factory on `device` and `request.sessions` OpSessions over its sequences (OpModel::beside); refused where it has fewer. `backend` and `device` are kept alive with the model.
Result start_op_model(const ModelDesc& desc, const char* arch, const std::string& backend_name, OpModelRequest& request,
                      std::unique_ptr<backend::Backend> backend, std::unique_ptr<backend::Device> device, Started& out);

}  // namespace basalt::model
