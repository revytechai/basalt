// src/models/qwen4exp/load/worker_mode.hpp - 2816 worker mode for Qwen4: this process as an expert worker
// (--expert-worker), or the main process connected to one (--worker-connect).
#pragma once

#include "../decode/remote_peer_slot.hpp"
#include "basalt/core/expert_worker.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"

#include <memory>
#include <optional>
#include <string>

namespace basalt::core {
class ExpertPeer;
}  // namespace basalt::core

namespace basalt::models::qwen4exp::generate {

struct Context;

/// --expert-worker: loads the experts of --worker-experts on GPU 0, listens on --worker-listen and serves one main
/// process until it closes. The process exit code.
int run_expert_worker_mode(Context& context);

/// The start's worker-mode step, before the cache is sized: refuses the worker flags that cannot go together (exit 2),
/// runs the worker (--expert-worker) and returns its exit code, or connects to one (--worker-connect) and turns the
/// adaptive tier off. Null when the main process carries on.
std::optional<int> start_worker_mode(Context& context);

/// --worker-connect: connects to the worker and reads its hello. Null with the reason in err.
std::unique_ptr<basalt::core::RemoteWorker> connect_worker(Context& context, std::string& err);

/// The main process's remote tier, kept for the run (the peer refers to its channel). Set once before decode; it also
/// sets the engine's remote_peer() (decode/remote_peer_slot.hpp).
void set_remote_worker(std::unique_ptr<basalt::core::RemoteWorker> rw);

}  // namespace basalt::models::qwen4exp::generate
