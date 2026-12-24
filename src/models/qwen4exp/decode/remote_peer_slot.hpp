// src/models/qwen4exp/decode/remote_peer_slot.hpp - 2816: the remote expert worker's peer, as the decode engine sees it.
// The engine (model_qwen4exp_engine) asks whether a worker is connected; the start (model_qwen4exp, load/worker_mode)
// owns the worker and sets the peer here. The slot lives in the engine so the engine never calls up into the start's
// library, which links after it: a program that links the engine alone (kv_disk_verifier_test) or reaches the engine
// through model_qwen4exp (qwen4exp_late_sizes_test) resolves it.
#pragma once

namespace basalt::core {
class ExpertPeer;
}  // namespace basalt::core

namespace basalt::models::qwen4exp::generate {

/// The connected worker's peer, or null with no worker. Set once by the start, before decode.
basalt::core::ExpertPeer* remote_peer();
void set_remote_peer(basalt::core::ExpertPeer* peer);

}  // namespace basalt::models::qwen4exp::generate
