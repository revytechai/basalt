// src/models/qwen4exp/decode/remote_peer_slot.cpp - see remote_peer_slot.hpp
#include "remote_peer_slot.hpp"

namespace basalt::models::qwen4exp::generate {

namespace {
basalt::core::ExpertPeer* g_remote_peer = nullptr;   // owned by load/worker_mode.cpp's RemoteWorker
}  // namespace

basalt::core::ExpertPeer* remote_peer() { return g_remote_peer; }
void set_remote_peer(basalt::core::ExpertPeer* peer) { g_remote_peer = peer; }

}  // namespace basalt::models::qwen4exp::generate
