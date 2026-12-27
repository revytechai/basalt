// basalt/core/worker_options.hpp - a basalt expert worker's options: the address it listens on for the main
// process (worker-listen) and the (layer, expert) pairs it holds and serves (worker-experts). CUDA-free.
//
// worker-listen:  HOST:PORT, an IPv6 host in brackets ([fd00::2]:7100); port 1..65535.
// worker-experts: LAYERS/EXPERTS. LAYERS is * or A-B or A; EXPERTS is * or A-B or A or %M=R (the experts e with
//                 e % M == R). Ranges are inclusive and must lie inside the model.
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <utility>

namespace basalt::kernels::cpu {
struct ExpertLayout;
}

namespace basalt::core {

struct Endpoint {
    std::string host;
    int port = 0;
};

using ExpertSet = std::set<std::pair<int64_t, int64_t>>;

/// The flags whose value is an endpoint: the worker listens on one, the main process connects to one. Every refusal names
/// the flag that was given, so the user is sent to the one they used and not to the other one.
inline constexpr const char* kFlagWorkerListen = "--worker-listen";
inline constexpr const char* kFlagWorkerConnect = "--worker-connect";

/// The endpoint of `text`, HOST:PORT (an IPv6 host in brackets); `flag` is the flag the value came from, and every refusal
/// names it. Empty with the reason when the text is not an endpoint.
bool parse_endpoint(const std::string& text, const char* flag, Endpoint& out, std::string& err);
/// Why the worker flags cannot go together, checked by the start's sources step before the model runs; empty
/// when they do. --expert-worker runs the worker and excludes --worker-connect, and needs --worker-listen and
/// --worker-experts; --worker-connect excludes both of them. --worker-allow-network is for --expert-worker only.
std::string worker_flag_conflict(bool expert_worker, bool listen_given, bool experts_given, bool connect_given, bool allow_network = false);
/// Why adapters (--adapter) cannot go with the worker flags; empty when they can. A worker computes its experts from the model file alone, so an
/// adapter with factors for routed experts (`for_experts`) would be left out of them without an error, and a worker with adapters would use none.
std::string worker_adapter_refusal(bool expert_worker, bool connect_given, bool any, bool for_experts);
/// Why a model's experts cannot be computed by a worker, on either side of the link; empty when they can. A worker computes a layer's experts
/// in the one format of the layer, and does not have the EXL3/STQ experts' own: those would come out wrong without an error.
std::string worker_pack_refusal(const kernels::cpu::ExpertLayout& layout);
/// The adaptive tier's period for a run. With a remote expert worker connected the main process marks the
/// worker's experts not resident so their activations reach the pool; the adaptive tier would swap them back in and
/// evict local experts, changing where rows are computed. So it is off (0) while a worker is connected.
int adapt_every_for_run(int adapt_every, bool remote_worker);

bool parse_expert_set(const std::string& text, int64_t n_layers, int64_t n_expert, ExpertSet& out, std::string& err);

}  // namespace basalt::core
