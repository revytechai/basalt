// basalt/core/worker_options.hpp - a basalt expert worker's options (2816): the address it listens on for the main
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

bool parse_endpoint(const std::string& text, Endpoint& out, std::string& err);
/// 2816: why the worker flags cannot go together, checked by the start's sources step before the model runs; empty
/// when they do. --expert-worker runs the worker and excludes --worker-connect, and needs --worker-listen and
/// --worker-experts; --worker-connect excludes both of them. --worker-allow-network is for --expert-worker only.
std::string worker_flag_conflict(bool expert_worker, bool listen_given, bool experts_given, bool connect_given, bool allow_network = false);
/// Why a model's experts cannot be computed by a worker, on either side of the link; empty when they can. A worker computes a layer's experts
/// in the one format of the layer, and does not have the EXL3/STQ experts' own: those would come out wrong without an error.
std::string worker_pack_refusal(const kernels::cpu::ExpertLayout& layout);
/// 2816: the adaptive tier's period for a run. With a remote expert worker connected the main process marks the
/// worker's experts not resident so their activations reach the pool; the adaptive tier would swap them back in and
/// evict local experts, changing where rows are computed. So it is off (0) while a worker is connected.
int adapt_every_for_run(int adapt_every, bool remote_worker);

bool parse_expert_set(const std::string& text, int64_t n_layers, int64_t n_expert, ExpertSet& out, std::string& err);

}  // namespace basalt::core
