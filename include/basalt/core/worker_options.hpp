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

namespace basalt::core {

struct Endpoint {
    std::string host;
    int port = 0;
};

using ExpertSet = std::set<std::pair<int64_t, int64_t>>;

bool parse_endpoint(const std::string& text, Endpoint& out, std::string& err);
bool parse_expert_set(const std::string& text, int64_t n_layers, int64_t n_expert, ExpertSet& out, std::string& err);

}  // namespace basalt::core
