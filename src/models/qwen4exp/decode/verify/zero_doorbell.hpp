#pragma once
// Whether a verifier runs its windows on the zero-doorbell graph: the device plans every layer and the host pool is
// never rung.  That is the fast form when every expert of its layers is in VRAM (or --force-zero-doorbell asks for
// it), but the routing trace (--dump-routing) is written by the host pool, so while the routing is dumped the doorbell
// graph runs: the experts still run on the GPU from the cache, and the pool sees each layer's routed ids.

namespace basalt::models::qwen4exp::generate {

inline bool zero_doorbell_graph(bool all_resident, bool forced, bool dumping_routing) {
    return (all_resident || forced) && !dumping_routing;
}

}  // namespace basalt::models::qwen4exp::generate
