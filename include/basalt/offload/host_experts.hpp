// include/basalt/offload/host_experts.hpp - the host side of MoeHandoff as the engine's own CPU expert code: the rows rounded by
// kernels::cpu::native_quant_act (include/basalt/kernels/cpu/native_expert.hpp), every expert's rows run by
// ExpertPool::run_split_multi_native (include/basalt/kernels/cpu/pool.hpp), which does gate/up, the hidden rows' Q8_0 rounding and the down
// rows with the engine's arithmetic. Nothing of the pool is bound to a vendor runtime (it includes expert.hpp, native_expert.hpp and the platform layer),
// so it is used as it is; what the host-only build lacked was the library, which cmake/kernels_cpu_host.cmake builds from the same sources.
//
// This is a separate library (offload_host), made where the CPU kernels are, so `offload` itself needs none.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/offload/expert_stream.hpp"
#include "basalt/offload/moe_handoff.hpp"

#include <memory>

namespace basalt::offload {

struct HostExpertsSpec {
    backend::ExpertFormat fmt = backend::ExpertFormat::Nvfp4;
    int n_embd = 0, n_ff = 0;
    int rows_max = 16;          ///< the most rows a layer routes
    float swiglu_limit = 0.0f;
    int workers = 0;            ///< pool threads; 0: half the hardware threads, at most 8
    /// fmt Stq: the PAIR1 type of each expert's blob, [layer * n_expert + expert] (n_expert experts a layer); the host runs each at its own rate.
    std::vector<int> expert_types;
    int n_expert = 0;           ///< fmt Stq: experts a layer, to index expert_types
};

class HostExperts {
public:
    HostExperts(ExpertStream& stream, const HostExpertsSpec& spec);
    ~HostExperts();
    HostExperts(const HostExperts&) = delete;
    HostExperts& operator=(const HostExperts&) = delete;

    /// Finds the layer's native format and starts the pool.
    backend::Outcome open();
    /// The hooks MoeHandoff::serve takes: `quantise` rounds the rows once (native_quant_act, then the Q8_0 values it holds, which the card
    /// reads too), `compute` runs the host's pairs through the pool from the expert blobs in the stream's RAM places.
    HostHooks hooks();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::offload
