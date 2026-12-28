// include/basalt/backend/workload.hpp - what a model needs from a backend, and the check that a backend has it.
//
// A probe that passes says the device computes; it does not say the backend can run THIS model. A Workload names the ops the model's
// forward calls (by the names of the op table), the element formats of its weights and caches, and the device memory it needs. A
// backend that lacks any of them is skipped by the choice, with what is missing in its reason.
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/probe.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::backend {

struct Workload {
    std::string model;                     ///< what to call it in a reason ("qwen4-35b-a3b"); empty names nothing
    std::vector<std::string> ops;          ///< op table field names the model calls: "matmul", "rope", "attention", ...
    std::vector<std::string> formats;      ///< element formats of its tensors: "f16", "q8_0", ...
    uint64_t device_bytes = 0;             ///< weights, caches and scratch it keeps on the device; 0 asks for no check

    bool empty() const { return ops.empty() && formats.empty() && device_bytes == 0; }
};

/// The workload a model is known by: "toy" (the first synthetic decoder: f16 weights through matmul), "toy-q8" (the second: RoPE, an
/// f16 KV cache, Q8_0 weights, the gather, argmax) and "dense-lite" (that plus the sampler). These are for
/// `--list-backends --model` and the tests; a real model states its own and checks them when it opens. A name that is not here is refused with the names that are.
bool workload_named(const std::string& name, Workload& out, std::string& error);

/// What `report`'s backend lacks for the workload on `device`: "missing ops: a, b; missing formats: c; device memory: needs 20 GiB,
/// has 8 GiB". Empty when it has all of it. The memory is the device's free memory when the backend says where that comes from,
/// else its total; a device that reports neither passes.
std::string workload_unmet(const Workload& w, const ProbeReport& report, const DeviceDesc& device);

}  // namespace basalt::backend
