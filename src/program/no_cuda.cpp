// src/program/no_cuda.cpp - what the program's CUDA files define, for a build without CUDA (cmake/program_host.cmake).
//
// The CUDA build links src/program/cli/gpu.cpp, the machine half of src/program/cli/doctor_run.cpp and
// src/core/checkpoint_transfer.cpp; this build links this file in their place. It names no CUDA call and imitates none: what
// this build cannot do is refused in words.
#include "cli/doctor.hpp"
#include "cli/gpu.hpp"

#include "basalt/backend/builder.hpp"
#include "basalt/backend/probe.hpp"
#include "basalt/backend/registry.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/device.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace basalt::program::cli {

namespace be = basalt::backend;

// No card is chosen here: the backend chooses its device (--device). A setting that names CUDA cards is refused, not ignored.
// `--gpu 0` is not one: the server passes back the first card of the plan this program printed, which is the backend's device.
std::optional<int> select_gpu_cards(CommonOptions& o, const model::ModelAdapter*, GpuStart& st) {
    if ((!o.gpu.empty() && o.gpu != "0") || !o.gpu_mode.empty() || !o.gpu_share.empty()) {
        basalt::log::error("basalt", "--gpu, --gpu-mode and --gpu-share choose CUDA cards, and this build was made without CUDA "
                                     "(BASALT_CUDA=OFF): --device chooses the card of another backend");
        return 2;
    }
    st.deferred = true;
    return std::nullopt;
}

// --gpu-plan, which basalt-bench asks for the model's facts (its architecture, KV formats and flags): the same JSON as a CUDA
// build's, with no card and no memory plan, since neither is known here. Anything else that comes this way is a CUDA start,
// which select_backend() does not let through in a build that holds no CUDA backend.
std::optional<int> select_gpu_cuda(CommonOptions& o, std::vector<GpuCard>&, const model::ModelAdapter* adapter, GpuStart&) {
    if (o.gpu_plan) {
        std::string lossy;
        for (const auto& f : o.lossy) lossy += (lossy.empty() ? "" : ",") + f.flag;
        std::printf("%s\n", gpu_plan_json({}, GpuChoice{}, o.arch, o.quality_flags, o.quality_window, o.plan_spec, o.max_context, o.model_name, lossy,
                                          o.community_kv, adapter != nullptr ? model::kv_formats_json(adapter->kv_formats()) : std::string())
                                .c_str());
        return 0;
    }
    basalt::log::error("basalt", "this build was made without CUDA (BASALT_CUDA=OFF): no CUDA card can be opened");
    return 2;
}

// What `basalt doctor` asks this machine: which backend answers, and the RAM. No NVIDIA driver and no cuBLAS: nothing here uses them.
MachineReport machine_report(const std::string& device) {
    MachineReport r;
    be::register_builtin_backends();
    const be::BackendChoice choice = be::BackendBuilder().want(be::kBackendAuto).device(0).device_selector(device).choose(be::backends(), be::probe_registered);
    if (choice.name.empty()) r.findings.push_back({true, "backend: " + choice.error, false, "backend"});
    else r.findings.push_back(running_backend({choice.name, true, choice.device.name, "", choice.device.kind == be::DeviceKind::Cpu}, ""));
    r.ram_total_mib = basalt::platform::total_physical_memory() >> 20;
    r.ram_available_mib = basalt::platform::process_memory().avail_mib;
    r.findings.push_back(check_ram(r.ram_total_mib, r.ram_available_mib));
    r.findings.back().id = "ram";
    return r;
}

}  // namespace basalt::program::cli

// The copies of a session's running state. A backend's session keeps its state in host bytes (RunningState::head) and lists no
// device region: there is nothing to copy, so a copy of no bytes succeeds. Device bytes are a CUDA session's: refused with a
// reason, never a silent success.
namespace basalt::core {

bool device_pci_bus_id(int, std::string&) { return false; }   // no CUDA card has a number here

namespace {
bool no_bytes(size_t bytes, std::string& error) {
    if (bytes == 0) return true;
    error = "checkpoint transfer: " + std::to_string(bytes) + " bytes of CUDA device state, and this build was made without CUDA (BASALT_CUDA=OFF)";
    return false;
}
template <class S>
size_t device_bytes(const std::vector<S>& segments) {
    size_t n = 0;
    for (const S& s : segments) n += s.bytes();
    return n;
}
size_t device_bytes(const RunningState& rs) { return rs.bytes() - rs.head.size(); }
}  // namespace

const HostPin kCheckpointPin = {[](void*, size_t) { return false; }, [](void*) {}};   // the blocks stay ordinary memory

bool host_range_pinned(const void*) { return false; }
bool checkpoint_copy_out(const std::vector<SaveSegment>& s, cudaStream_t, std::string& error) { return no_bytes(device_bytes(s), error); }
bool checkpoint_copy_in(const std::vector<RestoreSegment>& s, cudaStream_t, std::string& error) { return no_bytes(device_bytes(s), error); }
bool running_copy_out(const RunningState& rs, uint8_t*, std::string& error) { return no_bytes(device_bytes(rs), error); }
bool running_copy_in(const RunningState& rs, const uint8_t*, std::string& error) { return no_bytes(device_bytes(rs), error); }

CheckpointDeferral::~CheckpointDeferral() = default;
bool CheckpointDeferral::reserve(size_t bytes, std::string& error, size_t) { return no_bytes(bytes, error); }
bool CheckpointDeferral::save(const std::vector<SaveSegment>& s, cudaStream_t, const void*, std::string& error) { return no_bytes(device_bytes(s), error); }
bool CheckpointDeferral::restore(const std::vector<RestoreSegment>& s, cudaStream_t, std::string& error) { return no_bytes(device_bytes(s), error); }
bool CheckpointDeferral::finish(std::string&) { return true; }   // no save is ever in flight

}  // namespace basalt::core

// src/model/start.cpp loads a model onto CUDA cards. Here a model starts on its backend (src/program/generate/backend_start.cpp).
basalt::model::Result basalt::model::ModelAdapter::start(const LoadRequest&, Started&) const {
    return {Status::NotImplemented, std::string(arch()) + ": this build was made without CUDA (BASALT_CUDA=OFF): the model has no other start"};
}
