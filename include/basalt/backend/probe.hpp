// include/basalt/backend/probe.hpp - what a probe reports and how "works" is decided.
//
// A probe has two levels. Enumerate lists the devices with vendor id, name and capabilities and makes no device object
// and no allocation (the vendor must be known before the policy can order the backends). Full opens the requested device,
// allocates 4 KiB, uploads 1024 f32 values v[i] = i, runs the one trivial op scale(x, 2), syncs, downloads and compares
// bit-exact; the first element that differs is named. A loaded library is never enough.
#pragma once

#include "basalt/backend/backend.hpp"

#include <functional>
#include <string>
#include <vector>

namespace basalt::backend {

enum class ProbeState { Available, Unavailable, NotCompiled, NotProbed };
const char* probe_state_name(ProbeState s);

enum class ProbeLevel { Enumerate, Full };

struct ProbeReport {
    std::string name;
    ProbeState state = ProbeState::NotProbed;   ///< an Enumerate report that succeeded is NotProbed, with its devices
    std::string reason;                         ///< required unless Available: the failed step and the API's own text
    std::vector<DeviceDesc> devices;            ///< from enumerate(); may be non-empty with state Unavailable
    int probed_device = -1;
    double round_trip_ms = 0;
    OpsSummary ops;                             ///< what the backend's op table fills
    std::vector<std::string> formats;           ///< the element formats the backend's ops take
};

/// Probes one backend by name on one device at one level. The real probe opens the backend; tests pass a stub.
using ProbeFn = std::function<ProbeReport(const std::string& name, int device, ProbeLevel level)>;

/// The real probe: makes the backend the registry names and probes it at the level. Enumerate lists the devices;
/// Full opens the device and runs the round trip described above, naming the stage that failed.
ProbeReport probe_registered(const std::string& name, int device, ProbeLevel level);
/// The same, over a backend the caller made (for tests that hold a fake).
ProbeReport probe_backend(Backend& backend, int device, ProbeLevel level);

}  // namespace basalt::backend
