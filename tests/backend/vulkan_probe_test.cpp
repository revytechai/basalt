// tests/backend/vulkan_probe_test.cpp - the shared probe over a Vulkan device: Available, the round trip bit-exact, a
// measured time. The stages it names are the shared probe's, so they read as the other backends' do.
#include "vulkan_test.hpp"

#include "basalt/backend/probe.hpp"
#include "basalt/backend/registry.hpp"

using namespace vkt;

int main() {
    Env e;
    open_or_skip(e);   // skips with the driver's words when nothing enumerates
    const ProbeReport r = probe_backend(*e.backend, 0, ProbeLevel::Full);
    std::printf("probe: state %s, device %d, round trip %.3f ms, ops %d/%d%s%s\n", probe_state_name(r.state), r.probed_device,
                r.round_trip_ms, r.ops.implemented, r.ops.total, r.reason.empty() ? "" : ", reason ", r.reason.c_str());
    CHECK(r.state == ProbeState::Available);
    CHECK(r.name == "vulkan");
    CHECK(r.probed_device == 0);
    CHECK(r.round_trip_ms > 0);
    CHECK(r.devices.size() >= 1);
    // through the registry the same way the engine reaches it
    register_builtin_backends();
    const ProbeReport via = probe_registered("vulkan", 0, ProbeLevel::Full);
    CHECK(via.state == ProbeState::Available);
    // a device that is not there is named, not reported as a pass
    const ProbeReport none = probe_backend(*e.backend, 9, ProbeLevel::Full);
    CHECK(none.state == ProbeState::Unavailable && has(none.reason, "device 9 not found"));
    return finish("vulkan_probe_test");
}
