// tests/backend/vulkan_reopen_test.cpp - a process that opens and closes the device often keeps working (#2901). On the GB10 the NVIDIA driver's library was loaded and unloaded by the loader every time
// the last VkInstance went, and the 17th load failed (16 opens worked; then the loader left the driver out and device 0 became lavapipe): plain 16 opens then 184 on lavapipe, with only the
// driver's own ICD 16 then VK_ERROR_INCOMPATIBLE_DRIVER; opens that overlapped (the previous device closed only after the next opened) went on for 100 of 100. The guess for the reason is a slot
// of the driver's library (thread-local storage) that is not given back when it is unloaded; it is a guess. Keeping ONE instance alive until the process ends keeps the driver loaded.
// This test: (1) the instance is kept after the first open and after failed opens (the counter), (2) 40 opens and closes through the test helper, (3) 40 through the PUBLIC interface an embedder
// uses (the backend builder, then build, then closing both), each time the same device. On lavapipe it passes even without the fix (nothing is unloaded); the GB10's _gpu twin is the red one.
#include "vulkan_test.hpp"

#include "basalt/backend/builder.hpp"
#include "basalt/backend/probe.hpp"
#include "basalt/backend/registry.hpp"

#include <cstdlib>

using namespace vkt;
namespace be = basalt::backend;

namespace {
struct Exited { int code; };
void throw_exit(int code) { throw Exited{code}; }
}  // namespace

int main() {
    unsetenv(kExpectDeviceVar);
    std::string first;
    {
        Env e;
        open_or_skip(e);
        first = e.dev->desc().name + " " + e.dev->desc().uuid;
    }
    CHECK_MSG(Runtime::driver_kept(), "the first open made an instance and none is kept for the life of the process: the loader unloads the driver when the last one goes");
    // failed opens (the injected failure comes after the instance exists): the instance is still kept, however many fail
    for (int i = 0; i < 5; ++i) {
        g_fail_nth_open = g_open_attempts + 1;
        g_exit_hook = throw_exit;
        try { Env e; open_or_skip(e); } catch (const Exited&) {}
        g_exit_hook = nullptr;
        g_fail_nth_open = 0;
        CHECK_MSG(Runtime::driver_kept(), "after %d failed opens no instance is kept", i + 1);
    }
    // 40 opens and closes through the helper
    for (int i = 0; i < 40; ++i) {
        Env e;
        open_or_skip(e);
        const std::string got = e.dev->desc().name + " " + e.dev->desc().uuid;
        CHECK_MSG(got == first, "open %d gave %s, the first open gave %s", i + 1, got.c_str(), first.c_str());
    }
    // 40 through the public interface: the registered backends, the builder's choice (a CPU device is chosen only when named: --device 0 does that), the device built and closed
    be::register_builtin_backends();
    for (int i = 0; i < 40; ++i) {
        std::unique_ptr<be::Backend> backend;
        std::unique_ptr<be::Device> device;
        be::BackendChoice choice;
        const be::Outcome o = be::BackendBuilder().want("vulkan").device_selector("0").build(be::backends(), be::probe_registered, backend, device, choice);
        CHECK_MSG(o.ok, "open %d through the backend builder: %s", i + 1, o.why.c_str());
        if (!o.ok) break;
        const std::string got = choice.device.name + " " + choice.device.uuid;
        CHECK_MSG(got == first, "builder open %d gave %s, the first open gave %s", i + 1, got.c_str(), first.c_str());
        device.reset();
        backend.reset();
    }
    return finish("vulkan_reopen_test");
}
