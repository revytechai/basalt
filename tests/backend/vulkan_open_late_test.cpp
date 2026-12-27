// tests/backend/vulkan_open_late_test.cpp - the skip rule of the Vulkan tests (tests/backend/vulkan_test.hpp: open_or_skip, no_device): a test may SKIP for want of a device only when it has
// opened none; a device that opened earlier in this process and does not open now is a FAIL with its reason. (On the GB10 three twins ran for 10 to 25 s and were reported as skipped, with
// "no vulkan device: vkEnumeratePhysicalDevices: VK_ERROR_INITIALIZATION_FAILED", after 18, 18 and 61 opens: a failure that read as a pass.)
// The test makes the Nth open fail with a hook and takes the test's exit with another, so the process lives to read the verdicts.
#include "vulkan_test.hpp"

#include <cstdlib>

using namespace vkt;

namespace {

struct Exited {
    int code;
};
void throw_exit(int code) { throw Exited{code}; }

/// Runs one open_or_skip with the hooks as given; the exit code it would have ended the process with, or -1 when it opened.
int attempt(int fail_nth, int spoof_nth = 0) {
    g_fail_nth_open = fail_nth;
    g_spoof_device_at = spoof_nth;
    g_exit_hook = throw_exit;
    int code = -1;
    try {
        Env e;
        open_or_skip(e);
    } catch (const Exited& x) {
        code = x.code;
    }
    g_exit_hook = nullptr;
    g_fail_nth_open = 0;
    g_spoof_device_at = 0;
    return code;
}

}  // namespace

int main() {
    unsetenv(kExpectDeviceVar);   // a ctest run sets it where a driver was found at configure time; the rule must not depend on it
    {
        Env probe;
        open_or_skip(probe);   // a real device, or the test's own skip
    }
    // a late failure: this process has opened a device, the next open fails
    const int late = attempt(g_open_attempts + 1);
    CHECK_MSG(late == 1, "an open that fails after one that worked ended with %d, not 1 (FAIL): it is read as a skip", late);
    // a later open that gives ANOTHER device (when the first driver fails to initialise the loader leaves it out and device 0 is the next, lavapipe on the GB10) is a failure as well
    const int other = attempt(0, g_open_attempts + 1);
    CHECK_MSG(other == 1, "an open that gave another device than the first of this process ended with %d, not 1 (FAIL): a different device went unnoticed", other);
    // the first open of a process failing is still a skip
    const int opens_before = g_opens, attempts_before = g_open_attempts;
    const std::string first_device_before = g_first_device;
    g_opens = 0;
    g_first_device.clear();
    const int first = attempt(g_open_attempts + 1);
    CHECK_MSG(first == kSkipExit, "the first open of a process failing ended with %d, not %d (SKIP)", first, kSkipExit);
    // but no skip once a check has failed: ctest would show the test as skipped
    const int failed_before = g_fail;
    g_fail = 1;
    const int after_failure = attempt(g_open_attempts + 1);
    g_fail = failed_before;
    CHECK_MSG(after_failure == 1, "a skip after a failed check ended with %d, not 1", after_failure);
    // and where the build knows a driver is there, it is a failure
    setenv(kExpectDeviceVar, "1", 1);
    const int expected = attempt(g_open_attempts + 1);
    unsetenv(kExpectDeviceVar);
    CHECK_MSG(expected == 1, "the first open failing where a driver was found at configure time ended with %d, not 1", expected);
    g_opens = opens_before;
    g_open_attempts = attempts_before;
    g_first_device = first_device_before;
    // a real open after all of it still works (the hooks are off)
    CHECK_MSG(attempt(0) == -1, "a plain open after the injected failures did not open");
    return finish("vulkan_open_late_test");
}
