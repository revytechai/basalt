// tests/platform/ram_guard_exit_test.cpp - a process that started the RAM guard ends with its own exit code. The guard's thread is detached and still runs while exit() destroys the objects of
// the process; one that is destroyed under it (a std::mutex with libc++) ends the process with an abort. An object made before all others and destroyed after them gives the thread the time.
#include "basalt/platform/clock.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <thread>

namespace {

constexpr auto kSeveralRounds = std::chrono::milliseconds(500);   // the guard looks ten times a second

struct Last {
    ~Last() { std::this_thread::sleep_for(kSeveralRounds); }
};
#if defined(__GNUC__) || defined(__clang__)
__attribute__((init_priority(101)))
#endif
Last g_last;

}  // namespace

int main() {
    basalt::platform::start_ram_guard(1);
    std::this_thread::sleep_for(kSeveralRounds / 2);
    std::printf("ram_guard_exit_test: ok\n");
    return 0;
}
