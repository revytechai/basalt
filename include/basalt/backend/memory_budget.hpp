// include/basalt/backend/memory_budget.hpp - whether the memory budget a driver reports can be used. No API type is named, so a test can give it any driver's numbers.
#pragma once

#include <cstdint>

namespace basalt::backend {

/// What a driver says of its device-local memory: the budget of this process and what this process uses, summed over the heaps, and the budget less the usage of each heap.
struct MemoryBudget {
    uint64_t budget = 0, usage = 0, free = 0;
};

/// True when the numbers contradict each other, so none of them says what is free. Only a device that shares the host's memory (unified) can be caught at it: a usage more than a
/// quarter of the heap above what this process allocated, and a free figure below half of the RAM that is available. lavapipe on FreeBSD does this: its budget is the process's data
/// size limit and its usage is the heap less that. A discrete card's budget is always trusted: other programs do use its memory, and nothing else here knows of them.
/// `own_bytes` is what this process allocated on the device, `ram_available` the RAM it can still get (0: unknown, and the budget is trusted).
inline bool budget_contradicts(const MemoryBudget& m, bool unified, uint64_t heap_bytes, uint64_t own_bytes, uint64_t ram_available) {
    if (!unified || ram_available == 0) return false;
    return m.usage > own_bytes + heap_bytes / 4 && m.free < ram_available / 2;
}

}  // namespace basalt::backend
