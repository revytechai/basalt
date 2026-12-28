// src/backend/device_defaults.cpp - what Event and Device do when a backend has nothing better: a bounded wait that polls, and a
// fill that writes its pattern through upload.
#include "basalt/backend/backend.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

namespace basalt::backend {

namespace {
constexpr uint64_t kFillChunkBytes = 64 * 1024;    // the most one fill pushes through upload at a time
constexpr auto kPollSleep = std::chrono::microseconds(50);
}  // namespace

Outcome Event::wait_for(uint64_t ns) {
    const auto start = std::chrono::steady_clock::now();
    const auto bound = std::chrono::nanoseconds(ns);
    for (;;) {
        if (ready()) return wait();   // settled: a failed event says why, a completed one returns at once
        const auto left = bound - (std::chrono::steady_clock::now() - start);
        if (left <= std::chrono::nanoseconds(0)) return {false, "wait_for: event not complete within " + std::to_string(ns) + " ns"};
        std::this_thread::sleep_for(std::min<std::chrono::nanoseconds>(left, kPollSleep));
    }
}

Outcome Device::fill_async(Queue& q, const Buffer& dst, uint64_t off, uint64_t bytes, uint32_t value) {
    if (off % 4 != 0 || bytes % 4 != 0) return {false, "fill_async: offset and size must be multiples of 4"};
    if (off > dst.bytes || bytes > dst.bytes - off) return {false, "fill_async: the range ends past the buffer"};
    std::vector<uint32_t> pattern((size_t) (std::min(bytes, kFillChunkBytes) / 4), value);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - done, pattern.size() * 4);
        if (Outcome o = upload(dst, off + done, pattern.data(), n, q); !o.ok) return o;
        done += n;
    }
    return {};
}

}  // namespace basalt::backend
