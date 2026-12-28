#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include "basalt/core/gpu_handles.hpp"

namespace basalt::core {

#ifdef BASALT_NO_CUDA
struct OnDevice {   // no CUDA device to make current
    explicit OnDevice(int) {}
    ~OnDevice() {}
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};
#else
struct OnDevice {
    int previous = -1;
    bool selected = false;
    explicit OnDevice(int device) {
        if (device < 0) { selected = true; return; }
        int cur = 0;
        if (cudaGetDevice(&cur) != cudaSuccess) return;
        if (cur == device) { selected = true; return; }
        if (cudaSetDevice(device) == cudaSuccess) { previous = cur; selected = true; }
    }
    ~OnDevice() { if (previous >= 0) cudaSetDevice(previous); }
    bool ok() const { return selected; }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};
#endif

}  // namespace basalt::core
