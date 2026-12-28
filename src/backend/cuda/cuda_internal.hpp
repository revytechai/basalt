// src/backend/cuda/cuda_internal.hpp - what the CUDA backend's files share; no header outside this directory includes it.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::backend::cuda_detail {

/// "<what>: <the runtime's text> (code N)", and the runtime's sticky error cleared.
Outcome fail(const char* what, cudaError_t e);
/// The same for a cuBLAS status, which has no string of its own.
Outcome fail_blas(const char* what, cublasStatus_t s);
/// The outcome of a runtime call that succeeded or failed: the call's own text when it failed.
Outcome cuda_ok(cudaError_t e, const char* what);

/// The dedicated probe kernels (cuda_probe.cu): x[i] *= s and dst[i] *= src[i], each returning the launch's error.
cudaError_t cuda_scale_launch(float* x, int64_t n, float s, cudaStream_t stream);
cudaError_t cuda_mul_launch(float* dst, const float* src, int64_t n, cudaStream_t stream);

class CudaQueue : public Queue {
public:
    ~CudaQueue() override;
    cudaStream_t stream = nullptr;
    bool owned = false;
};

class CudaEvent : public Event {
public:
    ~CudaEvent() override;
    bool ready() const override;
    Outcome wait() override;
    cudaEvent_t event = nullptr;
};

/// An event the host completes: a stream waits for it through a host function that blocks until fire().
class HostEvent : public Event {
public:
    ~HostEvent() override { (void) fire(); }   ///< let go unfired, it is completed: the stream behind it goes on
    bool ready() const override;
    Outcome wait() override;
    Outcome fire() override;
    struct State {
        std::mutex m;
        std::condition_variable cv;
        bool fired = false;
    };
    std::shared_ptr<State> state = std::make_shared<State>();
};

class CudaDevice : public Device {
public:
    CudaDevice(DeviceDesc desc, int ordinal);
    ~CudaDevice() override;
    Outcome init();

    const DeviceDesc& desc() const override { return desc_; }
    Outcome alloc(uint64_t bytes, bool host_visible, Buffer& out) override;
    void free(Buffer&) override;
    Outcome upload(const Buffer&, uint64_t offset, const void* src, uint64_t bytes, Queue&) override;
    Outcome download(const Buffer&, uint64_t offset, void* dst, uint64_t bytes, Queue&) override;
    Queue& queue() override { return queue_; }
    Outcome sync() override;
    const OpTable& ops() const override { return ops_; }
    Outcome make_queue(std::unique_ptr<Queue>& out, QueuePriority priority) override;
    // CPD-OFF: the Device interface's functions, which every backend's device has to declare again to override them
    Outcome alloc_host(uint64_t bytes, HostBuffer& out) override;
    Outcome register_host(void* ptr, uint64_t bytes, HostBuffer& out) override;
    void free_host(HostBuffer&) override;
    Outcome copy_async(Queue&, const Buffer& dst, uint64_t off, const HostBuffer& src, uint64_t src_off, uint64_t bytes) override;
    Outcome copy_async(Queue&, const HostBuffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) override;
    Outcome copy_async(Queue&, const Buffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) override;
    Outcome record(Queue&, std::unique_ptr<Event>& out) override;
    Outcome wait(Queue& q, const Event&) override;
    Outcome signal_from_host(Queue& q, std::unique_ptr<Event>& out) override;
    // CPD-ON

    /// Makes this device the calling thread's current one.
    Outcome bind() const;
    /// The device address of a span's first element, checked against the buffer; false with the reason when it does not fit.
    bool address(const Span& s, uint64_t elem_bytes, void*& out, Outcome& why);
    /// The device address of a buffer at an offset, for a copy of `bytes`: false with the reason when it does not fit.
    bool address_at(const Buffer& buf, uint64_t off, uint64_t bytes, void*& out, Outcome& why);
    /// Both ends of a copy between a buffer and host memory, each range inside its buffer; this device is the thread's current one then.
    Outcome host_copy_ends(const Buffer& buf, uint64_t off, const HostBuffer& host, uint64_t host_off, uint64_t bytes, void*& device_end, void*& host_end);
    /// The cuBLAS handle, made on first use and pointed at `stream`.
    Outcome blas(cudaStream_t stream, cublasHandle_t& out);
    static cudaStream_t stream_of(Queue& q) { return static_cast<CudaQueue&>(q).stream; }

private:
    struct Allocation {
        void* device = nullptr;
        void* host = nullptr;       // set when the allocation is mapped host memory
        uint64_t bytes = 0;
    };
    DeviceDesc desc_;
    int ordinal_;
    CudaQueue queue_;
    OpTable ops_;
    cublasHandle_t blas_ = nullptr;
    std::mutex m_;
    std::map<uint64_t, Allocation> allocations_;
    std::map<void*, bool> hosts_;   // host memory this device allocated (true) or registered (false)
    uint64_t next_id_ = 0;
};

/// The ops the CUDA backend fills (cuda_ops.cpp).
const OpTable& cuda_op_table();

}  // namespace basalt::backend::cuda_detail
