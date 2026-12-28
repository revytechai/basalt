// src/backend/cuda/cuda_backend.cpp - the CUDA backend: enumeration, the device over the runtime, queues, events and host
// memory. Every runtime error becomes an Outcome with the runtime's own text and its code; no CUDA type leaves this directory.
#include "cuda_internal.hpp"

#include "basalt/backend/pairing.hpp"
#include "basalt/backend/policy.hpp"
#include "basalt/backend/registry.hpp"
#include "basalt/core/gpu_mem_info.hpp"

#include <cstring>
#include <utility>

namespace basalt::backend {
namespace cuda_detail {

Outcome fail(const char* what, cudaError_t e) {
    (void) cudaGetLastError();
    return {false, std::string(what) + ": " + cudaGetErrorString(e) + " (code " + std::to_string((int) e) + ")"};
}

Outcome fail_blas(const char* what, cublasStatus_t s) {
    return {false, std::string(what) + ": cuBLAS status " + std::to_string((int) s)};
}

Outcome cuda_ok(cudaError_t e, const char* what) { return e == cudaSuccess ? Outcome{} : fail(what, e); }

CudaQueue::~CudaQueue() {
    if (owned && stream != nullptr) (void) cudaStreamDestroy(stream);
}

CudaEvent::~CudaEvent() {
    if (event != nullptr) (void) cudaEventDestroy(event);
}

bool CudaEvent::ready() const {
    const cudaError_t e = cudaEventQuery(event);
    if (e == cudaSuccess) return true;
    if (e != cudaErrorNotReady) (void) cudaGetLastError();
    return false;
}

Outcome CudaEvent::wait() {
    const cudaError_t e = cudaEventSynchronize(event);
    return cuda_ok(e, "cudaEventSynchronize");
}

bool HostEvent::ready() const {
    std::lock_guard<std::mutex> lock(state->m);
    return state->fired;
}

Outcome HostEvent::wait() {
    std::unique_lock<std::mutex> lock(state->m);
    state->cv.wait(lock, [&] { return state->fired; });
    return {};
}

Outcome HostEvent::fire() {
    {
        std::lock_guard<std::mutex> lock(state->m);
        state->fired = true;
    }
    state->cv.notify_all();
    return {};
}

namespace {

// the host function a stream runs for a HostEvent: it blocks the stream until the host fires the event. It calls no CUDA.
void CUDART_CB wait_for_host(void* user) {
    std::unique_ptr<std::shared_ptr<HostEvent::State>> held(static_cast<std::shared_ptr<HostEvent::State>*>(user));
    HostEvent::State& s = **held;
    std::unique_lock<std::mutex> lock(s.m);
    s.cv.wait(lock, [&] { return s.fired; });
}

}  // namespace

CudaDevice::CudaDevice(DeviceDesc desc, int ordinal) : desc_(std::move(desc)), ordinal_(ordinal), ops_(cuda_op_table()) {}

CudaDevice::~CudaDevice() {
    if (bind().ok) {
        if (blas_ != nullptr) (void) cublasDestroy(blas_);
        for (auto& kv : allocations_) {
            if (kv.second.host != nullptr) (void) cudaFreeHost(kv.second.host);
            else (void) cudaFree(kv.second.device);
        }
        (void) cudaGetLastError();
    }
}

Outcome CudaDevice::bind() const {
    const cudaError_t e = cudaSetDevice(ordinal_);
    return cuda_ok(e, "cudaSetDevice");
}

Outcome CudaDevice::init() {
    if (Outcome o = bind(); !o.ok) return o;
    const cudaError_t e = cudaStreamCreateWithFlags(&queue_.stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return fail("cudaStreamCreateWithFlags", e);
    queue_.owned = true;
    return {};
}

Outcome CudaDevice::alloc(uint64_t bytes, bool host_visible, Buffer& out) {
    if (Outcome o = bind(); !o.ok) return o;
    Allocation a;
    a.bytes = bytes;
    if (host_visible) {
        // mapped host memory: the host pointer is the buffer's `host`, the device reads it through its own address
        const cudaError_t e = cudaHostAlloc(&a.host, bytes, cudaHostAllocMapped);
        if (e != cudaSuccess) return fail("cudaHostAlloc", e);
        const cudaError_t m = cudaHostGetDevicePointer(&a.device, a.host, 0);
        if (m != cudaSuccess) {
            (void) cudaFreeHost(a.host);
            return fail("cudaHostGetDevicePointer", m);
        }
    } else {
        const cudaError_t e = cudaMalloc(&a.device, bytes);
        if (e != cudaSuccess) return fail("cudaMalloc", e);
    }
    std::lock_guard<std::mutex> lock(m_);
    out.id = ++next_id_;
    out.bytes = bytes;
    out.host = a.host;
    allocations_[out.id] = a;
    return {};
}

void CudaDevice::free(Buffer& b) {
    Allocation a;
    {
        std::lock_guard<std::mutex> lock(m_);
        auto it = allocations_.find(b.id);
        if (it == allocations_.end()) return;
        a = it->second;
        allocations_.erase(it);
    }
    if (bind().ok) {
        if (a.host != nullptr) (void) cudaFreeHost(a.host);
        else (void) cudaFree(a.device);
        (void) cudaGetLastError();
    }
    b = {};
}

bool CudaDevice::address(const Span& s, uint64_t elem_bytes, void*& out, Outcome& why) {
    std::lock_guard<std::mutex> lock(m_);
    auto it = allocations_.find(s.buf.id);
    if (it == allocations_.end()) {
        why = {false, "buffer " + std::to_string(s.buf.id) + " is not allocated on this device"};
        return false;
    }
    // the span's end is checked in elements, so neither the sum nor the product can wrap: an offset near the end of the
    // 64-bit range would otherwise pass the check and name an address outside the buffer
    const uint64_t limit = elem_bytes == 0 ? 0 : it->second.bytes / elem_bytes;
    if (s.offset > limit || s.count > limit - s.offset) {
        why = {false, "span of " + std::to_string(s.count) + " elements at " + std::to_string(s.offset) + " runs past the buffer"};
        return false;
    }
    out = static_cast<char*>(it->second.device) + s.offset * elem_bytes;
    return true;
}

bool CudaDevice::address_at(const Buffer& buf, uint64_t off, uint64_t bytes, void*& out, Outcome& why) {
    Span s;
    s.buf = buf;
    s.offset = off;
    s.count = bytes;
    return address(s, 1, out, why);
}

Outcome CudaDevice::upload(const Buffer& b, uint64_t offset, const void* src, uint64_t bytes, Queue& q) {
    if (Outcome o = bind(); !o.ok) return o;
    void* dst = nullptr;
    Outcome why;
    if (!address_at(b, offset, bytes, dst, why)) return why;
    return cuda_ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_of(q)), "cudaMemcpyAsync (host to device)");
}

Outcome CudaDevice::download(const Buffer& b, uint64_t offset, void* dst, uint64_t bytes, Queue& q) {
    if (Outcome o = bind(); !o.ok) return o;
    void* src = nullptr;
    Outcome why;
    if (!address_at(b, offset, bytes, src, why)) return why;
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_of(q));
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream_of(q));   // the copy is done when this returns
    return cuda_ok(e, "cudaMemcpyAsync (device to host)");
}

Outcome CudaDevice::sync() {
    if (Outcome o = bind(); !o.ok) return o;
    const cudaError_t e = cudaDeviceSynchronize();   // every queue's work, not only the device's own queue's
    return cuda_ok(e, "cudaDeviceSynchronize");
}

Outcome CudaDevice::make_queue(std::unique_ptr<Queue>& out, QueuePriority priority) {
    if (Outcome o = bind(); !o.ok) return o;
    int least = 0, greatest = 0;
    cudaError_t e = cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (e != cudaSuccess) return fail("cudaDeviceGetStreamPriorityRange", e);
    auto q = std::make_unique<CudaQueue>();
    e = cudaStreamCreateWithPriority(&q->stream, cudaStreamNonBlocking, priority == QueuePriority::Low ? least : priority == QueuePriority::High ? greatest : least + (greatest - least) / 2);
    if (e != cudaSuccess) return fail("cudaStreamCreateWithPriority", e);
    q->owned = true;
    out = std::move(q);
    return {};
}

Outcome CudaDevice::alloc_host(uint64_t bytes, HostBuffer& out) {
    if (Outcome o = bind(); !o.ok) return o;
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped);
    if (e != cudaSuccess) return fail("cudaHostAlloc", e);
    out.ptr = p;
    out.bytes = bytes;
    out.device_readable = true;
    std::lock_guard<std::mutex> lock(m_);
    hosts_[p] = true;
    return {};
}

Outcome CudaDevice::register_host(void* ptr, uint64_t bytes, HostBuffer& out) {
    if (Outcome o = bind(); !o.ok) return o;
    const cudaError_t e = cudaHostRegister(ptr, bytes, cudaHostRegisterMapped);
    if (e != cudaSuccess) return fail("cudaHostRegister", e);
    out.ptr = ptr;
    out.bytes = bytes;
    out.device_readable = true;
    std::lock_guard<std::mutex> lock(m_);
    hosts_[ptr] = false;
    return {};
}

void CudaDevice::free_host(HostBuffer& h) {
    if (h.ptr == nullptr || !bind().ok) return;
    bool allocated = false;
    {
        std::lock_guard<std::mutex> lock(m_);
        auto it = hosts_.find(h.ptr);
        if (it == hosts_.end()) return;   // not this device's
        allocated = it->second;
        hosts_.erase(it);
    }
    // memory the device allocated is freed; memory it registered is unregistered and stays the caller's
    if (allocated) (void) cudaFreeHost(h.ptr);
    else (void) cudaHostUnregister(h.ptr);
    (void) cudaGetLastError();
    h = {};
}

Outcome CudaDevice::host_copy_ends(const Buffer& buf, uint64_t off, const HostBuffer& host, uint64_t host_off, uint64_t bytes, void*& device_end, void*& host_end) {
    if (Outcome o = bind(); !o.ok) return o;
    Outcome why;
    if (!address_at(buf, off, bytes, device_end, why)) return why;
    if (host.ptr == nullptr) return {false, "copy: the host buffer is not allocated"};
    if (host_off > host.bytes || bytes > host.bytes - host_off)
        return {false, "copy: " + std::to_string(bytes) + " bytes at " + std::to_string(host_off) + " run past the host buffer of " + std::to_string(host.bytes)};
    host_end = static_cast<char*>(host.ptr) + host_off;
    return {};
}

Outcome CudaDevice::copy_async(Queue& q, const Buffer& dst, uint64_t off, const HostBuffer& src, uint64_t src_off, uint64_t bytes) {
    void *d = nullptr, *h = nullptr;
    if (Outcome o = host_copy_ends(dst, off, src, src_off, bytes, d, h); !o.ok) return o;
    return cuda_ok(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream_of(q)), "cudaMemcpyAsync (host to device)");
}

Outcome CudaDevice::copy_async(Queue& q, const HostBuffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) {
    void *d = nullptr, *h = nullptr;
    if (Outcome o = host_copy_ends(src, src_off, dst, off, bytes, d, h); !o.ok) return o;
    return cuda_ok(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, stream_of(q)), "cudaMemcpyAsync (device to host)");
}

Outcome CudaDevice::copy_async(Queue& q, const Buffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) {
    if (Outcome o = bind(); !o.ok) return o;
    void *d = nullptr, *s_ptr = nullptr;
    Outcome why;
    if (!address_at(dst, off, bytes, d, why) || !address_at(src, src_off, bytes, s_ptr, why)) return why;
    return cuda_ok(cudaMemcpyAsync(d, s_ptr, bytes, cudaMemcpyDeviceToDevice, stream_of(q)), "cudaMemcpyAsync (device to device)");
}

Outcome CudaDevice::record(Queue& q, std::unique_ptr<Event>& out) {
    if (Outcome o = bind(); !o.ok) return o;
    auto ev = std::make_unique<CudaEvent>();
    cudaError_t e = cudaEventCreateWithFlags(&ev->event, cudaEventDisableTiming);
    if (e != cudaSuccess) return fail("cudaEventCreateWithFlags", e);
    e = cudaEventRecord(ev->event, stream_of(q));
    if (e != cudaSuccess) return fail("cudaEventRecord", e);
    out = std::move(ev);
    return {};
}

Outcome CudaDevice::wait(Queue& q, const Event& ev) {
    if (Outcome o = bind(); !o.ok) return o;
    const CudaEvent* c = dynamic_cast<const CudaEvent*>(&ev);
    if (c == nullptr) return {false, "this event was not recorded by the CUDA backend"};
    const cudaError_t e = cudaStreamWaitEvent(stream_of(q), c->event, 0);
    return cuda_ok(e, "cudaStreamWaitEvent");
}

Outcome CudaDevice::signal_from_host(Queue& q, std::unique_ptr<Event>& out) {
    if (Outcome o = bind(); !o.ok) return o;
    auto ev = std::make_unique<HostEvent>();
    auto* held = new std::shared_ptr<HostEvent::State>(ev->state);
    const cudaError_t e = cudaLaunchHostFunc(stream_of(q), wait_for_host, held);
    if (e != cudaSuccess) {
        delete held;
        return fail("cudaLaunchHostFunc", e);
    }
    out = std::move(ev);
    return {};
}

Outcome CudaDevice::blas(cudaStream_t stream, cublasHandle_t& out) {
    if (blas_ == nullptr) {
        if (Outcome o = bind(); !o.ok) return o;
        const cublasStatus_t s = cublasCreate(&blas_);
        if (s != CUBLAS_STATUS_SUCCESS) {
            blas_ = nullptr;
            return fail_blas("cublasCreate", s);
        }
    }
    const cublasStatus_t s = cublasSetStream(blas_, stream);
    if (s != CUBLAS_STATUS_SUCCESS) return fail_blas("cublasSetStream", s);
    out = blas_;
    return {};
}

}  // namespace cuda_detail

namespace {

class CudaBackend : public Backend {
public:
    const char* name() const override { return kBackendCuda; }
    std::string ops_note() const override { return "of the backend interface; models on CUDA run the engine's own kernels, not these"; }

    Outcome enumerate(std::vector<DeviceDesc>& out) override {
        int n = 0;
        cudaError_t e = cudaGetDeviceCount(&n);
        if (e != cudaSuccess) return cuda_detail::fail("cudaGetDeviceCount", e);
        if (n <= 0) return {false, "cudaGetDeviceCount: no CUDA-capable device is detected (0 devices)"};
        int runtime = 0;
        (void) cudaRuntimeGetVersion(&runtime);
        const std::string driver = "CUDA " + std::to_string(runtime / 1000) + "." + std::to_string((runtime % 1000) / 10);
        int previous = 0;
        const bool have_previous = cudaGetDevice(&previous) == cudaSuccess;
        for (int i = 0; i < n; ++i) {
            cudaDeviceProp p;
            e = cudaGetDeviceProperties(&p, i);
            if (e != cudaSuccess) {
                out.clear();
                const Outcome failed = cuda_detail::fail("cudaGetDeviceProperties", e);
                if (have_previous) (void) cudaSetDevice(previous);
                return failed;
            }
            DeviceDesc d;
            d.index = i;
            d.vendor = Vendor::Nvidia;
            d.vendor_id = kVendorIdNvidia;
            d.name = p.name;
            d.driver = driver;
            char bus[32] = {};
            if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, i) == cudaSuccess) d.bus_id = bus;
            else (void) cudaGetLastError();
            // what names the card across APIs: its UUID (the same 16 bytes Vulkan reports as deviceUUID) and, where the platform has one, its LUID
            d.uuid = basalt::backend::identity_hex(reinterpret_cast<const unsigned char*>(p.uuid.bytes), sizeof p.uuid.bytes);
            if (p.luidDeviceNodeMask != 0) d.luid = basalt::backend::identity_hex(reinterpret_cast<const unsigned char*>(p.luid), sizeof p.luid);
            int integrated = 0;
            if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, i) != cudaSuccess) (void) cudaGetLastError();
            d.caps.unified_memory = integrated != 0;
            d.kind = integrated != 0 ? DeviceKind::Integrated : DeviceKind::Discrete;
            constexpr int kF16Major = 6;   // the first compute capability with f16 arithmetic
            d.caps.f16_arith = p.major >= kF16Major;
            d.caps.f16_storage = true;
            constexpr int kInt8DotMajor = 6, kInt8DotMinor = 1;   // the first compute capability with the four-wide int8 dot product
            d.caps.int8_dot = p.major > kInt8DotMajor || (p.major == kInt8DotMajor && p.minor >= kInt8DotMinor);
            d.caps.subgroup_size = (uint32_t) p.warpSize;
            d.caps.shared_bytes = p.sharedMemPerBlock;
            d.caps.max_buffer_bytes = p.totalGlobalMem;
            size_t free_b = 0, total_b = 0;
            if (cudaSetDevice(i) == cudaSuccess && basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) {
                d.caps.free_bytes = free_b;
                d.caps.free_source = FreeBytesSource::Budget;
                d.caps.total_bytes = total_b;
            } else {
                (void) cudaGetLastError();
            }
            out.push_back(std::move(d));
        }
        if (have_previous) (void) cudaSetDevice(previous);
        return {};
    }

    Outcome open(int index, std::unique_ptr<Device>& out) override {
        std::vector<DeviceDesc> all;
        if (Outcome o = enumerate(all); !o.ok) return o;
        if (index < 0 || index >= (int) all.size())
            return {false, "device " + std::to_string(index) + " not found (" + std::to_string(all.size()) + " listed)"};
        auto d = std::make_unique<cuda_detail::CudaDevice>(all[(size_t) index], index);
        if (Outcome o = d->init(); !o.ok) return o;
        out = std::move(d);
        return {};
    }
};

}  // namespace

std::unique_ptr<Backend> cuda_make() { return std::make_unique<CudaBackend>(); }

}  // namespace basalt::backend
