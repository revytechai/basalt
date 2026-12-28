// tests/offload/failing_device.hpp - a device that fails the allocation or the upload of a chosen index and forwards everything else to the device it wraps: the model's own open() is
// then run against a device that cannot hold every buffer it asks for, and the test reads what the open said and what the device was left holding.
#pragma once

#include "basalt/backend/backend.hpp"

#include <memory>
#include <string>

namespace fake {

using namespace basalt::backend;

/// A device that fails the nth allocation (or the nth upload) and forwards the rest to the device it wraps.
class FailingDevice final : public Device {
public:
    Device& inner;
    int alloc_index = 0;   ///< the allocation that fails (0: none); the count is of the allocations asked for
    int upload_index = 0;  ///< the upload that fails (0: none)
    bool mute = false;     ///< the failure comes without a reason
    int allocs = 0, uploads = 0;

    explicit FailingDevice(Device& inner) : inner(inner) {}

    const DeviceDesc& desc() const override { return inner.desc(); }
    uint64_t host_wait_bound_ns() const override { return inner.host_wait_bound_ns(); }
    Outcome select_kernels(const KernelChoices& k, std::string* report = nullptr) override { return inner.select_kernels(k, report); }
    KernelChoices default_kernels(std::string* why = nullptr) const override { return inner.default_kernels(why); }
    bool coded_experts() const override { return inner.coded_experts(); }
    int coded_group_max() const override { return inner.coded_group_max(); }
    std::string kernels_ran() const override { return inner.kernels_ran(); }
    Outcome alloc(uint64_t bytes, bool host_visible, Buffer& out) override {
        ++allocs;
        if (alloc_index != 0 && allocs == alloc_index) return {false, mute ? std::string() : "alloc: the device has no room for " + std::to_string(bytes) + " bytes"};
        return inner.alloc(bytes, host_visible, out);
    }
    void free(Buffer& b) override { inner.free(b); }
    Outcome upload(const Buffer& b, uint64_t off, const void* src, uint64_t bytes, Queue& q) override {
        ++uploads;
        if (upload_index != 0 && uploads == upload_index) return {false, mute ? "" : "upload: the copy was refused"};
        return inner.upload(b, off, src, bytes, q);
    }
    Outcome download(const Buffer& b, uint64_t off, void* dst, uint64_t bytes, Queue& q) override { return inner.download(b, off, dst, bytes, q); }
    Queue& queue() override { return inner.queue(); }
    Outcome sync() override { return inner.sync(); }
    Outcome set_batching(bool on) override { return inner.set_batching(on); }
    Outcome flush(Queue& q) override { return inner.flush(q); }
    const OpTable& ops() const override { return inner.ops(); }
    bool can_record() const override { return inner.can_record(); }
    Outcome record_begin(Queue& q) override { return inner.record_begin(q); }
    Outcome record_end(Queue& q, std::unique_ptr<Recording>& r) override { return inner.record_end(q, r); }
    Outcome replay(Queue& q, Recording& r) override { return inner.replay(q, r); }
    Outcome make_queue(std::unique_ptr<Queue>& out, QueuePriority priority = QueuePriority::Normal) override { return inner.make_queue(out, priority); }
    Outcome alloc_host(uint64_t bytes, HostBuffer& out) override { return inner.alloc_host(bytes, out); }
    Outcome register_host(void* ptr, uint64_t bytes, HostBuffer& out) override { return inner.register_host(ptr, bytes, out); }
    void free_host(HostBuffer& h) override { inner.free_host(h); }
    Outcome copy_async(Queue& q, const Buffer& dst, uint64_t off, const HostBuffer& src, uint64_t src_off, uint64_t bytes) override {
        return inner.copy_async(q, dst, off, src, src_off, bytes);
    }
    Outcome copy_async(Queue& q, const HostBuffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) override {
        return inner.copy_async(q, dst, off, src, src_off, bytes);
    }
    Outcome copy_async(Queue& q, const Buffer& dst, uint64_t off, const Buffer& src, uint64_t src_off, uint64_t bytes) override {
        return inner.copy_async(q, dst, off, src, src_off, bytes);
    }
    Outcome fill_async(Queue& q, const Buffer& dst, uint64_t off, uint64_t bytes, uint32_t value) override { return inner.fill_async(q, dst, off, bytes, value); }
    Outcome host_as_buffer(const HostBuffer& h, Buffer& out) override { return inner.host_as_buffer(h, out); }
    bool can_address_buffers() const override { return inner.can_address_buffers(); }
    Outcome buffer_address(const Buffer& b, uint64_t& address) override { return inner.buffer_address(b, address); }
    Outcome record(Queue& q, std::unique_ptr<Event>& out) override { return inner.record(q, out); }
    Outcome wait(Queue& q, const Event& e) override { return inner.wait(q, e); }
    Outcome signal_from_host(Queue& q, std::unique_ptr<Event>& out) override { return inner.signal_from_host(q, out); }
};

}  // namespace fake
