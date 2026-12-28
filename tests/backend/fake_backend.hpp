// tests/backend/fake_backend.hpp - a backend that runs on the host: memory is a vector, scale is a loop. Its faults are
// switches, so a test can make each stage of the probe fail and read what the probe says.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace fake {

using namespace basalt::backend;

struct Faults {
    bool enumerate_fails = false, open_fails = false, no_scale = false, alloc_fails = false, upload_fails = false, scale_fails = false;
    std::vector<std::string>* calls = nullptr;   // when set: "upload", "sync" and "free" as they come
    int corrupt_element = -1;            // the result of scale is wrong at this element
    bool no_devices = false;
    uint32_t vendor_id = 0x10DE;         // an NVIDIA PCI id
};

class FakeDevice : public Device {
public:
    FakeDevice(DeviceDesc d, const Faults& f) : desc_(std::move(d)), faults_(f) {
        table_.scale = &FakeDevice::scale_op;
        if (f.no_scale) table_.scale = nullptr;
    }
    const DeviceDesc& desc() const override { return desc_; }
    Outcome alloc(uint64_t bytes, bool, Buffer& out) override {
        if (faults_.alloc_fails) return {false, "out of memory"};
        out.id = ++next_;
        out.bytes = bytes;
        mem_[out.id].assign(bytes, 0);
        return {};
    }
    void free(Buffer& b) override { note("free"); mem_.erase(b.id); }
    Outcome upload(const Buffer& b, uint64_t off, const void* src, uint64_t bytes, Queue&) override {
        note("upload");
        if (faults_.upload_fails) return {false, "copy refused"};
        if (!inside(b, off, bytes)) return {false, "upload: outside the buffer"};
        std::memcpy(mem_[b.id].data() + off, src, bytes);
        return {};
    }
    Outcome download(const Buffer& b, uint64_t off, void* dst, uint64_t bytes, Queue&) override {
        if (!inside(b, off, bytes)) return {false, "download: outside the buffer"};
        std::memcpy(dst, mem_[b.id].data() + off, bytes);
        return {};
    }
    Queue& queue() override { return queue_; }
    Outcome sync() override { note("sync"); return {}; }
    const OpTable& ops() const override { return table_; }
    Outcome make_queue(std::unique_ptr<Queue>& q, QueuePriority) override { q = std::make_unique<Queue>(); return {}; }
    Outcome alloc_host(uint64_t, HostBuffer&) override { return {false, "no host memory here"}; }
    Outcome register_host(void*, uint64_t, HostBuffer&) override { return {false, "no host memory here"}; }
    void free_host(HostBuffer&) override {}
    Outcome copy_async(Queue&, const Buffer&, uint64_t, const HostBuffer&, uint64_t, uint64_t) override { return {}; }
    Outcome copy_async(Queue&, const HostBuffer&, uint64_t, const Buffer&, uint64_t, uint64_t) override { return {}; }
    Outcome copy_async(Queue&, const Buffer&, uint64_t, const Buffer&, uint64_t, uint64_t) override { return {}; }
    Outcome record(Queue&, std::unique_ptr<Event>&) override { return {}; }
    Outcome wait(Queue&, const Event&) override { return {}; }
    Outcome signal_from_host(Queue&, std::unique_ptr<Event>&) override { return {}; }

private:
    bool inside(const Buffer& b, uint64_t off, uint64_t bytes) const {
        const auto it = mem_.find(b.id);
        return it != mem_.end() && off <= it->second.size() && bytes <= it->second.size() - off;
    }
    void note(const char* call) { if (faults_.calls != nullptr) faults_.calls->push_back(call); }
    static Outcome scale_op(Device& d, Queue&, Span x, float s) {
        FakeDevice& self = static_cast<FakeDevice&>(d);
        if (self.faults_.scale_fails) return {false, "launch refused"};
        float* p = reinterpret_cast<float*>(self.mem_[x.buf.id].data()) + x.offset;
        for (uint64_t i = 0; i < x.count; ++i) p[i] *= s;
        if (self.faults_.corrupt_element >= 0 && (uint64_t) self.faults_.corrupt_element < x.count) p[self.faults_.corrupt_element] += 1.0f;
        return {};
    }
    DeviceDesc desc_;
    Faults faults_;
    Queue queue_;
    OpTable table_;
    std::map<uint64_t, std::vector<unsigned char>> mem_;
    uint64_t next_ = 0;
};

class FakeBackend : public Backend {
public:
    explicit FakeBackend(Faults f = {}, const char* name = "fake") : faults_(f), name_(name) {}
    const char* name() const override { return name_; }
    std::string ops_note() const override { return note; }
    std::string note;   ///< Backend::ops_note
    Outcome enumerate(std::vector<DeviceDesc>& out) override {
        if (faults_.enumerate_fails) return {false, "loader: no driver found"};
        if (faults_.no_devices) return {};
        DeviceDesc d;
        d.index = 0;
        d.vendor_id = faults_.vendor_id;
        d.vendor = vendor_of_id(d.vendor_id);
        d.name = "fake device";
        out.push_back(d);
        return {};
    }
    Outcome open(int index, std::unique_ptr<Device>& out) override {
        if (faults_.open_fails) return {false, "device lost"};
        DeviceDesc d;
        d.index = index;
        d.vendor_id = faults_.vendor_id;
        d.vendor = vendor_of_id(d.vendor_id);
        d.name = "fake device";
        out = std::make_unique<FakeDevice>(d, faults_);
        return {};
    }

private:
    Faults faults_;
    const char* name_;
};

}  // namespace fake
