// src/backend/probe.cpp - the probe: what "works" means for a backend, over any backend.
#include "basalt/backend/probe.hpp"

#include "basalt/backend/registry.hpp"
#include "basalt/platform/clock.hpp"

#include <cstring>

namespace basalt::backend {

namespace {

constexpr uint64_t kProbeElements = 1024;
constexpr float kProbeScale = 2.0f;

ProbeReport unavailable(const std::string& name, const std::string& reason) {
    ProbeReport r;
    r.name = name;
    r.state = ProbeState::Unavailable;
    r.reason = reason;
    return r;
}

}  // namespace

ProbeReport probe_backend(Backend& backend, int device, ProbeLevel level) {
    ProbeReport r;
    r.name = backend.name();
    Outcome o = backend.enumerate(r.devices);
    if (!o.ok) {
        r.devices.clear();
        r.state = ProbeState::Unavailable;
        r.reason = o.why;
        return r;
    }
    r.state = ProbeState::NotProbed;
    r.formats = backend.supported_formats();
    if (level == ProbeLevel::Enumerate) return r;
    if (device < 0 || device >= (int) r.devices.size()) {
        r.state = ProbeState::Unavailable;
        r.reason = "device " + std::to_string(device) + " not found (" + std::to_string(r.devices.size()) + " listed)";
        return r;
    }
    const auto start = std::chrono::steady_clock::now();
    auto fail = [&](const std::string& stage, const Outcome& out) {
        r.state = ProbeState::Unavailable;
        r.reason = stage + ": " + out.why;
        return r;
    };
    std::unique_ptr<Device> dev;
    if (!(o = backend.open(device, dev)).ok) return fail("open", o);
    r.ops = summarize_ops(dev->ops());
    r.ops.note = backend.ops_note();
    if (dev->ops().scale == nullptr) return fail("scale", {false, "not implemented by this backend"});
    Buffer buf;
    if (!(o = dev->alloc(kProbeElements * sizeof(float), false, buf)).ok) return fail("alloc", o);
    std::vector<float> in(kProbeElements), out(kProbeElements, -1.0f);
    for (uint64_t i = 0; i < kProbeElements; ++i) in[i] = (float) i;
    Queue& q = dev->queue();
    auto done = [&](bool ok, const std::string& stage, const Outcome& why) {
        if (!ok) (void) dev->sync();   // a stage failed: what is queued may still use the buffer. The reason stays the stage's
        dev->free(buf);
        if (ok) {
            r.state = ProbeState::Available;
            r.probed_device = device;
            r.round_trip_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            return r;
        }
        return fail(stage, why);
    };
    if (!(o = dev->upload(buf, 0, in.data(), kProbeElements * sizeof(float), q)).ok) return done(false, "upload", o);
    Span span;
    span.buf = buf;
    span.count = kProbeElements;
    if (!(o = dev->ops().scale(*dev, q, span, kProbeScale)).ok) return done(false, "scale", o);
    if (!(o = dev->sync()).ok) return done(false, "sync", o);
    if (!(o = dev->download(buf, 0, out.data(), kProbeElements * sizeof(float), q)).ok) return done(false, "download", o);
    for (uint64_t i = 0; i < kProbeElements; ++i) {
        const float want = kProbeScale * (float) i;   // exact in f32
        if (std::memcmp(&out[i], &want, sizeof want) != 0)
            return done(false, "round trip", {false, "element " + std::to_string(i) + " is " + std::to_string(out[i]) +
                                                         ", expected " + std::to_string(want)});
    }
    return done(true, "", {});
}

ProbeReport probe_registered(const std::string& name, int device, ProbeLevel level) {
    const BackendEntry* e = find_backend(name);
    if (e == nullptr) {
        ProbeReport r = unavailable(name, "not compiled in");
        r.state = ProbeState::NotCompiled;
        return r;
    }
    std::unique_ptr<Backend> b = e->make();
    if (!b) return unavailable(name, "the constructor made no backend");
    return probe_backend(*b, device, level);
}

}  // namespace basalt::backend
